"""Verify how saved predictor metadata moves through existing-panel evaluation."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.evaluation_evidence import attach_measurement_references
from aso_agents.evaluation_report import evaluation_markdown
from aso_agents.evaluation_response_audit import splice_metric_index

from aso_agents.pipeline import comparisons as pipeline_comparisons
from aso_agents.pipeline import design_goals as pipeline_design_goals
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import scoring as pipeline_scoring
from aso_agents.pipeline import screening as pipeline_screening
from aso_agents.pipeline import tasks as pipeline_tasks


def method(mask):
    return {
        "splice_eval_backend": "openspliceai" if mask else "splicetransformer",
        "splice_eval_species": "mouse" if mask else "human",
        "splice_eval_model": "fixture weights",
        "splice_reference_scope": "reference_assembly",
        "splice_reference_transcript": "T.2",
        "perturbation_model": {
            "first": "length_preserving_N_mask" if mask else "span_deletion_with_output_zero_padding",
            "second": "same_length_repeat_replacement",
            **({"flanking_size_bp": 5000} if mask else {"context_len": 4000}),
        },
    }


def supplied(row, index=1):
    return {
        "input_row_id": f"input-{index}",
        "name": "repeat",
        "mapping_status": "mapped",
        "splice_eval_summary": pipeline._splice_summary_from_scored_row(row),
    }


@pytest.mark.parametrize("mask", [False, True])
def test_scoring_method_reaches_both_report_and_audit_with_the_source_row(mask):
    raw = {
        **method(mask),
        "delta_inclusion_deletion": 0.0,
        "splice_site_deltas": [{"delta_donor_deletion": 0.0, "evaluation_status": "evaluated"}],
    }
    snapshot = deepcopy(raw)
    compact = pipeline._compact_existing_aso_evaluation_for_response(
        {"provided_asos": [supplied(raw), supplied({"delta_inclusion_replacement": 0.0}, 2)]}
    )
    attach_measurement_references(compact)
    first, other = compact["provided_asos"]
    a, b = splice_metric_index(compact)
    for key, value in method(mask).items():
        assert first["splice_eval_summary"][key] == value
        assert first["recorded_splice_predictions"][0]["recorded_identity"][key] == value
        assert a["measurements"][0]["recorded_fields"][key] == value
        assert key not in other["splice_eval_summary"]
        assert key not in b["measurements"][0]["recorded_fields"]
        assert key not in a["measurements"][1]["recorded_fields"]
    assert first["recorded_splice_predictions"][0]["numeric_measurements"] == {
        "delta_inclusion_deletion": 0.0
    }
    first["splice_eval_summary"]["perturbation_model"].clear()
    assert (
        a["measurements"][0]["recorded_fields"]["perturbation_model"]
        == method(mask)["perturbation_model"]
    )
    assert raw == snapshot


@pytest.mark.parametrize("splice", [True, False])
@pytest.mark.parametrize(
    "source,expected",
    [
        ({}, "not_run"),
        (
            {
                "splice_eval_status": "skipped_no_result",
                "splice_eval_skip_reason": "missing",
                "delta_deletion": "0.0000",
            },
            "skipped",
        ),
        ({"splice_eval_status": "failed"}, "fail"),
        ({"splice_eval_status": "unavailable"}, "not_run"),
        (
            {"splice_site_deltas": [{"evaluation_status": "evaluated", "delta_donor_deletion": 0.0}]},
            "pass",
        ),
        ({"delta_inclusion_deletion": 0.0}, "pass"),
    ],
)
def test_previous_candidate_match_alone_cannot_pass_a_splice_check(
    source, expected, splice, tmp_path, monkeypatch
):
    monkeypatch.setattr(pipeline_runtime, "_goal_runtime_module", lambda: SimpleNamespace())
    monkeypatch.setattr(pipeline_tasks, "_candidate_run_dirs_for_task", lambda *_: [str(tmp_path)])
    monkeypatch.setattr(pipeline_design_goals, "_reference_goal_context_for_request", lambda *_: {})
    monkeypatch.setattr(pipeline_screening, "_ensure_eval_transcript_catalog", lambda *_: ({}, {}, []))
    monkeypatch.setattr(pipeline_screening, "_choose_eval_transcript", lambda *_: ("T.2", "T", {}))
    monkeypatch.setattr(pipeline_screening, "_build_sequence_mapping_hits", lambda **kw: [])
    monkeypatch.setattr(
        pipeline_comparisons, "_collect_generated_stage_sets", lambda *_: {"sources": {"scored": ["fixture"]}}
    )
    history = {"Sequence": "GGTTACGT", **method(True), **source}
    monkeypatch.setattr(pipeline_comparisons, "_collect_generated_candidate_rows", lambda *_: [deepcopy(history)])
    monkeypatch.setattr(pipeline_screening, "_score_provided_asos_with_existing_pipeline", lambda **kw: {})
    monkeypatch.setattr(
        pipeline_scoring, "_run_splice_eval_on_tiles_json", lambda **kw: pytest.fail("Unexpected scoring")
    )
    result = pipeline._evaluate_existing_asos_payload(
        state={"request": "Check the supplied record."},
        request_envelope={
            "request_classifications": ["splice_modification"] if splice else [],
            "provided_asos": [{"sequence": "ACGTAACC", "sequence_role": "aso", "name": "input"}],
        },
        run_dir=str(tmp_path / "result"),
        task_id="check",
    )
    (row,) = result["provided_asos"]
    assert row["mapping_status"] == "matched_reference_candidate"
    assert row["stage_results"]["mapping"]["status"] == "pass"
    assert row["stage_results"]["splice_eval"]["status"] == expected
    assert row["stage_results"]["splice_eval"] == pipeline._splice_stage_from_scored_row(history)
    assert row["splice_eval_summary"]["perturbation_model"] == history["perturbation_model"]


def render(tmp_path, rows):
    return pipeline._provided_aso_summary_markdown(
        payload={
            "context_summary": {"species": "human"},
            "splice_related_request": True,
            "provided_asos": rows,
        },
        response_basename="test",
        run_dir=str(tmp_path),
    )


def test_export_labels_two_different_operations_even_when_rows_have_the_same_name(tmp_path):
    rows = [
        supplied({**method(mask), "delta_inclusion_deletion": 0.0}, i)
        for i, mask in enumerate([True, False], 1)
    ]
    rows.append(supplied({"delta_inclusion_deletion": 0.0}, 3))
    before = deepcopy(rows)
    text = render(tmp_path, rows)
    assert "OpenSpliceAI" in text and "SpliceTransformer" in text
    (mouse,) = [s for s in text.splitlines() if "OpenSpliceAI" in s]
    (human,) = [s for s in text.splitlines() if "SpliceTransformer" in s]
    assert "1" in mouse and "mouse" in mouse and "N mask" in mouse and "5,000" in mouse
    assert "2" in human and "human" in human and "deletion" in human and "4,000" in human
    assert "N mask" not in human and "zero padding" not in mouse
    assert "3" in next(s for s in text.splitlines() if "method was not recorded" in s)
    assert rows == before


@pytest.mark.parametrize("status", ["skipped_missing", "error", "failed", "unavailable", "not_run"])
def test_explicit_missing_status_overrides_legacy_display_zero(tmp_path, status):
    row = supplied({"splice_eval_status": status, "delta_deletion": "0.0000", "delta_names": "donor@4"})
    assert pipeline._summary_splice_delta(row, "delta_deletion") is None
    report = render(tmp_path, [row])
    assert "scored 0/1" in report
    assert "0.0000" not in report
    assert "Little predicted effect" not in report


@pytest.mark.parametrize("row_missing", [False, True])
def test_method_and_available_values_in_reader_table_and_citations(row_missing):
    row = supplied(
        {
            **method(True),
            "delta_inclusion_deletion": 0.0,
            "splice_site_deltas": [
                {"evaluation_status": "evaluated", "delta_donor_deletion": 0.0},
                {"evaluation_status": "outside_evaluated_window", "delta_donor_deletion": 0.75},
            ],
        }
    )
    if row_missing:
        row["splice_eval_summary"]["splice_eval_status"] = "skipped_incomplete"
    raw = deepcopy(row["splice_eval_summary"])
    summary = attach_measurement_references({"provided_asos": [row]})
    text = evaluation_markdown({}, summary)
    assert "Row 1" in text and "outside_evaluated_window" in text
    assert "0.75" not in text
    assert ("OpenSpliceAI" in text) is (not row_missing)
    assert ("N mask" in text) is (not row_missing)
    assert "Donor Δ deletion" not in text
    assert "Donor Δ first" in text
    assert ("0.0" in text) is (not row_missing)
    assert ("delta_inclusion_deletion" in row["measurement_tokens"]) is (not row_missing)
    assert bool(row["recorded_splice_predictions"][1]["measurement_tokens"]) is (not row_missing)
    assert not row["recorded_splice_predictions"][2]["measurement_tokens"]
    assert row["splice_eval_summary"] == raw


def test_missing_method_never_inferred_from_context_species_or_other_record(tmp_path):
    row = supplied({"delta_inclusion_deletion": 0.0})
    row["splice_eval_backend"] = "unrelated"
    text = render(tmp_path, [row])
    assert "method was not recorded" in text
    assert "unrelated" not in text and "SpliceTransformer" not in text


def test_text_form_of_method_is_shown_without_modifying_the_saved_row():
    import json

    data = method(True)
    data["perturbation_model"] = json.dumps(data["perturbation_model"])
    row = supplied({**data, "delta_inclusion_deletion": 0.0})
    before = deepcopy(row)
    text = evaluation_markdown({}, {"provided_asos": [row]})
    assert "N mask" in text
    assert row == before


def test_only_adjacent_rows_with_identical_methods_share_a_range():
    rows = [
        supplied({**method(mask), "delta_inclusion_deletion": 0.0}, i)
        for i, mask in enumerate([False, False, True, False], 1)
    ]
    text = evaluation_markdown({}, {"provided_asos": rows})
    assert "Rows 1–2, 4." in text
    assert "Row 3." in text
    assert text.count("SpliceTransformer") == text.count("OpenSpliceAI") == 1


@pytest.mark.parametrize("value", [True, False, [False], [True], float("inf"), "NaN", "-Inf", "NA, nan"])
def test_summary_ignores_flags_and_nonfinite_placeholders(value):
    assert pipeline._summary_primary_delta(value) is None
    assert pipeline._summary_primary_delta([value, "0.0000"]) == 0


def test_recorded_unavailable_site_takes_priority_over_legacy_summary_zero():
    row = supplied(
        {
            "delta_deletion": "0.0000",
            "splice_site_deltas": [{"evaluation_status": "outside_evaluated_window"}],
        }
    )
    assert pipeline._summary_splice_delta(row, "delta_deletion") is None
    row["splice_eval_summary"]["splice_site_deltas"].append(
        {"evaluation_status": "evaluated", "delta_donor_deletion": 0.0}
    )
    assert pipeline._summary_splice_delta(row, "delta_deletion") == 0


def test_report_cache_depends_on_method_source_and_display():
    from aso_agents.response_artifacts import implementation_identity

    assert {
        "splice_method_report.py",
        "splice_prediction_records.py",
        "splice_coverage.py",
    } <= implementation_identity().keys()
