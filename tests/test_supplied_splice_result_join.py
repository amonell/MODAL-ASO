"""Filtering a design list must not erase a supplied observation's measurement."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.evaluation_report import evaluation_markdown

from aso_agents.pipeline import design_goals as pipeline_design_goals
from aso_agents.pipeline import evaluation as pipeline_evaluation
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import scoring as pipeline_scoring
from aso_agents.pipeline import screening as pipeline_screening
from aso_agents.pipeline import tasks as pipeline_tasks


def panel(tmp_path, monkeypatch, *, outcome="subset", repeated=False, groups=False,
          request="Evaluate these records."):
    runtime = SimpleNamespace(_build_splice_sites_for_eval=lambda *a, **kw: [])
    catalog = {name: {"transcript_id": name} for name in ("TX.1", "TY.2")}
    monkeypatch.setattr(pipeline_runtime, '_goal_runtime_module', lambda: runtime)
    monkeypatch.setattr(pipeline_tasks, '_candidate_run_dirs_for_task', lambda *a: [])
    monkeypatch.setattr(pipeline_design_goals, '_reference_goal_context_for_request', lambda *a: {})
    monkeypatch.setattr(pipeline_screening, '_ensure_eval_transcript_catalog', lambda *a: (catalog, catalog, []))
    monkeypatch.setattr(pipeline_screening, '_choose_eval_transcript', lambda *a: ("TX.1", "TX.1", catalog["TX.1"]))
    monkeypatch.setattr(pipeline_screening, '_score_provided_asos_with_existing_pipeline', lambda **kw: {})
    monkeypatch.setattr(pipeline_screening, '_provided_splice_site_context', lambda *a, **kw: (
            [{"label": "example"}],
            {"coverage": "fixture"},
        ))
    monkeypatch.setattr(pipeline_screening, '_best_locus_near_matches', lambda **kw: [])
    monkeypatch.setattr(pipeline_evaluation, 'alternative_transcripts_without_exact_binding', lambda *a: [])
    mapped = []

    def mapping(**kw):
        i = len(mapped)
        mapped.append(i)
        tid = "TY.2" if groups and i == 1 else "TX.1"
        return [
            {
                "transcript_id": tid,
                "isoform_label": tid,
                "match_orientation": "reverse_complement",
                "matched_target_sequence": "GGTTACGT",
                "is_contiguous_genomic_span": True,
                "mapping_scope": "pre_mrna_locus",
                "strand": "+",
                "genomic_span": {"chrom": "chrN", "start": 1 + i, "end": 8 + i},
            }
        ]

    monkeypatch.setattr(pipeline_screening, "_build_sequence_mapping_hits", mapping)
    paths = []

    def score(**kw):
        submitted = Path(kw["initial_tiles_path"])
        tiles = json.loads(submitted.read_bytes())["rows"]
        complete = submitted.parent / "scored_tiles.json"
        kept = submitted.parent / "retained.json"
        paths.append(complete)
        raw = [
            dict(
                tile,
                splice_reference_transcript=kw["transcript_id"],
                delta_inclusion_deletion=float(tile["Start"]) / 10,
                splice_eval_backend="example_backend",
            )
            for tile in tiles
        ]
        if kw.get("request_calls") is not None:
            for row in raw:
                row["supplied_variant_overlap"] = kw["request_calls"].annotate(row)
        if outcome == "failed":
            return {"error": "fixture_failure"}
        if outcome == "legacy":
            for row in raw:
                row.pop("input_row_id", None)
        if outcome == "wrong_transcript":
            raw[0]["splice_reference_transcript"] = "OTHER.3"
        if outcome == "wrong_coordinate":
            raw[0]["Start"] = 781
        if outcome == "wrong_id":
            raw[0]["input_row_id"] = "foreign"
        if outcome == "duplicate":
            raw.append(deepcopy(raw[0]))
        if outcome == "skipped":
            raw[1].update(splice_eval_status="skipped_no_result", splice_eval_skip_reason="no_result")
        if outcome == "missing_row":
            raw = raw[1:]
        complete.write_text(json.dumps({"rows": raw[::-1]}))
        if outcome == "corrupt":
            complete.write_text("{")
        if outcome in (
            "legacy",
            "direct",
            "failed",
            "duplicate",
            "missing_row",
            "wrong_id",
            "wrong_transcript",
            "wrong_coordinate",
            "corrupt",
        ):
            return {"scored_tiles_path": str(complete)}
        survivors = [] if outcome == "empty" else raw[:1]
        if outcome == "stale_subset":
            survivors = [dict(raw[0], delta_inclusion_deletion=99)]
        if outcome != "missing_subset":
            kept.write_text(json.dumps({"rows": survivors}))
        if outcome == "missing_original":
            complete.unlink()
        return {
            "scored_tiles_path": str(kept),
            "scored_tiles_path_unfiltered": str(complete),
            "constraint_filtering": {
                "applied": True,
                "changed": True,
                "total_count": len(tiles),
                "kept_count": len(survivors),
                "removed_count": len(tiles) - len(survivors),
            },
        }

    monkeypatch.setattr(pipeline_scoring, "_run_splice_eval_on_tiles_json", score)
    result = pipeline._evaluate_existing_asos_payload(
        state={"request": request},
        request_envelope={
            "request_classifications": ["splice_modification"],
            "provided_asos": [
                {"sequence": "ACGTAACC", "name": "same" if repeated else n, "sequence_role": "aso"}
                for n in ["one", "two"]
            ],
        },
        run_dir=str(tmp_path / "result"),
        task_id="check",
    )
    assert not result.get("error")
    rows = result["provided_asos"]
    assert len(rows) == 2 and rows[0]["input_row_id"] != rows[1]["input_row_id"]
    return result, rows, paths


def test_request_list_annotation_survives_supplied_result_join(tmp_path, monkeypatch):
    path = tmp_path / "listed.vcf"
    path.write_text("##reference=GRCh38\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                    "chrN\t1\tid\tA\tG\t.\tPASS\t.\n")
    _, rows, _ = panel(tmp_path, monkeypatch, request=f"Evaluate these records. Check {path}.")
    first, second = [row["splice_eval_summary"]["supplied_variant_overlap"] for row in rows]
    assert first["matches"] == [{"chrom": "chrN", "pos_1based": 1, "ref": "A", "alt": "G"}]
    assert second["matches"] == [] and first["source_sha256"] == second["source_sha256"]


@pytest.mark.parametrize("outcome", ["subset", "empty"])
@pytest.mark.parametrize("repeated", [False, True])
def test_filter_removes_candidates_but_never_replaces_results(tmp_path, monkeypatch, outcome, repeated):
    result, rows, paths = panel(tmp_path, monkeypatch, outcome=outcome, repeated=repeated)
    predictions = [r["splice_eval_summary"] for r in rows]
    assert [p.get("delta_inclusion_deletion") for p in predictions] == [0.0, 0.1]
    assert [p.get("parameter_filter_status") for p in predictions] == [
        "retained" if outcome == "subset" else "excluded",
        "excluded",
    ]
    assert [r["stage_results"]["splice_eval"]["status"] for r in rows] == ["pass", "pass"]
    assert all(r["site_search_scope"] == {"coverage": "fixture"} for r in predictions)
    assert [r["name"] for r in rows] == (["same", "same"] if repeated else ["one", "two"])
    assert [r["input_row_id"] for r in json.loads(paths[0].read_bytes())["rows"]] == [
        r["input_row_id"] for r in rows[::-1]
    ]
    old = deepcopy(rows)
    text = evaluation_markdown({}, result)
    assert "excluded" in text and "0.1" in text and "0.0" in text
    assert "retained" in text if outcome == "subset" else "Rows 1–2" in text
    assert pipeline._summary_top_splice_rows(rows) == (rows[:1] if outcome == "subset" else [])
    assert old == rows


@pytest.mark.parametrize(
    "outcome", ["wrong_id", "wrong_transcript", "wrong_coordinate", "duplicate", "missing_row"]
)
def test_invalid_or_ambiguous_result_never_overwrites_its_neighbor(tmp_path, monkeypatch, outcome):
    result, rows, _ = panel(tmp_path, monkeypatch, outcome=outcome)
    assert rows[0]["stage_results"]["splice_eval"]["status"] != "pass"
    assert rows[0]["splice_eval_summary"]["splice_eval_status"] == "unavailable"
    assert rows[1]["splice_eval_summary"]["delta_inclusion_deletion"] == 0.1
    assert any("result" in msg.lower() for msg in result["limitations"])


@pytest.mark.parametrize("outcome", ["stale_subset", "missing_subset"])
def test_uncertain_filtered_membership_preserves_the_full_table(tmp_path, monkeypatch, outcome):
    _, rows, _ = panel(tmp_path, monkeypatch, outcome=outcome)
    assert [r["splice_eval_summary"]["delta_inclusion_deletion"] for r in rows] == [0, 0.1]
    assert all(r["splice_eval_summary"]["parameter_filter_status"] == "unknown" for r in rows)
    assert not pipeline._summary_top_splice_rows(rows)


def test_missing_full_table_only_has_evidence_for_the_remaining_input(tmp_path, monkeypatch):
    _, rows, _ = panel(tmp_path, monkeypatch, outcome="missing_original")
    assert rows[0]["splice_eval_summary"]["delta_inclusion_deletion"] == 0
    assert rows[1]["splice_eval_summary"]["splice_eval_status"] == "unavailable"
    assert rows[1]["stage_results"]["splice_eval"]["status"] != "pass"


def test_skipped_does_not_become_a_measurement_because_the_filter_excluded_it(tmp_path, monkeypatch):
    _, rows, _ = panel(tmp_path, monkeypatch, outcome="skipped")
    assert rows[1]["stage_results"]["splice_eval"]["status"] == "skipped"
    assert rows[1]["splice_eval_summary"]["parameter_filter_status"] == "excluded"
    assert not pipeline._summary_row_has_splice_score(rows[1])


@pytest.mark.parametrize("outcome", ["failed", "corrupt"])
def test_failed_evaluation_and_unreadable_results_are_visible(tmp_path, monkeypatch, outcome):
    result, rows, _ = panel(tmp_path, monkeypatch, outcome=outcome)
    for row in rows:
        assert row["stage_results"]["splice_eval"]["status"] != "pass"
        assert row["splice_eval_summary"]["splice_eval_status"] in {"unavailable", "failed"}
    assert result["limitations"]


@pytest.mark.parametrize("repeated", [True, False])
def test_a_name_only_legacy_result_requires_a_unique_name(tmp_path, monkeypatch, repeated):
    _, rows, _ = panel(tmp_path, monkeypatch, outcome="legacy", repeated=repeated)
    for row in rows:
        assert (row["stage_results"]["splice_eval"]["status"] == "pass") is (not repeated)


@pytest.mark.parametrize("info", [{"error": "failure"}, {"applied": True, "changed": True}, "corrupt"])
def test_invalid_filter_receipt_never_means_all_passed(info, tmp_path):
    from aso_agents.supplied_splice_results import supplied_splice_results

    tile = {"name": "sample", "input_row_id": "source"}
    row = dict(tile, delta_deletion=0.0)
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"rows": [row]}))
    results, notes = supplied_splice_results(
        [tile], {"scored_tiles_path": str(path), "constraint_filtering": info}, "TX"
    )
    assert results == [(row, "unknown")] and notes


def test_each_reference_keeps_its_own_unfiltered_file(tmp_path, monkeypatch):
    _, rows, paths = panel(tmp_path, monkeypatch, outcome="direct", groups=True)
    assert len(paths) == len(set(paths)) == 2
    for path, row in zip(paths, rows):
        (saved,) = json.loads(path.read_bytes())["rows"]
        assert saved["input_row_id"] == row["input_row_id"]
        assert saved["splice_reference_transcript"] == row["transcript_id"]
