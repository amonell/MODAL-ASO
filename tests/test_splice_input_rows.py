"""Check import and row accounting without any predictor or remote lookup."""
import importlib
import json
import sys
from types import SimpleNamespace

import pytest

from aso_agents import splice_coverage
from test_structural_event_binding import conversion_fixture

from aso_agents.pipeline import scoring as pipeline_scoring


def row(**extra):
    return dict(name="example", chrom="chr8", start=2000, end=2004, strand="+", **extra)


def evaluate(tmp_path, monkeypatch, backend, rows, *, allow_fixture=False, sites=None):
    scoring = importlib.import_module("aso_agents.splicing_agent")
    goal, _ = conversion_fixture()
    goal["exon_label"] = 3
    tiles = tmp_path / "tiles.json"
    tiles.write_text(json.dumps({"rows": rows}))
    monkeypatch.setattr(
        scoring,
        "resolve_splice_eval_backend",
        lambda *_: {
            "backend": backend,
            "species": "mouse" if backend == "openspliceai" else "human",
            "model": "fixture",
        },
    )
    monkeypatch.setattr(
        scoring, "get_transcript_structure", lambda *_: pytest.fail("Unexpected reference lookup")
    )
    if not allow_fixture:
        monkeypatch.setattr(scoring, "splice_root", lambda: pytest.fail("Unexpected model load"))
    monkeypatch.setattr(scoring, "get_species_config", lambda *_: SimpleNamespace(genome_fasta=tiles))
    return scoring.evaluate_splice_shifts_on_tiles(str(tiles), "TXIN.4", json.dumps(goal), splice_sites_json=sites)


@pytest.mark.parametrize("backend", ["splicetransformer", "openspliceai"])
@pytest.mark.parametrize("invalid", [
    {"acceptor": {"position": 2000}, "donor": None},
    {"donor": {"position": 2030}},
    {"acceptor": 2000, "donor": {"position": 2030}},
    {"acceptor": {"position": 2000}, "donor": {"start": 2030, "position": False}},
    {"acceptor": {"position": 0}, "donor": {"position": 2030}},
    {"acceptor": {"position": 2000.5}, "donor": {"position": 2030}},
    {"acceptor": {"pos": 1999, "bp": 2000}, "donor": {"coordinate": 2030}},
    {"acceptor": {"position": 2000}, "donor": {"start": 2030, "end": 2028}},
    {"acceptor": {"position": 2000}, "donor": {"start": 2030, "position": 2028}},
    None, "site", {},
])
def test_invalid_explicit_sites_never_trigger_an_exon_fallback_or_partial_run(tmp_path, monkeypatch, backend, invalid):
    valid = {"acceptor": {"position": 2000}, "donor": {"position": 2030}}
    for n, items in enumerate(([invalid], [valid, invalid, valid]), start=1):
        result = evaluate(tmp_path, monkeypatch, backend, [row(sequence="ACGT")],
                          sites=json.dumps({"sites": items}))
        assert list(result) == ["error"]
        assert f"Splice site {n}." in result["error"] and "No sites were evaluated" in result["error"]


@pytest.mark.parametrize("explicit", ["[]", '{"sites":[]}', 'null', '[', '', '{"sites": null}'])
def test_empty_or_malformed_explicit_list_is_distinct_from_omission(tmp_path, monkeypatch, explicit):
    result = evaluate(tmp_path, monkeypatch, "splicetransformer", [row(sequence="ACGT")], sites=explicit)
    assert list(result) == ["error"]


def test_existing_point_and_interval_conventions_remain_supported():
    from aso_agents.splice_inputs import explicit_sites
    for record in (
        {"acceptor": {"position": "3", "start": 1, "end": 4}, "donor": {"bp": 19}},
        {"acceptor_site": {"start": 2, "end": 4}, "donor_site": {"coordinate": 19}},
        {"acceptor": {"start": 3.0}, "donor": {"end": 19}},
    ):
        for container in (record, [record], {"sites": [record]}):
            site, = explicit_sites(container)
            assert site[0] == record and site[3:] == (3, 19)


@pytest.mark.parametrize("backend", ["splicetransformer", "openspliceai"])
def test_invalid_submissions_return_one_explanation_per_row_before_loading_a_model(
    tmp_path, monkeypatch, backend
):
    scoring = importlib.import_module("aso_agents.splicing_agent")
    monkeypatch.setattr(scoring, "Fasta", lambda *_: pytest.fail("Unexpected file load"))
    rows = [
        row(),
        row(sequence=""),
        row(antisense="CCC"),
        row(Sequence="ACGT", aso_sequence="TGCA"),
        {**row(seq="ACGT"), "start": 9.5},
        None,
    ]
    result = evaluate(tmp_path, monkeypatch, backend, rows)
    assert result["count"] == result["skipped_count"] == len(rows)
    assert result["evaluated_count"] == 0
    assert [item["row_index"] for item in result["results"]] == list(range(1, len(rows) + 1))
    for item, hint in zip(
        result["results"], ("sequence", "sequence", "length", "conflict", "integer", "object")
    ):
        assert item["splice_eval_status"] == "skipped_invalid_input"
        assert hint in item["splice_eval_skip_reason"].lower()
        assert item["delta_inclusion_deletion"] is None and item["delta_inclusion_replacement"] is None
        assert not splice_coverage.measured_row(item)


@pytest.mark.parametrize(
    "heading",
    [
        "Sequence",
        "seq",
        "Oligo",
        "ASO",
        "five_prime_antisense",
        "Antisense",
        "antisense_5to3",
        "ANTISENSE_5PRIME",
        "aso_sequence",
        "antisense_sequence",
        "five_prime_antisense_sequence",
        "aso_5p",
        "antisense_5p_to_3p",
    ],
)
def test_sequence_aliases_have_the_same_meaning(heading):
    from aso_agents.splice_inputs import prepare_rows

    original = row(**{heading: "ACGT"})
    tiles, skipped = prepare_rows([original])
    assert tiles == prepare_rows([row(sequence="ACGT")])[0]
    assert not skipped and len(tiles) == 1
    assert original == row(**{heading: "ACGT"})


def test_tile_and_antisense_can_describe_opposite_strands_of_the_same_interval():
    from aso_agents.splice_inputs import prepare_rows

    native = row(
        Sequence="AAGG", synthesized_antisense_sequence="CCUU", sequence_role="target_site_sequence"
    )
    exported = row(sequence="AAGG", five_prime_antisense="CCTT", aso_sequence="CCUU")
    tiles, errors = prepare_rows([native, exported])
    assert not errors and [tile.length for tile in tiles] == [4, 4]
    assert native["Sequence"] == "AAGG" and exported["five_prime_antisense"] == "CCTT"


@pytest.mark.parametrize(
    "bad",
    [
        row(five_prime_antisense="AAGG", aso_sequence="CCTT"),
        row(Sequence="AAGG", sequence_role="antisense_oligo_sequence", aso_sequence="CCTT"),
        row(Sequence="AAGG", sequence_role="target_site_sequence", aso_sequence="AAGG"),
        row(Sequence="AAGG", synthesized_antisense_sequence="CCTA"),
        row(Sequence="AAGG", five_prime_antisense="CCTTT", aso_sequence="CCTTT"),
    ],
)
def test_explicit_roles_and_interval_size_take_precedence_over_aliases(bad):
    from aso_agents.splice_inputs import prepare_rows

    tiles, errors = prepare_rows([bad])
    assert not tiles and len(errors) == 1
    assert errors[0]["splice_eval_status"] == "skipped_invalid_input"


@pytest.mark.parametrize(
    "bad",
    [
        row(target_sequence="ACGT"),
        row(antisense_3to5="ACGT"),
        row(antisense=None),
        row(antisense="----"),
        row(antisense="AAAA", seq="TTTT", declared_sequence_role="antisense_oligo_sequence"),
        row(seq="A C "),
        row(seq=["A", "C", "G", "T"]),
        {**row(seq="ACGT"), "start": True},
        {**row(seq="ACGT"), "end": 2000},
        {**row(seq="ACGT"), "start": -4, "end": 0},
        {**row(seq="ACGT"), "strand": ""},
        {**row(seq="ACGT"), "chrom": None},
    ],
)
def test_no_guessing_the_missing_field(bad):
    from aso_agents.splice_inputs import prepare_rows

    tiles, skipped = prepare_rows([bad])
    assert not tiles and len(skipped) == 1
    assert skipped[0]["splice_eval_status"] == "skipped_invalid_input"


def test_preserve_input_indices_and_allow_exact_copies_of_a_column():
    from aso_agents.splice_inputs import prepare_rows

    valid = {
        "chrOmOSome": "chr8",
        "ChromStart": "2000",
        "chromEnd": "2004",
        "strand": 1,
        "id": "x",
        "sequence": "acgt",
        "five_prime_antisense_seq": "ACGT",
        "ASO": "ACGT",
    }
    tiles, skipped = prepare_rows([None, valid, row(aso=""), row(aso="ACGT")])
    assert [item.index for item in tiles] == [2, 4]
    assert [item.name for item in tiles] == ["x", "example"]
    assert [item["row_index"] for item in skipped] == [1, 3]


def test_reconcile_missing_and_unmeasured_outputs_without_losing_real_zeros():
    from aso_agents.splice_inputs import account_rows

    rows = [row(Sequence="ACGT") for _ in range(4)]
    data = [
        {"row_index": 4, "delta_inclusion_deletion": 0.0},
        {
            "row_index": 2,
            "splice_eval_status": "skipped_no_nearby_splice_site",
            "splice_eval_skip_reason": "outside range",
        },
        {"row_index": 1, "delta_inclusion_deletion": None},
    ]
    result = account_rows(rows, data)
    assert result["count"] == 4 and result["evaluated_count"] == 1 and result["skipped_count"] == 3
    one, two, three, four = result["results"]
    assert [x["row_index"] for x in result["results"]] == [1, 2, 3, 4]
    assert one["splice_eval_status"] == "skipped_no_measurement"
    assert two["splice_eval_skip_reason"] == "outside range"
    assert three["splice_eval_status"] == "skipped_no_backend_result"
    assert four["delta_inclusion_deletion"] == 0 and splice_coverage.measured_row(four)
    with pytest.raises(ValueError, match="invalid_row_index"):
        account_rows(rows, [data[0], data[0]])


def fake_models(tmp_path, monkeypatch, open_response):
    """A placeholder return from each backend, with no reference data or predictions."""
    scoring = importlib.import_module("aso_agents.splicing_agent")

    class FixtureFile:
        def __init__(self, *_):
            pass

        def get_seq(self, chrom, left, right):
            if chrom not in ("chr8", "8"):
                raise KeyError(chrom)
            return SimpleNamespace(seq="N" * (right - left + 1))

        def close(self):
            pass

    monkeypatch.setattr(scoring, "Fasta", FixtureFile)
    monkeypatch.setattr(scoring, "_call_openspliceai", open_response)
    monkeypatch.setattr(scoring, "splice_root", lambda: tmp_path)
    monkeypatch.setattr(scoring, "delta_metrics", lambda *a, **kw: {"pair": 0.0})
    monkeypatch.setattr(scoring, "paired_evidence", lambda *a, **kw: {})
    for rel in ("tasks_annotate_mutations.py", "model/weights/SpTransformer_pytorch.ckpt"):
        file = tmp_path / rel
        file.parent.mkdir(exist_ok=True, parents=True)
        file.touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(
        sys.modules,
        "tasks_annotate_mutations",
        SimpleNamespace(
            SpTransformerDriver=lambda **kw: SimpleNamespace(
                calc_snp_misaligned=lambda *a, **kw: (None, None)
            ),
            SNPIntervalMutated=lambda *a: None,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=None))


@pytest.mark.parametrize("backend", ["openspliceai", "splicetransformer"])
def test_mixed_inputs_flow_through_both_backends_without_rank_shifts(tmp_path, monkeypatch, backend):
    def first_or_last(payload):
        assert [request["id"] for request in payload["requests"]] == ["tile_2", "tile_5"]
        return {
            "results": [
                {"id": key, "metrics": {"deletion": {"pair": 0.0}}} for key in ("tile_5", "tile_2")
            ]
        }

    fake_models(tmp_path, monkeypatch, first_or_last)
    rows = [
        row(aso="AAA"),
        row(antisense_5p="AAAA"),
        None,
        {**row(Sequence="ACGT"), "chrom": "missing"},
        row(seq="TGCA"),
    ]
    result = evaluate(tmp_path, monkeypatch, backend, rows, allow_fixture=True)
    assert result["count"] == 5 and result["evaluated_count"] == 2 and result["skipped_count"] == 3
    assert result["splice_eval_backend"] == backend
    assert [r["row_index"] for r in result["results"]] == [1, 2, 3, 4, 5]
    assert [r["delta_inclusion_deletion"] for r in result["results"]] == [None, 0.0, None, None, 0.0]
    assert result["results"][3]["splice_eval_status"] == "skipped_reference_unavailable"


@pytest.mark.parametrize("backend", ["splicetransformer", "openspliceai"])
def test_research_captures_raw_backend_without_changing_it(tmp_path, monkeypatch, backend):
    from aso_agents.research_evidence import capture_predictions, trace_intervals
    from aso_agents.artifact_io import json_sha256
    fake_models(tmp_path, monkeypatch, lambda _: {
        "results": [{"id": "tile_1", "metrics": {"deletion": {"pair": 0.0}}}]})
    data = [row(seq="AAAA")]
    with capture_predictions(tmp_path / "tiles.json") as calls:
        result = evaluate(tmp_path, monkeypatch, backend, data, allow_fixture=True)
    entry = {"rank": 1, "chrom": "chr8", "target_strand": "+", "allele": "reference",
             "blocks": [{"start1": 2001, "end1": 2004}]}
    evidence = trace_intervals([entry], calls)
    run, = evidence["runs"]
    assert run["result_digest"] == json_sha256(result)
    assert run["tiles_digest"] == json_sha256(data)
    assert run["method"]["predictor"].lower().startswith(backend)
    assert evidence["ranked"][0]["observations"][0]["row"] == 1


@pytest.mark.parametrize("backend", ["splicetransformer", "openspliceai"])
def test_reporting_distinguishes_bed_from_computed_strand(tmp_path, monkeypatch, backend):
    from aso_agents.research_evidence import capture_predictions, trace_intervals
    fake_models(tmp_path, monkeypatch, lambda _: {
        "results": [{"id": "tile_1", "metrics": {"deletion": {"pair": 0.0}}}]})
    data = [dict(row(seq="AAAA"), strand="-")]
    with capture_predictions(tmp_path / "tiles.json") as calls:
        result = evaluate(tmp_path, monkeypatch, backend, data, allow_fixture=True)
    entry = {"rank": 1, "chrom": "chr8", "target_strand": "+", "allele": "reference",
             "blocks": [{"start1": 2001, "end1": 2004}]}
    assert result["results"][0]["strand"] == "-"
    trace, = trace_intervals([entry], calls)["ranked"]
    if backend == "splicetransformer":
        match, = trace["observations"]
        assert match["prediction_strand"] == "+" and match["input_strand"] == "-"
    else:
        assert trace["opposite_strand_calls"] == [1]
        assert trace["observations"] == []


@pytest.mark.parametrize("ids", [["tile_1", "tile_1"], ["tile_3"], [None]])
def test_duplicate_unknown_or_absent_response_ids_are_not_matched_by_position(
    tmp_path, monkeypatch, ids
):
    fake_models(tmp_path, monkeypatch, lambda payload: {"results": [{"id": i} for i in ids]})
    result = evaluate(tmp_path, monkeypatch, "openspliceai", [row(seq="AAAA")], allow_fixture=True)
    assert result["error"] == "openspliceai_invalid_result_id"


def test_false_and_null_are_not_returns_of_numeric_zero(tmp_path, monkeypatch):
    fake_models(
        tmp_path,
        monkeypatch,
        lambda payload: {
            "results": [
                {"id": "tile_1", "metrics": {"deletion": {"pair": False}, "replacement": {"pair": None}}}
            ]
        },
    )
    result = evaluate(tmp_path, monkeypatch, "openspliceai", [row(seq="AAAA")], allow_fixture=True)
    assert result["evaluated_count"] == 0
    assert result["results"][0]["splice_eval_status"] == "skipped_no_measurement"


def test_status_reflects_numeric_results_at_each_site_even_in_partially_measured_rows():
    from aso_agents.splice_inputs import account_rows

    unavailable = {
        "label": "a",
        "evaluation_status": "evaluated",
        "delta_acceptor_deletion": None,
        "delta_direction": 1,
    }
    scored = {"label": "b", "evaluation_status": "evaluated", "delta_acceptor_deletion": 0.0}
    outside = {
        "label": "c",
        "evaluation_status": "outside_evaluated_window",
        "delta_donor_deletion": 0.0,
    }
    missing = {"label": "d", "evaluation_status": "unavailable", "delta_acceptor_replacement": 0.0}
    data = [
        {"row_index": 1, "splice_site_deltas": [unavailable, scored, outside]},
        {"row_index": 2, "splice_site_deltas": [unavailable, missing, outside]},
    ]
    result = account_rows([row(seq="AAAA"), row(seq="GGGG")], data)
    assert result["evaluated_count"] == 1
    first, second = result["results"]
    assert [site["evaluation_status"] for site in first["splice_site_deltas"]] == [
        "unavailable",
        "evaluated",
        "outside_evaluated_window",
    ]
    assert second["splice_eval_status"] == "skipped_no_measurement"
    assert unavailable["evaluation_status"] == "evaluated"


def test_scored_file_keeps_skips_and_clears_stale_results(tmp_path, monkeypatch):
    from run_goal_intake import filter_tiles_json
    from aso_agents import pipeline_tools
    from aso_agents.splice_inputs import skipped

    stale = {
        "splice_eval_status": "skipped_no_measurement",
        "splice_eval_skip_reason": "old",
        "delta_names": "old",
        "delta_deletion": "0.5",
        "delta_replacement": "0.25",
    }
    path = tmp_path / "input.json"
    rows = [None, {**row(seq="TGTA"), **stale}, {**row(seq="AAA"), **stale}]
    path.write_text(json.dumps({"rows": rows}))
    outputs = [
        skipped(1, None, "Not an object"),
        {"row_index": 2, "delta_inclusion_deletion": 0.0},
        skipped(3, "example", "Length mismatch"),
    ]
    monkeypatch.setattr(
        pipeline_scoring, "evaluate_splice_shifts_on_tiles", lambda **kw: {"results": outputs}
    )
    monkeypatch.setattr(pipeline_scoring, "_annotate_repeat_risk_json", lambda **kw: {})
    result = pipeline_tools._run_splice_eval_on_tiles_json(
        initial_tiles_path=str(path),
        structured_goal={},
        transcript_id="TXIN",
        patient_reference_fasta=None,
        splice_sites_json=None,
        runtime=SimpleNamespace(filter_tiles_json=filter_tiles_json),
    )
    assert result["evaluated"] == 1 and result["skipped_count"] == 2
    first, second, third = json.loads((tmp_path / "scored_tiles.json").read_text())["rows"]
    assert first["splice_eval_skip_reason"] == "Not an object" and first["row_index"] == 1
    assert second["delta_inclusion_deletion"] == 0 and not second.get("splice_eval_skip_reason")
    assert third["splice_eval_skip_reason"] == "Length mismatch"
    assert all(not r.get("delta_names") for r in (first, second, third))
    assert json.loads(path.read_text())["rows"] == rows


@pytest.mark.parametrize(
    "value,scored",
    [
        ("NA, NA", False),
        ("NA, 0.0", True),
        ("0.0, NA", True),
        ("-0.12, NA", True),
        ("N/A, NaN", False),
        (["NA", None], False),
        ([None, 0], True),
        ([None, False], False),
    ],
)
def test_export_and_saved_stage_agree_when_only_site_names_survive(value, scored):
    from aso_agents import pipeline_tools as pipeline

    record = {"delta_names": "first, second", "delta_deletion": value, "delta_replacement": "NA, NA"}
    assert pipeline._v2_excel_has_splice_delta(record) is scored
    assert (pipeline._splice_stage_from_scored_row(record)["status"] == "pass") is scored
    assert (pipeline._v2_excel_expand_row(record).get("splice_eval_status") == "scored") is scored


@pytest.mark.parametrize("status", ["outside_evaluated_window", "unavailable"])
def test_structured_omission_overrides_an_old_spreadsheet_placeholder(status):
    from aso_agents import pipeline_tools as pipeline

    record = {
        "delta_names": "site",
        "delta_deletion": "0.0",
        "delta_replacement": "0.0",
        "splice_site_deltas": [
            {"label": "site", "evaluation_status": status, "delta_inclusion_deletion": 0.0}
        ],
    }
    assert not splice_coverage.measured_row(record)
    assert not pipeline._v2_excel_has_splice_delta(record)
    assert pipeline._splice_stage_from_scored_row(record)["status"] != "pass"
