"""Equality of input text is separate from prediction scope and reference identity."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest

from aso_agents.research_evidence import capture_predictions, observe_predictions, trace_intervals
from aso_agents.research_measurements import measurement_rows, prediction_coverage, rank_comparison
from aso_agents.research_panel import publish
from test_research_evidence import catalog, intervals, score


def linked(fields, ranked="AAAA", repeats=1):
    tiles, output = score()
    tiles[0].pop("antisense")
    tiles[0].update(fields)
    original = deepcopy((tiles, output))
    with capture_predictions("genome.fa") as calls:
        for _ in range(repeats):
            assert observe_predictions(tiles, output) is output
    assert (tiles, output) == original
    entry = dict(intervals((8, 11)), antisense_5to3=ranked)
    before = deepcopy(calls)
    evidence = trace_intervals([entry], calls)
    assert calls == before
    assert "AAAA" not in json.dumps(evidence)
    assert "CCCA" not in json.dumps(evidence)
    return entry, calls, evidence


@pytest.mark.parametrize(("fields", "ranked", "check"), [
    ({"antisense": "AAAA"}, "AAAA", "same antisense text"),
    ({"5′ to 3′-antisense": " aAuA "}, "AATA", "same antisense text"),
    ({"ASO": "CCCA"}, "AAAA", "different antisense text"),
    ({"antisense_5to3": "CCCA"}, "AAAA", "different antisense text"),
    ({"Sequence": "AAAA"}, "AAAA", "same text, role unspecified"),
    ({"seq": "CCCA"}, "AAAA", "different text, role unspecified"),
    ({"seq": "AAAA", "declared_sequence_role": "target"}, "AAAA", "target field only"),
    ({"Sequence": "CCCA", "sequence_role": "antisense"}, "AAAA", "different antisense text"),
    ({"sequence": "TTTT", "antisense": "AAAA", "sequence_role": "target"}, "AAAA", "same antisense text"),
    ({"sequence": "AAAA", "sequence_role": "target", "declared_sequence_role": "antisense"}, "AAAA", "unverified"),
    ({"sequence": "AAAA", "antisense": "CCCA"}, "AAAA", "unverified"),
    ({"antisense": "=untrusted"}, "AAAA", "unverified"),
    ({"irrelevant": "AAAA"}, "AAAA", "unverified"),
    ({}, "AAAA", "unverified"),
    ({"antisense": "AAAA"}, "", "unverified"),
])
def test_inputs_remain_distinct_from_location(fields, ranked, check):
    entry, _, evidence = linked(fields, ranked)
    trace, = evidence["ranked"]
    item, = trace["observations"]
    assert item["input_sequence_check"] == check
    rows = list(measurement_rows([entry], evidence))
    assert [r["input_sequence_check"] for r in rows] == [check, check]
    assert [r["delta_acceptor_deletion"] for r in rows] == [0, None]


def test_differing_text_does_not_change_which_site_values_are_reported(tmp_path):
    entry, calls, evidence = linked({"sequence": "CCCA"}, repeats=2)
    _, _, same = linked({"antisense": "AAAA"})
    item = evidence["ranked"][0]["observations"][0]
    assert item["sites"] == same["ranked"][0]["observations"][0]["sites"]
    entry.update(site="test", rationale="example", preservation="unmeasured")
    draft = dict(entries=[entry], chemistry="as supplied", decision="example", limitations="unknown")
    saved = publish(tmp_path / "delivery", draft, catalog(), [{}], observations=calls)
    report = Path(saved["report"]).read_text()
    assert "2 of 2" in report.split("## Preferred site")[0]
    assert "sequence text" in report.split("## Preferred site")[0]
    assert "different text, role unspecified" in Path(saved["measurements"]).read_text()
    with Path(saved["table"]).open(newline="") as f:
        line, = csv.DictReader(f)
    assert "2 of 2" in line["prediction_coverage"]
    assert report.count("sequence text differs") == 1
    assert "CCCA" not in report
    assert "CCCA" not in Path(saved["measurements"]).read_text()


def test_reused_coordinate_does_not_reuse_a_previous_identity_check():
    good, calls, _ = linked({"antisense": "AAAA"})
    bad = dict(good, rank=2, antisense_5to3="CCCA")
    evidence = trace_intervals([bad, good], calls)
    assert [t["observations"][0]["input_sequence_check"] for t in evidence["ranked"]] == [
        "different antisense text", "same antisense text"]
    assert [row.get("different_input_rows", 0) for row in rank_comparison(evidence)["entries"]] == [1, 0]


def test_legacy_sources_and_large_reports_preserve_scope():
    entry, calls, evidence = linked({"ASO": "CCCA"}, repeats=10)
    rows = rank_comparison(evidence)["entries"]
    assert "coverage" not in rows[0] and rows[0]["different_input_rows"] == 10
    trace, = evidence["ranked"]
    assert "10 of 10" in prediction_coverage(trace, {})
    for c in calls:
        for records in c["rows"].values():
            for item in records:
                item.pop("input_text", None)
    old = trace_intervals([entry], calls)
    assert all(row["input_sequence_check"] == "unverified" for row in measurement_rows([entry], old))
    assert "different_input_rows" not in rank_comparison(old)["entries"][0]


def test_repeated_locations_keep_skipped_rows_and_unlinked_ranks_distinct():
    tiles, output = score()
    tiles.extend([dict(tiles[0], antisense="CCCA"), dict(tiles[0], antisense=None)])
    output["results"].extend([
        dict(output["results"][0], row_index=2, antisense="CCCA"),
        {"row_index": 3, "splice_eval_status": "skipped_invalid_input", "splice_eval_skip_reason": "missing"},
    ])
    with capture_predictions("genome.fa") as calls:
        observe_predictions(tiles, output)
    entries = [dict(intervals((8, 11)), antisense_5to3="AAAA"),
               dict(intervals((19, 22)), rank=2, antisense_5to3="AAAA")]
    evidence = trace_intervals(entries, calls)
    rows = list(measurement_rows(entries, evidence))
    assert [(r["input_row"], r["input_sequence_check"], r["delta_acceptor_deletion"]) for r in rows] == [
        (1, "same antisense text", 0), (1, "same antisense text", None),
        (2, "different antisense text", 0), (2, "different antisense text", None),
        (3, "unverified", None), (None, None, None),
    ]
    chosen, other = rank_comparison(evidence)["entries"]
    assert chosen["different_input_rows"] == 1
    assert "1 of 3" in chosen["coverage"]
    assert "different_input_rows" not in other
    assert "No linked" in other["coverage"]


def test_null_check_in_earlier_record_cannot_create_a_difference():
    _, _, evidence = linked({"antisense": "AAAA"})
    evidence["ranked"][0]["observations"][0]["input_sequence_check"] = None
    entry, = rank_comparison(evidence)["entries"]
    assert "different_input_rows" not in entry
