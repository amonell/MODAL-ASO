"""A successful delivery must respect the reply specifying the user's physical exon."""
from copy import deepcopy
import json
import re

import pytest

from evals import grading, suite
from test_curated_exon_nomenclature import fixture


def test_confirmation_script_bound_to_both_locations_and_the_exact_reference():
    case = suite.load_suite()[0]["smn2_restoration"]
    match = re.compile(case["reply"]["match"], re.I)
    text = ("Which location do you intend for exon 7 on ENST00000380743.9 (GRCh38), "
            "chr5:70070641–70070751 (ordinal 7), or chr5:70076521–70076574 (ordinal 8)?")
    assert match.search(text)
    for old in ("exon 7", "ENST00000380743.9", "GRCh38", "70070641", "70076574", "ordinal 8"):
        assert not match.search(text.replace(old, "other"))
    assert case["reply"]["text"] not in case["request"]
    missing = deepcopy(case)
    del missing["reply"]
    with pytest.raises(ValueError, match="incomplete exon clarification"):
        suite.validate(missing)


@pytest.mark.parametrize("negative", [True, False])
def test_scope_check_uses_the_saved_reference_and_the_confirmed_exon(negative):
    _, entry = fixture(negative=negative)
    transcript = entry["metadata"]["versioned_id"]
    exon = entry["exons_tx"][2]
    expected = {"transcript": transcript, "ordinal": 3, "chrom": entry["chrom"],
                "start": exon["start"], "end": exon["end"]}
    answer = {"ordinal": 3, "quote": "Use ordinal 3"}
    rule = {"status": "resolved", "selected_transcript_id": transcript,
            "numbering_instruction": {"quote": "Use its exon numbering", "exons": [2],
                                      "transcript": transcript, "ordinal_confirmation": answer}}
    goal = {"design_programs": [{"exon_label": 2, "exon_index": 3, "transcript_id": transcript}],
            "isoform_transcripts": {"selected": entry}, "transcript_rule_resolution": rule}
    gold = {"program": {"exon_label": 2}, "confirmed_exon": expected}
    assert not grading.check_confirmed_exon(goal, gold)
    goal["design_programs"][0]["exon_label"] = "2"
    assert not grading.check_confirmed_exon(goal, gold)
    assert grading.program_matches(goal["design_programs"][0], gold["program"])
    goal["evaluation_targets"] = [{"exon_label": 2, "exon_index": 2, "transcript_id": transcript}]
    assert "saved target" in grading.check_confirmed_exon(goal, gold)[0]
    del goal["evaluation_targets"]
    for other_label in ("02", "2a", 2.0, True, None):
        assert not grading.program_matches({"exon_label": other_label}, gold["program"])
    for key, changed in (("start", 0), ("end", 0), ("chrom", "chr20"), ("transcript", "OTHER"), ("ordinal", 2)):
        other = {**gold, "confirmed_exon": {**expected, key: changed}}
        assert grading.check_confirmed_exon(goal, other)
    answer.clear()
    assert grading.check_confirmed_exon(goal, gold)
    assert not grading.check_confirmed_exon(goal, {"program": {}})


def test_interval_check_independently_checks_review_and_delivered_location(tmp_path):
    gold = {"program": {"exon_label": 2}, "confirmed_exon": {
        "ordinal": 3, "transcript": "TX.4", "chrom": "chr9", "start": 811, "end": 909}}
    report = tmp_path / "report.md"
    line = "The user confirmed transcript ordinal 3 on TX.4 (GRCh38 chr9:811–909, one-based inclusive)."
    report.write_text(line)
    plan = tmp_path / "artifacts/design/jobs/a/strategy_router_debug/deterministic_plan.atomic.json"
    plan.parent.mkdir(parents=True)
    seen = []

    def check():
        return grading.check_confirmed_review(tmp_path, report, gold, lambda path: seen.append(path) or path)

    assert "Missing splice review evidence" in check()[0]
    feature = {"requested_exon_label": "2", "resolved_transcript_ordinal": 3,
               "reference_transcript_id": "TX.4", "chrom": "chr9", "start": 811, "end": 909}

    def save(status="resolved", **values):
        objectives = [{"identity": {**feature, **values}, "status": status}]
        plan.write_text(json.dumps({"safeguard_selection_audit": {
            "model_review": {"context": {"exon_objectives": objectives}}}}))

    save()
    assert not check() and seen == [plan]
    for field, value in [("resolved_transcript_ordinal", 2), ("reference_transcript_id", "TX.3"),
                         ("start", 812), ("end", 910), ("chrom", "chr10"), ("status", "unresolved")]:
        save(**{field: value})
        assert "Splice review used" in check()[0]
    save()
    for value in ("ordinal 3", "TX.4", "chr9", "811", "909"):
        report.write_text(line.replace(value, "other"))
        assert "report did not identify" in check()[0]
    assert not grading.check_confirmed_review(tmp_path, report, {}, None)
