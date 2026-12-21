"""Check the relationship between recorded channels and annotation using synthetic data."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest

from agents import function_tool
from aso_agents.research_context import binding_context
from aso_agents.research_evidence import (boundary_claim_issues, capture_predictions, lead_junction_report, lead_review,
                                          observe_predictions, trace_intervals)
from aso_agents.research_agent import run_research_panel
from test_research_evidence import catalog, intervals, score
from test_research_panel import REQUEST, call, inputs, proposal, script, submit


def recorded(strand="+", *, transcript="A.1", status="evaluated", pair_only=False,
             opposite=False, coincident=False, correct=False, n=1):
    ref = catalog(strand)
    row = dict(intervals((15, 18)), target_strand=strand)
    coverage = binding_context(row, ref)
    edges = coverage["flanking_edges"]["A.1"]
    inputs_, result = score()
    result["transcript_id"] = transcript
    tile = dict(inputs_[0], start=14, end=18, strand=strand)
    first = result["results"][0]["splice_site_deltas"][0]
    first["evaluation_status"] = status
    for kind, other in [("donor", "acceptor"), ("acceptor", "donor")]:
        first[kind]["position"] = edges[kind if correct else other]["base1"]
    if coincident:
        first["donor"]["position"] = first["acceptor"]["position"]
    if pair_only:
        first.update(delta_acceptor_deletion=None, delta_donor_replacement=None, delta_inclusion_deletion=0.6)
    result["results"] = [dict(tile, row_index=1, splice_site_deltas=[first])]
    source = deepcopy(result)
    with capture_predictions("genome.fa") as calls:
        for _ in range(n):
            observe_predictions([tile], result, prediction_strand=("-" if strand == "+" else "+") if opposite else strand)
    evidence = trace_intervals([row], calls, reference=ref)
    assert result == source
    return coverage, evidence


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("transcript", ["A.1", "A"])
def test_explicit_opposite_labels_are_disclosed_without_moving_scores(strand, transcript):
    coverage, evidence = recorded(strand, transcript=transcript)
    before = deepcopy(evidence)
    review = lead_review(coverage, evidence)
    assert not any(edge["recorded"] for edge in review["boundaries"])
    issues = review["boundary_role_check"]
    assert issues["count"] == 2
    assert {r["recorded_as"] for r in issues["examples"]} == {"acceptor", "donor"}
    for item in issues["examples"]:
        assert item["call"] == item["row"] == item["site"] == 1
        assert item["transcript"] == "A.1"
        edge = coverage["flanking_edges"]["A.1"][item["annotated_as"]]
        assert item["position"] == edge["base1"] and item["exon"] == edge["exon"]
        assert item["recorded_as"] != item["annotated_as"]
    report = lead_junction_report([coverage], evidence)
    assert "recorded as an acceptor" in report and "recorded as a donor" in report
    assert "Call 1, row 1" in report and "A.1" in report
    assert report.count("no site-specific value recorded") == 2
    assert evidence == before


@pytest.mark.parametrize("change", [
    {"correct": True}, {"opposite": True}, {"status": "outside_evaluated_window"},
    {"pair_only": True}, {"transcript": "B.5"}, {"transcript": "C"}, {"transcript": "A.2"},
    {"coincident": True},
])
def test_missing_evidence_and_shared_centers_are_not_reversals(change):
    coverage, evidence = recorded(**change)
    note = lead_review(coverage, evidence)
    assert "boundary_role_check" not in note
    if change.get("coincident"):
        assert sorted(x["recorded"] for x in note["boundaries"]) == [0, 1]


def test_bound_feedback_preserves_later_matching_measurement_and_full_trace():
    coverage, evidence = recorded(n=14)
    _, correct = recorded(correct=True)
    item = correct["ranked"][0]["observations"][0]
    evidence["ranked"][0]["observations"].append(dict(item, call=15))
    evidence["runs"].append(dict(correct["runs"][0], call=15))
    note = lead_review(coverage, evidence)
    assert all(a["recorded"] == 1 and a["examples"][0]["call"] == 15 for a in note["boundaries"])
    assert note["boundary_role_check"]["count"] == 28
    assert len(note["boundary_role_check"]["examples"]) <= 4
    assert len(evidence["ranked"][0]["observations"]) == 15
    claim = {"preservation": "The donor changed by −0.004."}
    assert not boundary_claim_issues([claim], [coverage], evidence)


@pytest.mark.parametrize("description,flagged", [
    ("The change in the acceptor was −0.004.", True),
    ("The site-window deltas were -4e-3 and 0.", True),
    ("3′SS changed by -0.0040.", True),
    ("The donor changed by 0.004.", False),
    ("The acceptor score changed by −0.0049.", False),
    ("An unrelated reading was −0.004.", False),
    ("Distance to the donor is −0.004 kb.", False),
    ("Donor change expressed as a percentage is −0.004%.", False),
    ("A junction of NM_01234.1 was annotated.", False),
    ("No donor prediction is available.", False),
])
def test_only_flag_overlapping_precision_and_scope(description, flagged):
    coverage, evidence = recorded()
    errors = boundary_claim_issues([{"preservation": description}], [coverage], evidence)
    assert bool(errors) == flagged


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_conflicting_prose_requires_a_correction_and_both_exports_explain_why(
        provider, monkeypatch, inputs, tmp_path):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")

    @function_tool
    def analyze():
        tiles, data = score()
        tile = dict(tiles[0], start=0, end=4)
        site = data["results"][0]["splice_site_deltas"][0]
        site["acceptor"]["position"] = 4
        site["donor"]["position"] = 9
        data.update(transcript_id="TEST.2", results=[dict(tile, row_index=1, splice_site_deltas=[site])])
        observe_predictions([tile], data)
        return {"metadata": "Read synthetic records."}

    draft = proposal()
    draft["entries"][0]["preservation"] = "Acceptor change was −4.0e−3."
    fixed = proposal()
    fixed["entries"][0]["preservation"] = "The acceptor change is unmeasured."
    seen = script(monkeypatch, [call("analyze", {}, 1)], submit(draft, 2), submit(fixed, 3))
    dest = tmp_path / "result"
    result = run_research_panel(REQUEST, tools=[analyze], output_dir=dest, **inputs)
    assert result["status"] == "completed" and result["submissions"] == 2
    first = json.loads((dest / "proposal-001.json").read_text())
    assert first["proposal"] == draft and first["errors"] and "boundary" in first["errors"][0]
    assert "boundary_role_check" in seen[2]["input"][-1]["output"]
    assert first["lead_review"]["boundary_role_check"]["count"] == 2
    report = Path(result["report"]).read_text()
    assert "−4.0e−3" not in report
    assert report.index("Boundary check") < report.index(fixed["decision"])
    assert fixed["entries"][0]["preservation"] in report
    with (dest / "delivery/candidates/recommended_shortlist.csv").open() as handle:
        rank1, rank2 = csv.DictReader(handle)
    assert "Call 1" in rank1["boundary_check"] and not rank2["boundary_check"]
    assert rank1["preservation"] == fixed["entries"][0]["preservation"]
    assert rank2["preservation"] == fixed["entries"][1]["preservation"]
