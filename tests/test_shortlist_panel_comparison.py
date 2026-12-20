"""Report differences across a comparable panel without rescoring or editing the review."""
from copy import deepcopy
from pathlib import Path
import json

import pytest

from aso_agents.candidate_assessment import write_assessment_artifacts, off_target_evidence
from aso_agents.report_recommendations import recommendations_html
from aso_agents.shortlist_evidence import evidence_catalog, citation
from evals.panel_evidence import verified_sources
from test_shortlist_report_sources import fixture
from test_report_recommendation_browser import recommendation_data
from test_shortlist_review import pool


def panel(effect="inclusion", scores=(.123, .043, .089), counts=(13, 3, 8)):
    rows = []
    for i, (sequence, value, count) in enumerate(zip(pool(len(scores)), scores, counts, strict=True)):
        row = fixture(effect=effect, values=(value, value), Off_target_2mm_count=count,
                      splice_eval_model="model_1",
                      perturbation_model={"first":"deletion", "second":"replacement", "context_len":1000},
                      repeat_inventory_status="unavailable",
                      repeat_inventory_evidence={"status":"unavailable", "complete":False,
                                                 "basis":"mapping_inventory_missing"})
        row["synthesized_antisense_sequence"] = sequence["synthesized_antisense_sequence"]
        row["job_id"] = "example"
        row["selection_rank"] = i + 1
        rows.append(row)
    return rows


def render(tmp_path, rows):
    chosen = {}
    for entry in evidence_catalog(rows).values():
        candidate = entry["id"]
        path = "/contexts/0/candidate_assessment/unavailable_evidence"
        chosen[candidate] = dict(candidate_id=candidate, why_chosen="Rationale.", panel_role="Role.",
            tradeoff="Limitation.", evidence_paths=[path], evidence=[citation(entry,path)], comparison_evidence=[])
    review = dict(status="completed", recommendations=chosen, summary="Example.", size_reason="Three.")
    original = deepcopy((rows, review))
    paths = write_assessment_artifacts(rows, rows, {}, tmp_path, review=review)
    assert (rows, review) == original
    result = json.loads(Path(paths["recommended_shortlist_json"]).read_text())
    assert result["review"] == review
    verified = verified_sources(Path(paths["candidate_assessments_json"]), result)
    reports = [r["recommendation_review"] for r in result["records"]]
    data = recommendation_data(len(rows))
    for report, line in zip(reports, data["records"]):
        line["recommendation"] = report
        assert report["tradeoff"] == "Limitation."
        assert report["comparison_evidence"] == []
    return reports, verified, Path(paths["recommended_shortlist_md"]).read_text(), recommendations_html(data)


def test_comparable_panel_shows_the_prediction_and_the_competing_measure_in_each_entry(tmp_path):
    notes, verified, doc, page = render(tmp_path, panel())
    for note, facts in zip(notes, verified):
        summary = note["report_comparison"]
        assert summary in page and summary in doc
        assert "0.0430 to 0.1230" in summary and "3 to 13" in summary
        assert "two mismatches" in summary and "inclusion" in summary
        assert any(p.endswith("/repeat_inventory_evidence/status") and v=="unavailable"
                   for p,v in facts["own"].items())
        assert any(p.endswith("/repeat_inventory_evidence/complete") and v is False
                   for p,v in facts["own"].items())
        assert "repeat" in " ".join(note["report_checks"]).lower()
    assert "highest" in notes[0]["report_comparison"]
    assert "lowest" in notes[1]["report_comparison"]
    assert "fewest" in notes[1]["report_comparison"]
    assert "0.0890" in notes[2]["report_comparison"]
    assert page.index(notes[0]["report_comparison"]) < page.index("Why this ASO belongs in the panel")
    assert doc.index(notes[1]["report_comparison"]) < doc.rindex("Recorded checks")


@pytest.mark.parametrize("field", ["missing", "changed", "window", "strand", "predictor", "perturbation",
                                    "context", "search", "assembly", "job", "secondary", "unknown"])
def test_cross_panel_claim_requires_the_same_scope_for_every_entry(tmp_path, field):
    items = panel()
    bad = items[1]
    a = bad["source_annotations"]
    if field == "missing":
        bad["exon_objective_evidence"] = []
    elif field == "changed":
        bad["exon_objective_evidence"][0]["measurements"][0]["prediction"]["directional_mean"] = .78
    elif field == "window":
        bad["exon_objective_evidence"][0]["measurements"][0]["window_bp"] = 15
        a["splice_site_deltas"][0]["window_bp"] = 15
    elif field == "strand":
        bad["exon_objective_evidence"][0]["strand"] = "-"
    elif field == "predictor":
        a["splice_eval_model"] = "other"
    elif field == "perturbation":
        a["perturbation_model"]["first"] = "other"
    elif field == "context":
        a["perturbation_model"]["context_len"] = 999
    elif field == "search":
        del a["Off_target_2mm_count"]
    elif field == "assembly":
        a["off_target_search_provenance_by_species"]["organism"]["assembly"] = "other"
        bad["candidate_assessment"]["off_target"] = off_target_evidence(bad)
    elif field == "job":
        bad["job_id"] = "another"
    elif field == "secondary":
        bad["exon_objective_evidence"] *= 2
    elif field == "unknown":
        for item in items:
            del item["source_annotations"]["splice_eval_model"]
    recs, *_ = render(tmp_path, items)
    assert all("report_comparison" not in r for r in recs)


def test_same_displayed_value_does_not_break_ties_or_hide_missing_repeat_coverage(tmp_path):
    items = panel(scores=(.030003, .030002, .030001), counts=(2, 2, 2))
    items[0]["source_annotations"]["repeat_inventory_evidence"]["complete"] = True
    items[1]["source_annotations"].pop("repeat_inventory_evidence")
    notes, *_ = render(tmp_path, items)
    for note in notes:
        comparison = note.get("report_comparison","")
        assert all(term not in comparison for term in ("highest","lowest","fewest","most"))
    assert all("repeat" not in " ".join(note["report_checks"]).lower() for note in notes[:2])
    assert "repeat" in " ".join(notes[2]["report_checks"]).lower()


def test_skipping_direction_changes_the_comparison_and_duplicate_extremes_are_explicit(tmp_path):
    notes, *_ = render(tmp_path, panel("skipping", scores=(-.1,-.15,-.15), counts=(1, 3, 3)))
    assert "lowest" in notes[0]["report_comparison"] and "fewest" in notes[0]["report_comparison"]
    assert "skipping" in notes[1]["report_comparison"]
    assert "tied" in notes[1]["report_comparison"]
    assert "0.1500" in notes[1]["report_comparison"]


def test_html_comparison_is_escaped(tmp_path):
    data = recommendation_data(1)
    data["records"][0]["recommendation"]["report_comparison"] = "<em>unsafe</em>"
    page = recommendations_html(data)
    assert "<em>unsafe</em>" not in page and "&lt;em&gt;unsafe&lt;/em&gt;" in page


def test_changed_selection_context_cannot_reuse_a_pool_comparison():
    from aso_agents.shortlist_report_sources import report_recommendations
    rows = panel()
    reviews = {}
    for candidate, entry in evidence_catalog(rows).items():
        path = "/contexts/0/candidate_assessment/unavailable_evidence"
        reviews[candidate] = dict(candidate_id=candidate, evidence_paths=[path],
                                  evidence=[citation(entry,path)], comparison_evidence=[])
    chosen = deepcopy(rows)
    chosen[-1]["source_annotations"]["splice_eval_model"] = "replacement"
    after = report_recommendations(rows, chosen, {"status":"completed", "recommendations":reviews})
    assert all("report_comparison" not in item for item in after.values())
