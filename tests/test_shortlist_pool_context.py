"""Describe score overlap outside the selected list, without changing the selection."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from aso_agents.candidate_assessment import write_assessment_artifacts
from aso_agents.report_explorer_data import project_run
from aso_agents.report_recommendations import recommendations_html
from aso_agents.shortlist_evidence import citation, evidence_catalog, molecule_id
from evals.panel_evidence import verified_sources
from test_shortlist_panel_comparison import panel


def export(tmp_path, rows, *, selected=(0, 1), change=None):
    eligible = {k: v for k, v in evidence_catalog(rows).items() if v["eligible"]}
    chosen = [rows[i] for i in selected]
    ids = [molecule_id(r) for r in chosen]
    path = "/contexts/0/candidate_assessment/unavailable_evidence"
    recommendations = {k: dict(candidate_id=k, why_chosen="Example.", tradeoff="Limit.",
        panel_role="Role.", evidence_paths=[path], evidence=[citation(eligible[k], path)], comparison_evidence=[])
        for k in ids}
    review = dict(status="completed", selected_ids=list(ids), ranked_ids=list(eligible),
                  eligible_molecule_count=len(eligible), recommendations=recommendations, summary="Example.")
    if change:
        change(review)
    original = deepcopy((rows, review))
    dest = tmp_path / "artifacts/candidates"
    dest.mkdir(parents=True)
    outputs = write_assessment_artifacts(rows, chosen, {}, dest, review=review)
    assert (rows, review) == original
    saved = json.loads(Path(outputs["recommended_shortlist_json"]).read_bytes())
    assert saved["review"] == review
    assert [r["recommendation_review"]["candidate_id"] for r in saved["records"]] == ids
    assert len(verified_sources(Path(outputs["candidate_assessments_json"]), saved)) == len(chosen)
    doc = Path(outputs["recommended_shortlist_md"]).read_text()
    html = recommendations_html(project_run(tmp_path))
    return saved, doc, html


def test_context_compares_to_all_unselected_eligible_members_and_keeps_their_order(tmp_path):
    rows = panel(scores=(.1, .03, .08, .12, .01), counts=(13, 9, 2, 4, 8))
    rows[-1]["candidate_assessment"]["selection_eligible"] = False
    result, doc, page = export(tmp_path, rows)
    for view in (doc, page):
        assert "2 of 2 unselected eligible ASOs" in view
        assert "1 scored above the highest" in view
        assert "0.0300" in view and "0.1000" in view
        assert "activity in cells" in view
    assert result["pool_comparison"]["unselected"] == 2
    assert result["pool_comparison"]["above_low"] == 2
    assert result["pool_comparison"]["above_high"] == 1


@pytest.mark.parametrize("changes, higher", [
    ((0, .1, .05), 1), ((.03, .1, .030001), 0), ((.1, .1, .1), 0),
    ((-.1, -.2, -.15), 1),
])
def test_comparison_respects_zero_direction_and_display_precision(tmp_path, changes, higher):
    result, doc, page = export(tmp_path, panel(scores=changes))
    for view in (doc, page):
        assert f"{higher} of 1 unselected eligible ASO " in view
    assert result["pool_comparison"]["above_low"] == higher


@pytest.mark.parametrize("invalid", [
    "window", "different_job", "reference", "changed_score", "unknown", "duplicated_placement", "no_unselected",
    "unaccounted", "duplicate_id", "panel_mismatch", "method", "no_prediction", "provisional", "no_count", "ambiguous"
])
def test_incomplete_or_incomparable_groups_have_no_pool_claim(tmp_path, invalid):
    rows = panel()
    peer = rows[-1]
    change = None
    if invalid == "window":
        peer["exon_objective_evidence"][0]["measurements"][0]["window_bp"] = 27
    elif invalid == "different_job":
        peer["job_id"] = "other"
    elif invalid == "reference":
        peer["exon_objective_evidence"][0]["reference_transcript_id"] = "Other"
    elif invalid == "changed_score":
        peer["exon_objective_evidence"][0]["measurements"][0]["prediction"]["directional_mean"] = .731
    elif invalid == "no_prediction":
        peer.pop("exon_objective_evidence")
    elif invalid == "unknown":
        peer["candidate_assessment"].pop("selection_eligible")
    elif invalid == "duplicated_placement":
        rows.append(deepcopy(rows[2]))
    elif invalid == "ambiguous":
        rows.append(deepcopy(rows[0]))
    elif invalid == "method":
        peer["source_annotations"]["perturbation_model"]["first"] = "other"
    elif invalid == "no_unselected":
        rows.pop()
    elif invalid == "unaccounted":
        change = lambda r: r["ranked_ids"].pop()
    elif invalid == "duplicate_id":
        change = lambda r: r["ranked_ids"].__setitem__(2, r["ranked_ids"][0])
    elif invalid == "panel_mismatch":
        change = lambda r: r["selected_ids"].reverse()
    elif invalid == "provisional":
        change = lambda r: r.update(status="pending")
    elif invalid == "no_count":
        change = lambda r: r.pop("eligible_molecule_count")
    result, doc, page = export(tmp_path, rows, change=change)
    assert "pool_comparison" not in result
    assert all("unselected eligible ASO" not in view for view in (doc, page))


def test_edited_pool_or_panel_cannot_acquire_an_old_comparison(tmp_path):
    from aso_agents.shortlist_report_sources import pool_comparison_text

    saved, doc, page = export(tmp_path, panel())
    assert "unselected eligible ASO" in doc and "unselected eligible ASO" in page
    for field, value in [("effect", "unknown"), ("low", True), ("low", float("nan")), ("high", -1.0),
                         ("unselected", 2), ("above_low", -1), ("above_high", True), ("above_high", 17)]:
        altered = deepcopy(saved)
        altered["pool_comparison"][field] = value
        assert not pool_comparison_text(altered)
    changed = deepcopy(saved)
    changed["records"].reverse()
    assert not pool_comparison_text(changed)
    path = tmp_path / "artifacts/candidates/candidate_assessments.json"
    path.write_bytes(path.read_bytes() + b"\n")
    assert "unselected eligible ASO" not in recommendations_html(project_run(tmp_path))


def test_malformed_optional_measurement_does_not_block_delivery(tmp_path):
    rows = panel()
    rows[2]["exon_objective_evidence"][0]["measurements"] = [None]
    result, doc, page = export(tmp_path, rows)
    assert "pool_comparison" not in result
    assert "panel range" in doc and "panel range" in page
