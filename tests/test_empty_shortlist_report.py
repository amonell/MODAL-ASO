"""A zero count is a selection outcome. An absent record cannot establish that count."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from aso_agents.report_assessment import render_shortlist_markdown
from aso_agents.report_recommendations import recommendations_html
from test_report_recommendation_browser import recommendation_data


def test_no_eligible_candidates_report_has_no_panel_or_empty_table():
    saved = {"status": "no_eligible_candidates", "records": [], "minimum_count_shortfall": 3,
             "review": {"status": "no_eligible_candidates", "summary": "No ASOs met the requirements."}}
    before = deepcopy(saved)
    text = render_shortlist_markdown(saved, 0)
    assert text.startswith("# Recommendation outcome\n")
    assert "No ASOs met the requirements." in text
    assert "requested minimum of 3 ASOs" in text
    assert "Provisional panel" not in text and "Recommended shortlist" not in text
    assert "This table" not in text and "| Order |" not in text
    assert saved == before


def test_eligible_pool_and_review_explanation_survive_when_none_selected():
    saved = {"records": [], "status": "no_recommended_candidates",
             "review": {"status": "completed", "summary": "None recommended.",
                        "size_reason": "The comparisons were inconclusive."}}
    text = render_shortlist_markdown(saved, 27)
    assert "None recommended." in text and "The comparisons were inconclusive." in text
    assert "27 eligible ASOs" in text
    checks = render_shortlist_markdown(saved, 27, include_rationale=False)
    assert checks.startswith("## Selection checks\n") and "None recommended." not in checks
    assert "No ASOs were selected." in checks and "provisional" not in checks.lower()


def test_missing_records_do_not_establish_zero_or_no_eligible_candidates():
    text = render_shortlist_markdown({}, 5)
    assert "records are unavailable" in text
    assert "eligible ASOs" not in text and "No ASOs were selected" not in text


def test_saved_artifacts_keep_empty_eligibility_and_shortfall(tmp_path):
    from aso_agents.candidate_assessment import write_assessment_artifacts

    paths = write_assessment_artifacts([], [], {"candidate_minimum": 1, "candidate_limit": 8}, tmp_path)
    saved = json.loads(Path(paths["recommended_shortlist_json"]).read_bytes())
    assert saved["status"] == "no_eligible_candidates" and saved["count"] == 0
    assert saved["minimum_count_shortfall"] == 1 and saved["requested_count"] == 8
    text = Path(paths["recommended_shortlist_md"]).read_text()
    assert "no eligible ASOs" in text and "minimum of 1 ASO was not met" in text
    assert "minimum of 8" not in text and "Provisional panel" not in text


def test_unknown_pool_size_is_not_empty_eligibility():
    text = render_shortlist_markdown({"records": []}, None)
    assert "No ASOs were selected." in text
    assert "eligible ASOs" not in text


def test_empty_shortlist_retains_pending_question():
    saved = {"status": "awaiting_size_preference", "records": []}
    text = render_shortlist_markdown(saved, 42)
    assert "Choose a shortlist size" in text and "table" not in text


@pytest.mark.parametrize("title", ["Recommendation outcome", "Recommended shortlist", "Provisional panel"])
def test_embedded_shortlist_preserves_outcome_and_links(tmp_path, title):
    from aso_agents.report_presentation import read_markdown_fragment

    path = tmp_path / "candidates" / "shortlist.md"
    path.parent.mkdir()
    path.with_name("pool.csv").write_text("rank\n")
    path.write_text(f"# {title}\n\n[Pool](pool.csv)\n\n`# Recommended shortlist`\n")
    standalone = read_markdown_fragment(path, tmp_path)
    assert standalone.startswith(f"# {title}\n") and "candidates/pool.csv" in standalone
    embedded = read_markdown_fragment(path, tmp_path, as_section=True)
    assert embedded == "#" + standalone
    path.write_text(embedded)
    assert read_markdown_fragment(path, tmp_path, as_section=True).startswith(f"## {title}\n")


@pytest.mark.parametrize("status", ["no_eligible_candidates", "completed", "unavailable"])
def test_explorer_without_panel_rows_does_not_advertise_a_panel(status):
    data = recommendation_data(2)
    for row in data["records"]:
        row["panel_rank"] = None
    data["recommendation_review"] = {"status": status, "summary": "Saved review & status."}
    text = recommendations_html(data)
    assert "<h2>Recommendation outcome</h2>" in text and "Saved review &amp; status." in text
    assert "Provisional panel" not in text and "Recommended ASOs" not in text
    assert "0 recommended from" not in text and "add-recommendations" not in text
    assert "The model reviewed the eligible ASOs in groups" not in text


def test_empty_view_preserves_saved_coverage_without_guessing_the_selection_count():
    data = recommendation_data(2)
    data["records"] = []
    data["recommendation_review"] = {
        "status": "completed", "size_reason": "No selections are visible in this view.",
        "review_coverage": {"indexed_molecule_count": 1120}, "reviewed_molecule_count": 37,
    }
    text = recommendations_html(data)
    assert "Eligible ASOs · 1,120" in text and "ASOs reviewed · 37" in text
    assert "No selections are visible" in text and "0 recommended" not in text
    assert "How these ASOs were chosen" not in text
