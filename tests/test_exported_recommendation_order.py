"""The order delivered to the caller must survive export even without a source rank."""
import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from aso_agents.candidate_assessment import write_assessment_artifacts
from aso_agents.design_delivery import write_design_panel
from aso_agents.tabular_reports import render_report_tables


def records(path):
    with Path(path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def row(sequence, **overrides):
    return {"synthesized_antisense_sequence": sequence, "chemistry_label": "one",
            "binding_intervals_bed0_half_open": [], **overrides}


@pytest.mark.parametrize("status", ["completed", "pending", "unavailable", "skipped"])
def test_panel_shares_shortlist_positions_and_review_state_without_inventing_native_rank(tmp_path, status):
    rows = [row("AAAA"), row("CCCC"), row("AAAA", program_id="other"),
            row("AAAA", chemistry_label="two")]
    review = {"status": status}
    original = deepcopy((rows, review))
    panel = write_design_panel({"rows": rows, "recommendation_review": review}, {}, tmp_path)
    assessment = write_assessment_artifacts(rows, rows, {}, tmp_path, review=review)
    full = records(panel["design_panel_csv"])
    shortlist = records(assessment["recommended_shortlist_csv"])
    assert (rows, review) == original
    assert [r["recommendation_order"] for r in full] == ["1", "2", "1", "3"]
    assert [r["recommendation_order"] for r in shortlist] == ["1", "2", "3"]
    assert all(r["native_rank"] == "" for r in full)
    assert all(r["recommendation_review_status"] == status for r in full + shortlist)
    text = Path(panel["design_panel_md"]).read_text()
    assert ("provisional" in text.casefold()) == (status != "completed")
    assert "recommendation_order" in text
    saved = json.loads(Path(assessment["recommended_shortlist_json"]).read_text())
    assert saved["review"] == review
    assert [x["recommendation_order"] for x in saved["records"]] == [1, 2, 3]


def test_panel_row_number_and_source_rank_are_independent_of_shortlist_order(tmp_path):
    source = [row("AAAA", selection_rank=8), row("CCCC", selection_rank=2)]
    panel = write_design_panel({"rows": source, "recommendation_review": {"status": "pending"}}, {}, tmp_path)
    data = records(panel["design_panel_csv"])
    assert [(r["candidate"], r["native_rank"], r["recommendation_order"]) for r in data] == [
        ("1", "2", "2"), ("2", "8", "1")]


def test_panel_does_not_ascribe_recommendations_to_standalone_unreviewed_rows(tmp_path):
    panel = write_design_panel({"rows": [row("AAAA", selection_rank=3), row("CCCC")]}, {}, tmp_path)
    assert all(not r.get("recommendation_order") for r in records(panel["design_panel_csv"]))
    assert "recommendation_order" not in Path(panel["design_panel_md"]).read_text()


def test_no_position_for_a_row_without_molecular_identity(tmp_path):
    panel = write_design_panel({"rows": [row(None)], "recommendation_review": {"status": "pending"}}, {}, tmp_path)
    assert not records(panel["design_panel_csv"])[0].get("recommendation_order")


def test_canonical_report_uses_shortlist_order_even_when_source_ranks_disagree(tmp_path):
    table = tmp_path / "candidates.csv"
    table.write_text("candidate,native_rank,recommendation_order,recommendation_review_status\n"
                     "second,1,2,unavailable\nfirst,7,1,unavailable\n")
    summary = tmp_path / "summary.md"
    summary.write_text("{{table:values}}")
    result = {"report_tables": [{"id": "values", "source_path": str(table), "columns": ["candidate"]}]}
    render_report_tables(result, [], summary, required=True, source_tables=[table])
    text = summary.read_text()
    assert "recommendation_order" in text and "recommendation_review_status" in text
    assert text.index("first") < text.index("second")
