"""A provisional list should explain its order without changing the selected rows."""
import csv
from copy import deepcopy
import json

import pytest

from aso_agents.candidate_assessment import assess_candidates, write_assessment_artifacts
from aso_agents.candidate_export_evidence import candidate_context_key, with_native_ranks
from aso_agents.provisional_order import provisional_order
from aso_agents.report_explorer_data import project_run
from aso_agents.report_recommendations import recommendations_html
from test_candidate_assessment import row
from test_report_explorer import run_fixture


def pool():
    source = [row(count=6), row("AACCTTGG", count=0)]
    for i, item in enumerate(source):
        item.pop("selection_rank")
        item.update(
            job_id="j",
            route_label="donor@120",
            recommendation_rank_key=[4, 0.3 - i * 0.1, 4, 0.3 - i * 0.1],
        )
    return with_native_ranks(assess_candidates(source, {}))


def test_preserves_output_order_and_connects_exact_records(tmp_path):
    rows = pool()
    before = deepcopy(rows)
    paths = write_assessment_artifacts(rows, rows[::-1], {}, tmp_path, review={"status": "unavailable"})
    assert rows == before
    physical = json.loads((tmp_path / "recommended_shortlist.json").read_bytes())
    assert physical["status"] == "provisional"
    first, second = physical["records"]
    assert first["antisense_5to3"] == rows[-1]["synthesized_antisense_sequence"]
    proof = first["provisional_order"]
    assert proof["prediction_position"] == 2 and proof["comparable_count"] == 2
    assert proof["screen_position"] == 1 and proof["source_row"] == 1
    assert proof["comparison"]["source_row"] == 0 and proof["comparison"]["mismatches"] == 0
    assert "genes matching exactly (0 versus 6)" in proof["explanation"]
    assert "comparison" not in second["provisional_order"]
    assert proof["explanation"] in first["reason"]
    assert proof["explanation"] in (tmp_path / "recommended_shortlist.md").read_text()
    with (tmp_path / "recommended_shortlist.csv").open() as f:
        table = list(csv.DictReader(f))
    assert [t["native_rank"] for t in table] == ["2", "1"]
    assert json.loads(table[0]["provisional_order"]) == proof
    assert paths["recommended_shortlist_json"].endswith(".json")


def test_first_unequal_level_and_ties_are_reported_honestly():
    a, b = pool()
    a["candidate_assessment"]["off_target"]["counts_by_mismatch"] = [0.0, 9, 0, None]
    b["candidate_assessment"]["off_target"]["counts_by_mismatch"] = [0, 2, 9, None]
    result = provisional_order([a, b], [b], "skipped")[candidate_context_key(b)]
    assert "genes with one mismatch (2 versus 9)" in result["explanation"]
    a["candidate_assessment"]["off_target"]["counts_by_mismatch"] = [0, 2, 9, None]
    assert "comparison" not in provisional_order([a, b], [b], "pending")[candidate_context_key(b)]
    a["candidate_assessment"]["off_target"]["counts_by_mismatch"] = [1, 2, 9, None]
    a["safeguard_priority"] = {"rank_key": [0, -0.1]}
    assert "comparison" not in provisional_order([a, b], [b], "pending")[candidate_context_key(b)]


@pytest.mark.parametrize(
    "condition",
    [
        "unit",
        "budget",
        "tissue",
        "reference",
        "job",
        "route",
        "excluded",
        "eligibility",
        "unmeasured",
        "missing",
        "fraction",
        "partial",
        "ranking",
        "alternative",
        "identity",
        "rank",
        "finished",
        "mixed",
    ],
)
def test_never_blends_incompatible_routes_or_invents_an_ordering(condition):
    a, b = pool()
    screen = a["candidate_assessment"]["off_target"]
    if condition == "unit":
        screen["unit"] = "loci"
    if condition == "budget":
        screen["mismatch_budget"] = 0
    if condition == "tissue":
        screen["expression_tissue"] = "tissue_2"
    if condition == "reference":
        screen["references_by_species"] = {}
    if condition == "job":
        a["job_id"] = "k"
    if condition == "route":
        a["route_label"] = "acceptor@121"
    if condition == "excluded":
        a["candidate_assessment"]["selection_eligible"] = False
    if condition == "eligibility":
        del a["candidate_assessment"]["selection_eligible"]
    if condition == "unmeasured":
        screen["status"] = "incomplete_or_unavailable"
    if condition == "missing":
        screen["counts_by_mismatch"] = [None, 0, 0, None]
    if condition == "fraction":
        screen["counts_by_mismatch"] = [1.5, 0, 0, None]
    if condition == "partial":
        screen["counts_by_mismatch"] = [1]
    if condition == "ranking":
        a["native_rank_basis"] = "other"
    if condition == "alternative":
        a["oligoai_evaluation"] = {"required_mature_transcripts": ["a"]}
    if condition == "identity":
        a["synthesized_antisense_sequence"] = b["synthesized_antisense_sequence"]
    if condition == "rank":
        a["native_rank"] = b["native_rank"]
    if condition == "mixed":
        screen["counts_by_mismatch"] = [0, 0, 3, 1]
    status = "completed" if condition == "finished" else "unavailable"
    assert provisional_order([a, b], [a, b], status) == {}


def test_example_uses_the_best_prediction_passed_not_the_largest_count_gap():
    a, b = pool()
    intermediate = deepcopy(a)
    intermediate["synthesized_antisense_sequence"] = "GGTTCCAA"
    intermediate["native_rank"] = 2
    b["native_rank"] = 3
    intermediate["candidate_assessment"]["off_target"]["counts_by_mismatch"] = [44, 0, 0, None]
    for expected in (1, 2):
        proof = provisional_order([intermediate, b, a], [b], "unavailable")[candidate_context_key(b)]
        assert proof["comparison"]["prediction_position"] == expected
        a["candidate_assessment"]["off_target"]["counts_by_mismatch"] = [0, 0, 0, None]


@pytest.mark.parametrize("status", ["pending", "skipped", "unavailable", "completed"])
def test_panel_data_and_visible_report_agree_on_review_status(tmp_path, status):
    run_fixture(tmp_path)
    path = tmp_path / "artifacts/candidates/recommended_shortlist.json"
    saved = json.loads(path.read_bytes())
    saved["review"] = {"status": status}
    note = "Explanation for this panel <only>"
    saved["records"][0]["provisional_order"] = {"explanation": note}
    path.write_text(json.dumps(saved))
    data = project_run(tmp_path)
    rendered = recommendations_html(data)
    if status == "completed":
        assert data["panel_label"] == "Recommended panel"
        assert "Explanation for this panel" not in rendered
    else:
        assert data["panel_label"] == "Provisional panel"
        assert "Provisional panel" in rendered
        assert "Explanation for this panel &lt;only&gt;" in rendered
        assert note not in rendered
        assert all(
            ("provisional_order_note" in record) == (record.get("panel_rank") is not None)
            for record in data["records"]
        )
