"""Final empty recommendations must never report the reserve allocation."""
from copy import deepcopy

import pytest
from aso_agents import shortlist_reference_review as reference
from aso_agents import shortlist_review as review


def proposed():
    return {
        "status": "complete", "method": "old_ranking", "selection_scope": "per_site",
        "eligible_count": 15, "selected_count": 4, "unselected_count": 11,
        "candidate_limit": 3, "candidate_minimum": 2, "global_candidate_limit": 4,
        "count_unit": "distinct_antisense_sequence_plus_chemistry",
        "selected_binding_records": 7, "solver_status": "optimal",
        "groups": [
            {"group_label": "first", "candidate_limit": 3, "minimum": 1,
             "eligible_count": 10, "selected_count": 3, "shortfall_count": 0},
            {"group_label": "second", "candidate_limit": 3, "minimum": 0,
             "eligible_count": 10, "selected_count": 1, "shortfall_count": 0},
            {"group_label": "third", "candidate_limit": 3, "eligible_count": 0,
             "selected_count": 0, "shortfall_count": 3}],
        "global_selection": {"status": "complete", "selected_count": 4},
        "program_limit_selection": {"status": "complete", "selected_count": 4},
        "export_selection": {"selected_count": 4},
        "requested_panel_ranking": {"status": "complete", "selected_count": 4},
        "eligible_pool_path": "inputs/table.json"}


@pytest.mark.parametrize("conflict", [True, False])
def test_zero_decision_replaces_all_provisional_counts_in_each_scope(conflict):
    selection = proposed()
    initial = deepcopy(selection)
    if conflict:
        why = reference.ReferenceConflict({"error": "ambiguous", "message": "Ambiguous."}, ["x"])
        result = reference.unresolved_review(why, 15, selection, {}, "hash")["selection_constraints"]
    else:
        result = reference.empty_selection(selection)
    assert selection == initial
    assert result["status"] == "unfulfilled" and result["selected_count"] == 0
    assert result["reason"] == ("ambiguous" if conflict else "review_found_no_supported_research_panel")
    assert result["eligible_count"] == result["unselected_count"] == 15
    assert result["count_unit"] == selection["count_unit"] and result["selected_binding_records"] == 0
    assert result["shortfall_count"] == 2 and result["global_candidate_limit"] == 4
    assert result["eligible_pool_path"] == selection["eligible_pool_path"]
    assert result["group_count"] == 3
    assert all(q["selected_count"] == 0 and q["eligible_count"] == q["unselected_count"]
               for q in result["groups"])
    assert [g.get("shortfall_count") for g in result["groups"]] == [1, 0, None]
    assert all(key not in result for key in ("method", "program_limit_selection", "global_selection",
               "export_selection", "requested_panel_ranking", "solver_status"))


def test_no_coverage_claims_and_no_invention_of_eligible_count():
    selection = {"requested_physical_classes": ["first", "second"],
                 "covered_physical_classes": ["first"], "uncovered_physical_classes": ["second"],
                 "candidate_limit": 5, "selected_count": 2, "status": "complete"}
    result = reference.empty_selection(selection)
    assert result["selected_count"] == 0 and result["candidate_limit"] == 5
    assert "unselected_count" not in result and "shortfall_count" not in result
    assert result["covered_physical_classes"] == []
    assert result["uncovered_physical_classes"] == selection["requested_physical_classes"]


def test_reviewers_read_the_recorded_unit_before_interpreting_group_totals():
    rule = review._request_instructions("evidence_audit", {"selection_contract_result": proposed()})
    assert "count_unit" in rule
    assert "the outer eligible_count is the number of input rows" not in rule
