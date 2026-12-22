"""Check the installed guide against the exported mismatch fields."""
import pytest

from aso_agents.mismatch_screening import annotate_mismatch_bins
from aso_agents.reporting_contracts import report_field_definitions
from aso_agents.workbench_response_agent import workbench_response_agent


def screen(maximum, exact, incomplete=False):
    # Repeated labels in two bins count once in the distinct-gene total.
    bins = {"0mm": exact, "1mm": ["one", "shared"], "2mm": ["shared"], "3mm": ["last"]}
    row = {
        "off_target_observed_gene_ids_by_mismatch": bins,
        "off_target_observed_genes_by_mismatch": bins,
    }
    annotate_mismatch_bins(row, maximum, incomplete=incomplete)
    return row


@pytest.mark.parametrize("exact", [[], ["one"], ["other", "extra"]])
def test_higher_maximum_keeps_exact_matches_and_only_expands_the_eligible_set(exact):
    previous = set()
    for maximum in range(4):
        row = screen(maximum, exact)
        assert row["Off_target_mismatch_budget"] == maximum
        assert row["Off_target_exact_count"] == len(exact)
        current = set().union(*(row[f"Off_target_{i}mm_gene_ids"] for i in range(maximum + 1)))
        assert previous <= current
        assert row["Off_target_total_upto_mismatch_count"] == len(current)
        previous = current
        assert row["Off_target_1mm_count"] == (2 if maximum >= 1 else None)
    assert (
        screen(2, exact)["Off_target_total_upto_mismatch_count"]
        == screen(1, exact)["Off_target_total_upto_mismatch_count"]
    )


def test_guide_states_what_is_held_fixed_and_how_to_read_one_bin():
    scope = report_field_definitions()["Search scope"]
    assert "less exact matches" not in scope
    assert "maximum" in scope and "exact matches still qualify" in scope
    assert "same reference" in scope and "complete" in scope
    assert "same counting unit" in scope and "all other settings fixed" in scope
    assert "reporting cap may leave out qualifying hits" in scope
    assert "one mismatch" in scope and "exactly one" in scope
    assert "near matches" in scope
    assert "what stays the same" in workbench_response_agent.instructions


def test_incomplete_screen_does_not_turn_an_observed_label_into_a_final_count():
    partial = screen(2, ["seen"], incomplete=True)
    assert partial["off_target_search_status"] == "incomplete"
    assert partial["Off_target_exact_count"] is None
    assert partial["Off_target_total_upto_mismatch_count"] is None
    assert "partial or capped" in report_field_definitions()["Off-target counts"]
