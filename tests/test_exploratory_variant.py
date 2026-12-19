from copy import deepcopy

import pytest

from aso_agents.exploratory_variant import variant_window_check, variant_window_note


def setup_goal(pos):
    variant = {"chr": "chrZ", "pos": pos, "genome_build": "Example",
               "resolution": {"status": "resolved", "pos": pos, "chrom": "chrZ",
                              "assembly_name": "Example", "gene_symbol": "TEST"}}
    return {"patient_variant": variant, "gene_symbol": "TEST",
            "steric_exploration_plan": {"status": "derived"},
            "design_programs": [{"targeting_policy": "exploratory_derived",
                                 "intent": "splice_modulation",
                                 "region_rows": [["chrZ", 99, 110], ["chrZ", 499, 510]]}]}


@pytest.mark.parametrize("pos,gap", [(99, 1), (100, 0), (110, 0), (111, 1), (499, 1), (450, 50),
                                    (500, 0), (510, 0), (511, 1), (3715, 3205)])
def test_variant_check_preserves_scope_and_reports_actual_distance(pos, gap):
    g = setup_goal(pos)
    before = deepcopy(g)
    check = variant_window_check(g)
    assert check["nearest_bp"] == gap
    assert check["covering_windows"] == int(gap == 0)
    if gap:
        note, = variant_window_note(g)
        assert f"{gap:,} bp" in note and "all 2" in note and "cannot assess direct binding" in note
    else:
        assert not variant_window_note(g)
    assert g == before


@pytest.mark.parametrize("change", [
    lambda g: g.update(gene_symbol="OTHER"),
    lambda g: g.update(genome_assembly="OTHER"),
    lambda g: g["patient_variant"]["resolution"].update(status="unknown"),
    lambda g: g["patient_variant"].update(pos=True),
    lambda g: g["design_programs"][0].update(targeting_policy="explicit_user_region"),
    lambda g: g["design_programs"].append({}),
    lambda g: g["design_programs"][0]["region_rows"].append(["chrY", 9, 20]),
    lambda g: g["design_programs"][0]["region_rows"].append(["chrZ", 10, 9]),
    lambda g: g["design_programs"][0].update(region_rows=None),
])
def test_decline_unsupported_reference_comparison(change):
    g = setup_goal(45)
    change(g)
    assert variant_window_check(g) is None
    assert not variant_window_note(g)
