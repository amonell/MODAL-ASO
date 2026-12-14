"""The owner of a sentence can differ from the subject of its comparison."""
from copy import deepcopy

import pytest

from aso_agents.shortlist_comparisons import check_numeric_claim

MEASURE = "/contexts/0/measure"


def check(values, *, metric=MEASURE, comparable=True, cited=MEASURE, **extra):
    claim = dict(
        candidate_id="owner",
        source_candidate_id="subject",
        field="tradeoff",
        scope_ids=list(values),
        order="descending",
        claimed_rank=1,
        path=metric,
    )
    claim.update(extra)
    outline = [{"id": key} for key in ("owner", "subject")]
    notes = [{"candidate_id": key} for key in ("subject", "owner")]
    citations = [{"candidate_id": "subject", "path": cited}] if cited is not None else []
    old = deepcopy(values)
    issue = check_numeric_claim(
        claim,
        recommendations={"owner": {"comparison_evidence": citations}},
        outline=outline,
        observations=notes,
        panel_orders={"owner": 1, "subject": 2},
        binding_geometry={"owner": {}, "subject": {}},
        allowed=values,
        expand_reference=lambda x: MEASURE if x == "short" else x,
        number_at=lambda key, pointer: values[key],
        comparable_coordinates=lambda ids, p: comparable,
    )
    assert values == old
    return issue, claim["path"]


@pytest.mark.parametrize(
    "order,rank",
    [("ascending", 1), ("descending", 3), ("absolute_descending", 1), ("absolute_ascending", 2)],
)
def test_order_and_ties_apply_to_the_subject(order, rank):
    values = {"owner": 3, "subject": -6, "third": 6}
    assert check(values, order=order, claimed_rank=rank, metric="short") == (None, MEASURE)
    problem, _ = check(values, order=order, claimed_rank=rank + 1)
    assert "tradeoff" in problem and f"give rank {rank}" in problem and "subject" in problem


@pytest.mark.parametrize(
    "metric, normalized",
    [
        ("/complete_panel/1/panel_order", "/panel_order"),
        ("panel_order", "/panel_order"),
        ("/binding_geometry/subject/change", "/binding_geometry/change"),
        ("/coordinate_observations/0/observations/1/end", "/coordinate_observations/1/end"),
    ],
)
def test_indexed_geometry_points_to_subject_not_owner(metric, normalized):
    assert check({"owner": 1, "subject": 2}, metric=metric, cited=None) == (None, normalized)


@pytest.mark.parametrize(
    "metric",
    [
        "/complete_panel/-1/panel_order",
        "/complete_panel/0/panel_order",
        "/complete_panel/01/panel_order",
        "/binding_geometry/owner/change",
        "/coordinate_observations/1/observations/0/start",
        "/coordinate_observations/word/observations/0/start",
    ],
)
def test_misdirected_pointers_do_not_validate(metric):
    with pytest.raises(ValueError):
        check({"owner": 1, "subject": 2}, metric=metric, cited=None)


@pytest.mark.parametrize(
    "changes",
    [
        {"source_candidate_id": "missing"},
        {"scope_ids": ["owner"]},
        {"scope_ids": ["owner", "subject", "extra"]},
        {"candidate_id": "subject"},
        {"cited": None},
        {"cited": "/different"},
        {"metric": MEASURE + "/bad"},
    ],
)
def test_invalid_record_requires_correction(changes):
    with pytest.raises(ValueError):
        check({"owner": 1, "subject": 2}, **changes)


def test_count_array_supports_a_bin_and_missing_measurements_remain_missing():
    assert check({"owner": 0, "subject": 1}, metric=MEASURE + "/2")[0] is None
    problem, _ = check({"owner": None, "subject": 1}, metric=MEASURE + "/2")
    assert "unavailable" in problem
    problem, _ = check({"owner": 1, "subject": 2}, comparable=False)
    assert "unavailable" in problem


def test_narrower_group_and_self_rank():
    assert check({"owner": 1, "subject": 2, "third": 3}, scope_ids=["owner", "subject"])[0] is None
    problem, _ = check({"owner": 1, "subject": 2}, source_candidate_id="owner")
    assert "give rank 2" in problem
