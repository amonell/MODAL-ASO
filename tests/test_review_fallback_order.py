"""The provisional list must be independent of the unapproved ranking."""

from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review
from aso_agents.candidate_assessment import write_assessment_artifacts
from aso_agents.recommendation_status import completion_review
from aso_agents.report_explorer_data import project_records
from aso_agents.report_recommendations import recommendations_html
from test_shortlist_review import model, pool, run, selector


def pending(rows, directory, goal):
    return review.recommend_panel(
        rows, goal, directory, review_strategy="exhaustive", select_panel=selector(directory)
    )


def fail_after_selection(*args, **kwargs):
    raise review.InvalidReviewResponse(
        "repair_review_incomplete",
        details={
            "stage": "repair",
            "validation_errors": ["private rejected text"],
        },
    )


def check_both_orders(directory, old, new, *, same_lead, shared, same_order=False):
    assert new[0:2] == old[0:2]
    chosen, _, result = new
    assert all(
        "_recommendation_order" not in row and "recommendation_review" not in row for row in chosen
    )
    assert result["status"] == "unavailable"
    assert result["draft_comparison"] == {
        "first_choice_matches": same_lead,
        "shared_count": shared,
        "same_order": same_order,
    }
    assert result["draft_molecule_count"] == result["provisional_molecule_count"] == len(chosen)
    assert "selected_ids" not in result and "recommendations" not in result
    assert (
        json.loads((directory / "recommendation_review.json").read_text())["draft_comparison"]
        == result["draft_comparison"]
    )


@pytest.mark.parametrize("size,shared", [(3, 0), (5, 3)])
def test_failed_explanation_cannot_change_the_provisional_selection_or_its_metadata(
    tmp_path, monkeypatch, size, shared
):
    rows = pool(7)
    original = deepcopy(rows)
    goal = {"candidate_limit": size}
    first = pending(rows, tmp_path, goal)
    monkeypatch.setattr(review, "_model_call", model)
    with monkeypatch.context() as scoped:
        scoped.setattr(review, "_explain", fail_after_selection)
        result = run(rows, tmp_path, goal)
    check_both_orders(tmp_path, first, result, same_lead=False, shared=shared)
    assert rows == original
    assert pending(rows, tmp_path, goal) == result
    selected, _, failed = result
    files = write_assessment_artifacts(rows, selected, goal, tmp_path, review=failed)
    status = completion_review(tmp_path, files)
    assert status["status"] == "unavailable"
    assert status["draft_comparison"] == failed["draft_comparison"]
    assert "different ASO first" in status["completion_notice"]
    data = project_records(selected)
    data["recommendation_review"] = failed
    for number, row in enumerate(data["records"], 1):
        row["panel_rank"] = number
    for text in (recommendations_html(data), (tmp_path / "recommended_shortlist.md").read_text()):
        assert "different ASO first" in text and "private rejected text" not in text
        assert "provisional" in text.lower()
    finished = run(rows, tmp_path, goal, retry_failed=True)
    assert finished[2]["status"] == "completed" and "draft_comparison" not in finished[2]
    assert [r["selection_rank"] for r in finished[0]] == list(range(7, 7 - size, -1))
    assert pending(rows, tmp_path, goal) == finished


def test_discarded_cached_selection_leaves_no_sort_keys(tmp_path, monkeypatch):
    rows = pool(7)
    goal = {"candidate_limit": 3}
    clean = pending(rows, tmp_path, goal)
    monkeypatch.setattr(review, "_model_call", model)
    successful = run(rows, tmp_path, goal)
    assert successful[0] != clean[0]
    # Reproduce a saved ranking that can no longer be selected under the typed panel contract.
    receipt = tmp_path / "recommendation_review.json"
    stored = json.loads(receipt.read_text())
    stored["result"]["selected_ids"].reverse()
    stored["result_sha256"] = review.digest(stored["result"])
    receipt.write_text(json.dumps(stored))
    assert pending(rows, tmp_path, goal) == clean
    monkeypatch.setattr(review, "_explain", fail_after_selection)
    for path in (tmp_path, tmp_path / "new"):
        failed = run(rows, path, goal)
        check_both_orders(path, clean, failed, same_lead=False, shared=0)


def test_incoming_draft_cannot_supply_provisional_order_or_reasons(tmp_path):
    goal = {"candidate_limit": 3}
    rows = pool()
    expected = pending(rows, tmp_path, goal)
    for r in rows:
        r["_recommendation_order"] = 7 - r["selection_rank"]
        r["recommendation_review"] = {"why_chosen": "Unapproved draft"}
    original = deepcopy(rows)
    observed = pending(rows, tmp_path, goal)
    assert observed == expected and rows == original


@pytest.mark.parametrize("unchanged", [True, False])
def test_same_first_choice_does_not_imply_same_order_or_approval(tmp_path, monkeypatch, unchanged):
    rows = pool(3)
    goal = {"candidate_limit": 3}
    clean = pending(rows, tmp_path, goal)

    def reorder(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == "rank":
            order = list(payload["evidence"]["ids"])
            if not unchanged:
                order[1:] = reversed(order[1:])
            result["ordered_ids"] = order
            result["preferred_ids"] = order[: payload["promotion_limit"]]
        return result, metadata

    monkeypatch.setattr(review, "_model_call", reorder)
    monkeypatch.setattr(review, "_explain", fail_after_selection)
    failed = run(rows, tmp_path, goal)
    check_both_orders(tmp_path, clean, failed, same_lead=True, shared=3, same_order=unchanged)
    assert "different ASO first" not in failed[2]["summary"]


def test_no_comparison_when_no_draft_exists(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise review.ReviewUnavailable("No ranking was returned.")

    monkeypatch.setattr(review, "_rank", unavailable)
    _, _, failed = run(pool(), tmp_path)
    assert failed["status"] == "unavailable" and "draft_comparison" not in failed
    assert failed["draft_molecule_count"] is None


@pytest.mark.parametrize("fails_before_second_draft", [True, False])
def test_reconsideration_drops_the_rejected_first_ranking(
    tmp_path, monkeypatch, fails_before_second_draft
):
    rows = pool()
    goal = {"candidate_limit": 3}
    provisional = pending(rows, tmp_path, goal)
    drafted = []
    rank = review._rank

    def rerank(*args, **kwargs):
        if drafted and fails_before_second_draft:
            raise review.ReviewUnavailable("No second ranking")
        order, size, levels = rank(*args, **kwargs)
        return (order[::-1] if drafted else order), size, levels

    def explain(catalog, ids, *args, **kwargs):
        drafted.append(tuple(ids))
        if len(drafted) == 1:
            raise review.PanelReconsideration("Reconsider this selection", details={"issues": []})
        fail_after_selection()

    monkeypatch.setattr(review, "_model_call", model)
    monkeypatch.setattr(review, "_rank", rerank)
    monkeypatch.setattr(review, "_explain", explain)
    result = run(rows, tmp_path, goal)
    assert result[:2] == provisional[:2]
    if fails_before_second_draft:
        assert len(drafted) == 1 and "draft_comparison" not in result[2]
    else:
        assert len(drafted) == 2 and drafted[0] != drafted[1]
        check_both_orders(tmp_path, provisional, result, same_lead=True, shared=3, same_order=True)


def test_overlap_is_counted_once_per_physical_molecule(tmp_path, monkeypatch):
    rows = pool(4)
    extra = deepcopy(rows[2])
    extra["binding_intervals_bed0_half_open"] = [["chr1", 810, 826]]
    rows.append(extra)
    goal = {"candidate_limit": 3}
    provisional = pending(rows, tmp_path, goal)
    monkeypatch.setattr(review, "_model_call", model)
    monkeypatch.setattr(review, "_explain", fail_after_selection)
    failed = run(rows, tmp_path, goal)
    check_both_orders(tmp_path, provisional, failed, same_lead=False, shared=2)
