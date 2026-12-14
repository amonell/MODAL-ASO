"""Review every distinct member of an exhausted final slice before expanding the search."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_exploration as search, shortlist_review as review
from test_shortlist_distinct_correction import scenario


def full_tail():
    index, ids, request, proposed = scenario()
    index.ordered_sets["tail"] = ids[28:46]
    index.sets["tail"] = set(ids[28:46])
    proposed["additional_query_slices"][-1]["fill_to_distinct"] = 40
    # Twenty-five already chosen. Of 18 results, six already appeared.
    return index, ids, request, proposed


def first_error(proposal, ids):
    first = deepcopy(proposal)
    first["additional_candidate_ids"] = [ids[69]]
    first["additional_query_slices"] = [{"set_id": "kept", "offset": 0, "take": 32}]
    return first


@pytest.mark.parametrize("action", ["approve", "decline", "withdraw"])
def test_exact_members_require_explicit_count_and_approval(monkeypatch, tmp_path, action):
    index, ids, request, proposal = full_tail()
    original = deepcopy(proposal)
    alternative = deepcopy(proposal)
    alternative["additional_query_slices"][-1]["fill_to_distinct"] = 37
    chosen = search._response_ids(alternative, index)
    assert len(chosen) == 37
    attempts, confirmations = [], []

    def session_step(phase, body, *args):
        attempts.append(deepcopy(body))
        if len(attempts) == 1:
            return first_error(proposal, ids), []
        if len(attempts) == 2:
            return proposal, []
        assert len(attempts) == 3 and action != "approve"
        assert body["previous_decision"] == original
        assert "Insufficient coverage" in str(body["corrections"])
        assert not body["needs_more_queries"]
        if action == "decline":
            return proposal, []
        return dict(proposal, strategy_supported=False, blocking_issues=["Wider review needed."],
                    additional_query_slices=[], additional_candidate_ids=[]), []

    def decide(kind, body, schema):
        assert kind == "membership_confirmation"
        assert body["ordered_members"] == chosen
        assert body["decision"] == alternative
        assert body["distinct_count"] == 37
        assert [r["candidate_id"] for r in body["member_origins"]] == chosen
        assert body["count_revision"]["requested"] == 40
        assert body["count_revision"]["repeats"] == 6
        assert body["count_revision"]["previous"] == 25
        assert body["count_revision"]["available"] == 18
        assert body["count_revision"]["reached"] == 37
        assert body["introduced_by_overlap_repair"] == []
        assert "approved_total" in review._request_instructions(kind, body)
        confirmations.append(body)
        return dict(approve=action == "approve", approved_total=37 if action == "approve" else 0,
                    reason="All sources verified." if action == "approve" else "Insufficient coverage.",
                    summary="Keep all 37 distinct members." if action == "approve" else ""), []

    def no_override(*args):
        pytest.fail("A declined count must never go to a review of member origins.")

    monkeypatch.setattr(search, "_run_model", session_step)
    monkeypatch.setattr(review, "_model_call", decide)
    monkeypatch.setattr(search, "_review_disputed_origins", no_override)

    def run():
        return search._session("challenge", request, index, tmp_path, {"screening_reasoning_effort": "high"})

    if action == "approve":
        expected = dict(alternative, summary="Keep all 37 distinct members.")
        assert run() == expected
        assert run() == expected
        assert len(attempts) == 2
    elif action == "withdraw":
        assert not run()["strategy_supported"]
    else:
        with pytest.raises(search.ExplorationExhausted):
            run()
    assert proposal == original
    assert len(confirmations) == 1
    path, = (tmp_path / "recommendation_review/exploration").glob("*.json")
    state = json.loads(path.read_text())
    step = state["attempts"][1]
    assert step["response"] == original and step["validation_errors"]
    assert step["count_review"]["requested"] == 40 and step["count_review"]["reached"] == 37
    assert step["count_review"]["decision"]["approve"] is (action == "approve")
    assert (state["status"] == "accepted") == (action != "decline")
    if action == "approve":
        assert state["approved_membership_sha256"] == search.digest(chosen)
        assert state["overlap_correction"] is True
        assert search.shortlist_count_review.approval_matches(state)
        changed = deepcopy(state)
        changed["attempts"][-1]["count_review"]["decision"]["approve"] = False
        assert not search.shortlist_count_review.approval_matches(changed)
        changed = deepcopy(state)
        changed["response"]["summary"] = "Different summary."
        assert not search.shortlist_count_review.approval_matches(changed)
        changed = deepcopy(state)
        changed["attempts"].pop()
        assert not search.shortlist_count_review.approval_matches(changed)


@pytest.mark.parametrize("fault", ["too_few", "withdrawn", "unseen", "wrong_decisions", "over_limit",
                                   "not_final", "no_new_members", "too_early"])
def test_never_offer_an_invalid_count_change(tmp_path, monkeypatch, fault):
    index, ids, request, proposal = full_tail()
    if fault == "too_few":
        index, ids, request, proposal = scenario()
    if fault == "withdrawn":
        proposal["filter_decisions"][-1]["keep"] = False
    if fault == "unseen":
        proposal["additional_candidate_ids"] = [ids[63], *proposal["additional_candidate_ids"][1:]]
        assert ids[63] not in request["outsider_evidence"]["ids"]
    if fault == "wrong_decisions":
        proposal["filter_decisions"].pop()
    if fault == "over_limit":
        request["replacement_candidate_limit"] = 36
    if fault == "not_final":
        proposal["additional_query_slices"].append({"set_id": "kept", "offset": 0, "fill_to_distinct": 43})
    if fault == "no_new_members":
        index.ordered_sets["tail"] = ids[:14]
        index.sets["tail"] = set(ids[:14])
    supplied = iter([proposal if fault == "too_early" else first_error(proposal, ids), proposal, proposal])
    monkeypatch.setattr(search, "_run_model", lambda *args: (next(supplied), []))
    monkeypatch.setattr(review, "_call", lambda *args: pytest.fail("Unexpected count review"))
    with pytest.raises(search.ExplorationExhausted):
        search._session("challenge", request, index, tmp_path, {"screening_reasoning_effort": "high"})


@pytest.mark.parametrize("issue", ["no_reason", "old_total", "blank_summary", "denial_with_total",
                                    "transport", "token_allowance"])
def test_invalid_approval_cannot_shorten_the_list(monkeypatch, tmp_path, issue):
    index, ids, request, original = full_tail()
    supplied = iter([first_error(original, ids), original, original])
    monkeypatch.setattr(search, "_run_model", lambda *args: (next(supplied), []))
    examined = []

    def mock_review(kind, body, schema, check, directory, config):
        examined.append(kind)
        assert kind == "membership_confirmation"
        if issue == "transport":
            raise review.ReviewUnavailable("connection")
        if issue == "token_allowance":
            raise review.ReviewTokenLimit("incomplete")
        answer = dict(approve=issue != "denial_with_total", approved_total=40 if issue == "old_total" else 37,
                      summary=" " if issue == "blank_summary" else "Revised comparison.",
                      reason=" " if issue == "no_reason" else "Verified.")
        assert review._validate(answer, schema, check)
        raise review.InvalidReviewResponse("invalid")

    monkeypatch.setattr(review, "_call", mock_review)
    expected = {"transport": review.ReviewUnavailable,
                "token_allowance": review.ReviewTokenLimit}.get(issue, search.ExplorationExhausted)
    with pytest.raises(expected):
        search._session("challenge", request, index, tmp_path, {"screening_reasoning_effort": "high"})
    assert examined == ["membership_confirmation"]
    path, = (tmp_path / "recommendation_review/exploration").glob("*.json")
    state = json.loads(path.read_text())
    assert state["status"] == "incomplete"
    assert state["attempts"][1]["response"] == original
    assert "approved_count_sha256" not in state
    if expected is search.ExplorationExhausted:
        assert len(state["attempts"]) == 3
        assert state["attempts"][1]["count_review"]["decision"] is None
    else:
        assert len(state["attempts"]) == 2


def test_review_cache_tracks_edit_and_membership_rules():
    from pathlib import Path
    for name in ["shortlist_citation_repair.py", "shortlist_prose.py",
                 "shortlist_count_review.py", "shortlist_endings.py"]:
        actual = (Path(review.__file__).parent / name).read_text()
        assert review._IMPLEMENTATION_FINGERPRINT[name] == search.digest(actual)
