"""Count overlapping saved results exactly, then require an explicit replacement decision."""
from copy import deepcopy
import json

import pytest
from agents import Runner
from aso_agents import shortlist_exploration as search, shortlist_review as review
from aso_agents.shortlist_evidence import evidence_catalog
from aso_agents.shortlist_query import CandidateIndex
from test_shortlist_scaling import large_pool


def scenario():
    index = CandidateIndex(evidence_catalog(large_pool(72)))
    ids = list(index.ordered_sets["all"])
    for name, members in (("kept", ids[:40]), ("removed", ids[24:]), ("tail", ids[28:40])):
        index.ordered_sets[name] = members
        index.sets[name] = set(members)
    # The final twelve results contain six IDs that have already been selected.
    inspected = ids[:17] + ids[28:34]
    payload = {
        "goal": {},
        "outsider_ids": inspected,
        "outsider_evidence": {"ids": inspected},
        "proposed_filter_ids": ["removed", "kept", "tail"],
        "proposed_ids": [],
        "additional_candidate_limit": 32,
        "replacement_candidate_limit": 48,
    }
    proposal = {
        "additional_candidate_ids": inspected,
        "additional_query_slices": [
            {"set_id": "kept", "offset": 9, "fill_to_distinct": 25},
            {"set_id": "tail", "offset": 0, "fill_to_distinct": 34},
        ],
        "attribute_ids": [],
        "summary": "Independent replacement for the withdrawn selection.",
        "strategy_supported": True,
        "blocking_issues": [],
        "caveats": [],
        "filter_decisions": [
            {"set_id": q, "keep": q != "removed"} for q in payload["proposed_filter_ids"]
        ],
        "reviewed_outsider_ids": inspected,
    }
    return index, ids, payload, proposal


def test_exhausted_slice_counts_include_earlier_individuals_and_multiple_fills():
    index, _, _, bad = scenario()
    original = deepcopy(bad)
    with pytest.raises(ValueError, match="reached 31 distinct") as caught:
        search._response_ids(bad, index)
    message = str(caught.value)
    for expected in ("25 earlier", "12 available", "6 repeats", "6 new", "34 requested", "tail"):
        assert expected in message
    assert bad == original


@pytest.mark.parametrize("kind", ["no_overlap", "no_withdrawal", "unknown_result", "bad_offset"])
def test_no_third_turn_for_other_invalid_decisions(tmp_path, monkeypatch, kind):
    index, ids, payload, bad = scenario()
    if kind == "no_overlap":
        index.ordered_sets["tail"] = ids[40:48]
        index.sets["tail"] = set(ids[40:48])
    elif kind == "no_withdrawal":
        bad["filter_decisions"][0]["keep"] = True
    elif kind == "unknown_result":
        bad["additional_query_slices"][-1]["set_id"] = "does-not-exist"
    else:
        bad["additional_query_slices"][-1]["offset"] = 20
    attempts = []

    def run(phase, request, *args):
        attempts.append(request)
        return ({**bad, "summary": ""} if len(attempts) == 1 else bad), []

    monkeypatch.setattr(search, "_run_model", run)
    monkeypatch.setattr(
        review, "_model_call", lambda *a: pytest.fail("Invalid replacement must not reach approval")
    )
    with pytest.raises(search.ExplorationExhausted):
        search._session("challenge", payload, index, tmp_path, {})
    assert len(attempts) == 2


@pytest.mark.parametrize(
    "mode", ["approve", "manual", "reject", "repeat", "withdraw", "invalid", "no_new_error"]
)
def test_last_decision_is_tool_free_bounded_and_requires_exact_confirmation(tmp_path, monkeypatch, mode):
    index, ids, payload, proposal = scenario()
    first = deepcopy(proposal)
    first["additional_candidate_ids"] = [ids[69]]
    first["additional_query_slices"] = [{"set_id": "kept", "offset": 0, "take": 32}]
    attempts = []
    approvals = []
    original_runner = search._run_model

    def run(phase, request, index, records, save, configuration):
        attempts.append(deepcopy(request))
        if len(attempts) == 1:
            return (proposal if mode == "no_new_error" else first), []
        if len(attempts) == 2:
            return proposal, []
        assert len(attempts) == 3
        assert "6 repeats" in request["corrections"][0] and not request["needs_more_queries"]
        assert request["previous_decision"] == proposal
        return original_runner(phase, request, index, records, save, configuration)

    monkeypatch.setattr(search, "_run_model", run)
    from types import SimpleNamespace

    revised = deepcopy(proposal)
    revised["additional_query_slices"] = [{"set_id": "kept", "offset": 17, "fill_to_distinct": 34}]
    if mode == "manual":
        revised["additional_query_slices"] = [{"set_id": "kept", "offset": 17, "take": 11}]
    elif mode == "withdraw":
        revised.update(
            strategy_supported=False,
            additional_query_slices=[],
            additional_candidate_ids=[],
            blocking_issues=["No justified subset."],
        )
    elif mode == "repeat":
        revised = deepcopy(proposal)
    elif mode == "invalid":
        revised["additional_query_slices"][0]["set_id"] = "removed"

    def decision(agent, input, max_steps):
        assert not agent.tools and max_steps == 0
        assert "6 repeats" in json.loads(input)["corrections"][0]
        return SimpleNamespace(final_output=json.dumps(revised), responses=[])

    monkeypatch.setattr(Runner, "_run_sync", staticmethod(decision))

    def confirm(kind, request, schema):
        assert kind == "membership_confirmation"
        assert request["ordered_members"] == proposal["additional_candidate_ids"] + ids[17:28]
        assert request["decision"] == revised
        assert [row["candidate_id"] for row in request["member_origins"]] == request["ordered_members"]
        approvals.append(deepcopy(request))
        return {"approve": mode != "reject", "reason": "Check the scope of this comparison."}, []

    monkeypatch.setattr(review, "_model_call", confirm)
    monkeypatch.setattr(search, "_review_disputed_origins", lambda *args: None)
    config = {"screening_reasoning_effort": "high"}

    def invoke():
        return search._session("challenge", payload, index, tmp_path, config)

    if mode in ("approve", "manual", "withdraw"):
        assert invoke() == revised
        assert invoke() == revised
    else:
        with pytest.raises(search.ExplorationExhausted):
            invoke()
    assert len(attempts) == (2 if mode == "no_new_error" else 3)
    assert len(approvals) == int(mode in ("approve", "manual", "reject"))
    (path,) = (tmp_path / "recommendation_review/exploration").glob("*.json")
    state = json.loads(path.read_text())
    assert len(state["attempts"]) == len(attempts)
    assert state["attempts"][1]["response"] == proposal
    assert (state["status"] == "accepted") == (mode in ("approve", "manual", "withdraw"))
