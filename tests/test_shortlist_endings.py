"""Partial edits must preserve evidence, respect every field limit and pass review."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from aso_agents import shortlist_review as review
from aso_agents import shortlist_facts as facts

REAL_MODEL_CALL = review._model_call


def request():
    tail = "Only the local check passed. The full result is unknown."
    return {
        "repair_mode": "evidence", "repair_candidate_ids": ["A", "B"],
        "repair_fields": {"A": ["tradeoff"], "B": ["tradeoff"]},
        "previous_draft": {"recommendations": [
            {"candidate_id": owner, "tradeoff": "The count is 12. " + tail} for owner in "AB"
        ]},
        "review_corrections": [
            {"candidate_id": owner, "field": "tradeoff", "selection_impact": "text_only",
             "replacement": "Long correction. " * 32 + tail} for owner in "AB"
        ],
    }


def reply():
    return {"summary": None, "size_reason": None, "recommendations": [
        {"candidate_id": owner, "tradeoff": {"opening": "The verified count is 21.",
           "keep_ending": f"E{index}"}, "why_chosen": "Reason.", "panel_role": "Purpose.",
         "evidence_paths": ["/data"], "comparison_evidence": []} for index, owner in enumerate("AB", 1)
    ]}


def test_offer_only_identical_suffixes_and_expose_post_expansion_room():
    from aso_agents.shortlist_endings import ending_options
    payload = request()
    before = deepcopy(payload)
    options = ending_options(payload)
    assert [x["candidate_id"] for x in options] == ["A", "B"]
    assert [x["id"] for x in options] == ["E1", "E2"]
    for option in options:
        assert option["field"] == "tradeoff"
        assert option["ending"] == "Only the local check passed. The full result is unknown."
        assert option["opening_characters"] + len(option["ending"]) + 1 == 450
    assert payload == before


@pytest.mark.parametrize("invalid", ["wrong type", "nonterminal", "uncertain", "not requested",
                                      "not long", "owner missing", "private", "duplicate", "ambiguous"])
def test_no_inherited_claims_from_unrelated_sources(invalid):
    from aso_agents.shortlist_endings import ending_options
    data = request()
    instruction = data["review_corrections"][0]
    prior = data["previous_draft"]["recommendations"][0]
    if invalid == "wrong type":
        data["repair_mode"] = "wording"
    if invalid == "nonterminal":
        instruction["replacement"] += " A new caveat."
    if invalid == "uncertain":
        data["review_corrections"].append({**instruction, "selection_impact": "selection"})
    if invalid == "not requested":
        data["repair_fields"]["A"] = ["why_chosen"]
    if invalid == "not long":
        instruction["replacement"] = prior["tradeoff"]
    if invalid == "owner missing":
        data["repair_candidate_ids"] = ["B"]
    if invalid == "private":
        prior["tradeoff"] += " [[F1]]"
    if invalid == "duplicate":
        data["previous_draft"]["recommendations"].append(deepcopy(prior))
    if invalid == "ambiguous":
        prior["tradeoff"] = "The result is unknown."
    assert all(x["candidate_id"] != "A" for x in ending_options(data))


def test_a_narrowed_retry_cannot_reassign_an_ending():
    from aso_agents.shortlist_endings import ending_options, apply_openings
    data = request()
    options = ending_options(data)
    data.update(previous_response=reply(), corrections_needed=["B/tradeoff is too long"])
    focused = facts.focus_repair(data)
    assert ending_options(focused) == options[1:]
    edited = reply()
    edited["recommendations"].pop(0)
    edited["recommendations"][0]["tradeoff"]["keep_ending"] = "E1"
    assert apply_openings(edited, ending_options(focused)) is edited


def test_preserve_complete_rewrite_and_dont_auto_approve_unchanged_ending():
    from aso_agents.shortlist_endings import ending_options, apply_openings
    data = request()
    answer = reply()
    answer["recommendations"][1]["tradeoff"] = "An unsupported prior claim had to be removed."
    before = deepcopy(answer)
    merged = apply_openings(answer, ending_options(data))
    assert merged["recommendations"][0]["tradeoff"] == (
        "The verified count is 21. Only the local check passed. The full result is unknown.")
    assert merged["recommendations"][1] == answer["recommendations"][1]
    assert answer == before
    assert review._validate(merged, review.PATCH_SCHEMA, lambda _: ["Must revise."]) == ["Must revise."]
    assert apply_openings(merged, ending_options(data)) is merged


@pytest.mark.parametrize("bad", ["unknown", "cross", "wrong field", "blank", "wrong shape",
                                  "wrong type", "list", "repeated", "too long", "missing"])
def test_invalid_openings_cannot_pass_the_normal_patch_schema(bad):
    from aso_agents.shortlist_endings import ending_options, apply_openings
    choices = ending_options(request())
    answer = reply()
    row = answer["recommendations"][0]
    edit = row["tradeoff"]
    if bad == "unknown":
        edit["keep_ending"] = "EX"
    if bad == "cross":
        edit["keep_ending"] = "E2"
    if bad == "wrong field":
        row["why_chosen"], row["tradeoff"] = edit, "OK"
    if bad == "blank":
        edit["opening"] = " "
    if bad == "wrong shape":
        edit["hidden"] = "unknown"
    if bad == "wrong type":
        edit["opening"] = 1
    if bad == "list":
        edit["keep_ending"] = []
    if bad == "repeated":
        edit["opening"] += " " + choices[0]["ending"]
    if bad == "too long":
        edit["opening"] = "x" * choices[0]["opening_characters"] + "."
    if bad == "missing":
        del edit["keep_ending"]
    merged = apply_openings(answer, choices)
    assert review._validate(merged, review.PATCH_SCHEMA, lambda _: [])


def test_counts_expand_and_are_validated_after_composition():
    from aso_agents.shortlist_endings import ending_options, apply_openings
    options = ending_options(request())
    answer = reply()
    answer["recommendations"][0]["tradeoff"]["opening"] = "[[F1]]."
    row = apply_openings(answer, options)["recommendations"][0]
    phrase = {"text": "x" * (options[0]["opening_characters"] - 1),
              "candidate_id": "A", "sources": []}
    over = deepcopy(phrase)
    over["text"] += "z"
    assert "451" in facts.render_phrases(deepcopy(row), {"[[F1]]": over})[0]
    assert not facts.render_phrases(row, {"[[F1]]": phrase})
    assert len(row["tradeoff"]) == 450
    assert row["tradeoff"].endswith(options[0]["ending"])


def test_wire_is_scoped_and_original_component_still_checks_full_text(monkeypatch, tmp_path):
    from agents import Runner
    from aso_agents.response_context import decode_response_context
    monkeypatch.setenv("ASO_LLM_PROVIDER", "openrouter")
    calls = []

    def mock(agent, *, input, max_steps):
        raw = json.loads(input)
        obj = decode_response_context(raw) if "context_encoding" in raw else raw
        calls.append(obj)
        assert "keep_ending" in agent.instructions
        assert len(obj["unchanged_endings"]) == 2
        check = obj["output_schema"]
        assert not review._validate(reply(), check, lambda _: [])
        return SimpleNamespace(final_output=json.dumps(reply()), responses=[])

    monkeypatch.setattr(Runner, "_run_sync", mock)
    monkeypatch.setattr(review, "_model_call", REAL_MODEL_CALL)
    received = []

    def check(data):
        received.append(deepcopy(data))
        assert data["recommendations"][0]["tradeoff"].endswith("The full result is unknown.")
        return []

    schema = deepcopy(review.PATCH_SCHEMA)
    payload = request()
    result = review._call("repair", payload, schema, check, tmp_path, {})
    assert len(calls) == 1 and result == received[0]
    assert schema == review.PATCH_SCHEMA and payload == request()
    assert review._call("repair", payload, schema, check, tmp_path, {}) == result
    assert len(calls) == 1 and len(received) >= 2
    saved, = (tmp_path / "recommendation_review/components").glob("*.json")
    value = json.loads(saved.read_bytes())
    assert value["attempts"][0]["editor_submission"] == reply()
    assert value["response"] == result
