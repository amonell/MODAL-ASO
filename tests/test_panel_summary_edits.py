"""An edit of the panel introduction cannot change the selection or its supporting records."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review
from aso_agents import shortlist_sentence_edit as editor
from aso_agents.provider_recovery import ProviderInterruption
from test_shortlist_review import model, pool, run

INTRO = "The report covers 4 events."
ISSUE = "The file establishes placement, not activity."
FIXED = "The file establishes placement and leaves activity unresolved."


def attempt(text, *, problem=None):
    return {
        "previous_response": {"summary": text, "size_reason": "Keep.", "recommendations": []},
        "repair_mode": "wording",
        "repair_panel": True,
        "repair_fields": {"panel": ["summary"]},
        "fixed_citations": [{"candidate_id": "do_not_send"}],
        "_generation_token_budget": 4000,
        "corrections_needed": ["summary: " + (problem or review._prose_issue(text, summary=True))],
    }


@pytest.mark.parametrize("prefix", [True, False])
def test_one_remaining_sentence_preserves_neighbor_and_budget(prefix):
    summary = " ".join([INTRO, ISSUE] if prefix else [ISSUE, INTRO])
    req = attempt(summary)
    before = deepcopy(req)
    assert "Split" not in req["corrections_needed"][0]
    change = editor.retry(req)
    packet = editor.editor_payload(change)
    assert "do_not_send" not in json.dumps(packet) and INTRO not in json.dumps(packet)
    (item,) = packet["sentences"]
    assert item["sentence"] == ISSUE and item["maximum_sentences"] == 1
    assert item["maximum_words"] == 60 - len(INTRO.split())
    assert item["maximum_characters"] == 900 - len(INTRO) - 1
    assert packet["_generation_token_budget"] == 4000
    updated = editor.apply_edits(req["previous_response"], change, {"text": FIXED})
    assert updated == dict(req["previous_response"], summary=summary.replace(ISSUE, FIXED))
    assert req == before


@pytest.mark.parametrize(
    "text",
    [
        "The file establishes placement. Activity is unknown.",
        "It covers 5 events.",
        " ".join(["word"] * 56) + ".",
        ISSUE,
        "",
        "An observation.\nThe limitation.",
        "No period",
    ],
)
def test_cannot_break_the_summary_limits_or_introduce_a_number(text):
    req = attempt(INTRO + " " + ISSUE)
    with pytest.raises(ValueError):
        editor.apply_edits(req["previous_response"], editor.retry(req), {"text": text})


@pytest.mark.parametrize(
    "too_long",
    [
        " ".join(["observations"] * 61) + ".",
        "One. Two. Three.",
        " ".join(["evidence"] * 101) + ".",
    ],
)
def test_shortening_a_whole_summary_keeps_full_context(too_long):
    req = attempt(too_long)
    if len(too_long) > 900:
        req["corrections_needed"] = review._validate(
            req["previous_response"], review.WORDING_PATCH_SCHEMA, lambda _: []
        )
        assert req["corrections_needed"] == ["At /summary: maxLength requires 900"]
    assert editor.retry(req) is None


def test_cannot_lose_a_quantity_or_change_its_sign():
    text = "The change was −1.8%, not a measured response."
    req = attempt(INTRO + " " + text)
    plan = editor.retry(req)
    good = "The predicted change of −1.8% remains unmeasured."
    updated = editor.apply_edits(req["previous_response"], plan, {"text": good})
    assert updated["summary"] == INTRO + " " + good
    for wrong in [good.replace("−", ""), good.replace("−1.8%", ""), good.replace("%", "")]:
        with pytest.raises(ValueError):
            editor.apply_edits(req["previous_response"], plan, {"text": wrong})


def test_summary_edit_does_not_bypass_substantive_review_or_change_source_draft():
    req = attempt(INTRO + " " + ISSUE)
    plan = editor.retry(req)
    original = deepcopy(req["previous_response"])
    response = editor.apply_edits(original, plan, {"text": FIXED})
    problems = review._validate(response, review.WORDING_PATCH_SCHEMA, lambda _: ["Unsupported claim."])
    assert problems == ["Unsupported claim."]
    assert original == req["previous_response"]
    with pytest.raises(ValueError, match="changed"):
        editor.apply_edits(response, plan, {"text": FIXED})


def test_summary_uses_all_the_space_for_a_single_observation_with_a_limitation():
    req = attempt(ISSUE)
    edit = editor.retry(req)
    (item,) = editor.editor_payload(edit)["sentences"]
    assert (item["maximum_sentences"], item["maximum_words"]) == (2, 60)
    replacement = "The file establishes placement. Activity remains unknown."
    assert (
        editor.apply_edits(req["previous_response"], edit, {"text": replacement})["summary"]
        == replacement
    )


def test_summary_retry_needs_a_local_issue_and_no_unresolved_phrase():
    req = attempt(INTRO + " " + ISSUE)
    assert editor.retry(req)
    for patch in [
        {"repair_fields": {}},
        {"repair_panel": False},
        {"repair_mode": "evidence"},
        {"corrections_needed": req["corrections_needed"] + ["item/evidence_paths: Bad citation."]},
        {"corrections_needed": ["summary: The evidence does not support the claim."]},
        {"verified_phrases": {"placement": "fixed phrase"}},
    ]:
        assert editor.retry({**req, **patch}) is None


def test_summary_only_change_is_checked_again_and_reused(tmp_path, monkeypatch):
    seen = []
    expected = {}

    def respond(kind, payload, schema):
        mode = payload.get("repair_mode", kind)
        seen.append(mode)
        if mode == "sentence":
            assert schema == review.SUMMARY_TEXT_SCHEMA
            assert review._request_instructions(kind, payload) == editor.SUMMARY_INSTRUCTIONS
            assert payload["summary_only"]
            assert editor.editor_payload(payload)["sentences"][0]["maximum_sentences"] == 1
            return {"text": FIXED}, []
        result, meta = model(kind, payload, schema)
        if kind == "explain":
            result["summary"] = INTRO + " " + ISSUE
            expected.update(deepcopy(result))
        if kind == "audit":
            assert payload["draft"] == dict(expected, summary=INTRO + " " + FIXED)
        return result, meta

    monkeypatch.setattr(review, "_model_call", respond)
    for _ in range(2):
        _, _, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
        assert receipt["status"] == "completed"
    assert seen == ["rank", "explain", "wording", "sentence", "audit"]
    files = [
        json.loads(p.read_bytes())
        for p in (tmp_path / "recommendation_review/components").glob("*.json")
    ]
    (repair,) = [c for c in files if c["kind"] == "repair"]
    last = repair["attempts"][-1]
    assert last["instructions_sha256"] == review.digest(editor.SUMMARY_INSTRUCTIONS)
    assert last["sentence_revision"] == {"text": FIXED}
    assert last["sentence_request"]["output_schema"] == review.SUMMARY_TEXT_SCHEMA


def test_interrupted_summary_reuses_the_unchanged_text(tmp_path, monkeypatch):
    requests = []

    def respond(kind, payload, schema):
        if payload.get("repair_mode") == "sentence":
            requests.append(deepcopy(payload))
            if len(requests) == 1:
                raise ProviderInterruption("transport", "no answer")
            return {"text": FIXED}, []
        result, meta = model(kind, payload, schema)
        if kind == "explain":
            result["summary"] = INTRO + " " + ISSUE
        return result, meta

    monkeypatch.setattr(review, "_model_call", respond)
    with pytest.raises(ProviderInterruption):
        run(pool(), tmp_path, {"candidate_limit": 2})
    _, _, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed" and len(requests) == 2 and requests[0] == requests[1]
