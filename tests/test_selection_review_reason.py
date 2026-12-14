"""Only a decision and its reason are required. The reason stays in the review receipt."""
import json

import pytest

from aso_agents import shortlist_review as review


@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_complete_decision_with_long_reason_does_not_ask_again(tmp_path, monkeypatch, provider, answer):
    full = {"reconsider_selection": answer, "reason": "Checked the recorded concern. " * 219 + "Last point."}
    responses = []

    def respond(kind, payload, schema):
        assert kind == "selection_reconsideration"
        responses.append(payload)
        return dict(full), [{"id": "reviewed"}]

    monkeypatch.setattr(review, "_model_call", respond)
    for _ in range(2):
        returned = review._reconsider_selection({"findings": []}, tmp_path, {"provider": provider})
        assert returned == full
    assert len(responses) == 1
    path, = (tmp_path / "recommendation_review" / "components").glob("*.json")
    data = json.loads(path.read_text())
    assert data["response"] == full
    attempt, = data["attempts"]
    assert attempt["model_metadata"] == [{"id": "reviewed"}]
    assert attempt["validation_errors"] == []


@pytest.mark.parametrize("invalid", [
    {}, {"reconsider_selection": True}, {"reason": "missing choice"},
    {"reconsider_selection": "true", "reason": "string"},
    {"reconsider_selection": 1, "reason": "number"},
    {"reconsider_selection": False, "reason": []},
    {"reconsider_selection": True, "reason": None},
    {"reconsider_selection": True, "reason": ""},
    {"reconsider_selection": False, "reason": " \t\n "},
    {"reconsider_selection": False, "reason": "Two fields only.", "extra": True},
])
def test_bad_decision_still_requires_a_valid_response(tmp_path, monkeypatch, invalid):
    good = {"reconsider_selection": True, "reason": "Evidence conflicts."}
    returned = iter([invalid, good])
    monkeypatch.setattr(review, "_model_call", lambda *_: (next(returned), []))
    assert review._reconsider_selection({}, tmp_path, {}) == good
    path, = (tmp_path / "recommendation_review" / "components").glob("*.json")
    first, last = json.loads(path.read_text())["attempts"]
    assert first["validation_errors"] and not last["validation_errors"]


def test_public_field_lengths_remain_in_effect():
    fields = review.EXPLAIN_SCHEMA["properties"]
    assert fields["size_reason"]["maxLength"] == 500
    assert fields["summary"]["maxLength"] == 900
    assert fields["recommendations"]["items"]["properties"]["tradeoff"]["maxLength"] == 450
