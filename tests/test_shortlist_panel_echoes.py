"""An exact copy of fixed prose cannot veto an otherwise valid correction."""

from copy import deepcopy

import pytest

from aso_agents import shortlist_review as review
from test_shortlist_review import model, pool, run


@pytest.mark.parametrize("mode", ["wording", "evidence"])
@pytest.mark.parametrize("copy_fields", [("summary",), ("size_reason",), ("summary", "size_reason")])
def test_preserve_exact_echo_and_reaudit_the_requested_sentence(tmp_path, monkeypatch, mode, copy_fields):
    drafts, edits = [], []

    def edit(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == "explain" and mode == "wording":
            # A notation error keeps the complete wording reply, including the echo fields.
            result["recommendations"][0]["tradeoff"] = "The measured value is null."
        if kind == "audit":
            drafts.append(deepcopy(payload["draft"]))
            if mode == "evidence" and not edits:
                result["issues"] = [{"candidate_id": payload["selected_ids"][0], "field": "tradeoff",
                                     "problem": "Explain the missing observation."}]
        if kind == "repair":
            assert payload["repair_mode"] == mode and not payload["repair_panel"]
            assert list(payload["repair_fields"].values()) == [["tradeoff"]]
            for key in copy_fields:
                result[key] = payload["previous_draft"][key]
            result["recommendations"][0]["tradeoff"] = "The measurement is unavailable."
            edits.append(deepcopy(result))
        return result, metadata

    monkeypatch.setattr(review, "_model_call", edit)
    _, _, receipt = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed" and len(edits) == 1
    assert len(drafts) == (1 if mode == "wording" else 2)
    assert drafts[-1]["recommendations"][0]["tradeoff"] == "The measurement is unavailable."
    assert all(drafts[-1][field] == edits[0][field] for field in copy_fields)
    if mode == "evidence":
        drafts[0]["recommendations"][0]["tradeoff"] = "The measurement is unavailable."
        assert drafts[0] == drafts[1]
    files = [review._read(p) for p in (tmp_path / "recommendation_review/components").glob("*.json")]
    saved, = (item for item in files if item["kind"] == "repair")
    assert saved["attempts"][0]["response"] == edits[0]


@pytest.mark.parametrize("field", ["summary", "size_reason"])
def test_any_changed_panel_text_still_needs_authorization(tmp_path, monkeypatch, field):
    attempts, audited = [], []

    def edit(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == "explain":
            result["recommendations"][0]["tradeoff"] = "The measured value is null."
        if kind == "audit":
            audited.append(payload["draft"])
        if kind == "repair":
            result[field] = payload["previous_draft"][field] + " Added unsupported text."
            result["recommendations"][0]["tradeoff"] = "The measurement is unavailable."
            attempts.append(deepcopy(result))
        return result, metadata

    monkeypatch.setattr(review, "_model_call", edit)
    _, _, receipt = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "unavailable" and len(attempts) == review.ATTEMPTS
    assert not audited


@pytest.mark.parametrize("requested", ["summary", "size_reason"])
@pytest.mark.parametrize("present", [True, False])
def test_allow_null_for_another_panel_field_only(tmp_path, monkeypatch, requested, present):
    drafts, edits = [], []

    def edit(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == "audit":
            drafts.append(deepcopy(payload["draft"]))
            if not edits:
                result["issues"] = [{"candidate_id": "panel", "field": requested,
                                     "problem": "Clarify the scope of the comparison."}]
        if kind == "repair":
            assert payload["repair_fields"] == {"panel": [requested]}
            result.update(summary=None, size_reason=None)
            if present:
                result[requested] = "The selection covers the reviewed entries."
            edits.append(result)
        return result, metadata

    monkeypatch.setattr(review, "_model_call", edit)
    _, _, receipt = run(pool(3), tmp_path, {"candidate_limit": 2})
    if present:
        assert receipt["status"] == "completed" and len(edits) == 1
        assert drafts[1] == {**drafts[0], requested: edits[0][requested]}
    else:
        assert receipt["status"] == "unavailable" and len(drafts) == 1


@pytest.mark.parametrize("echo", ["Prior summary.", "Accepted revision.", None])
def test_focused_retry_keeps_the_accepted_revision(echo):
    original = {"summary": "Prior summary.", "size_reason": "Preserve the count."}
    previous = {**original, "summary": "Accepted revision.",
                "recommendations": [{"candidate_id": "a"}, {"candidate_id": "b"}]}
    item = {"candidate_id": "a", "tradeoff": "Revised."}
    revision = {"summary": echo, "size_reason": original["size_reason"], "recommendations": [item]}
    before = deepcopy((previous, revision))
    merged = review.merge_repair(previous, revision, ["a"], previous_draft=original)
    assert (previous, revision) == before
    assert merged == {**previous, "recommendations": [item, {"candidate_id": "b"}]}
    revision["size_reason"] = "Changed."
    with pytest.raises(ValueError):
        review.merge_repair(previous, revision, ["a"], previous_draft=original)
