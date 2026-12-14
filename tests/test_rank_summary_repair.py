"""A prose correction cannot modify the ranked decision that it describes."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as rank

DECISION = {"ordered_ids": ["c", "a", "b"], "preferred_ids": ["c", "a"], "suggested_size": 2}
ORIGINAL = dict(DECISION, summary="s" * 951)


def exercise(directory, monkeypatch, responses, validation=lambda _: []):
    calls = []
    def scripted(kind, payload, schema):
        calls.append((kind, payload, schema))
        recorded = responses[len(calls) - 1]
        if isinstance(recorded, Exception):
            raise recorded
        return deepcopy(recorded), [{"id": str(len(calls))}]

    monkeypatch.setattr(rank, "_model_call", scripted)
    def run():
        return rank._call("rank", {"evidence": {"ids": ["a", "b", "c"]}}, rank.RANK_SCHEMA,
                          validation, directory, {})
    return run, calls


def receipt(directory):
    [path] = (directory / "recommendation_review" / "components").glob("*.json")
    return json.loads(path.read_text())


@pytest.mark.parametrize("revision", [
    {"summary": "x" * 964}, dict(DECISION, summary="unexpected fields", suggested_size=1),
    {"summary": None}, RuntimeError("unavailable"),
])
def test_repeated_repair_keeps_rank_and_send_only_prose(tmp_path, monkeypatch, revision):
    observed = []
    run, calls = exercise(tmp_path, monkeypatch, [ORIGINAL, revision, {"summary": "Brief."}],
                          lambda value: observed.append(deepcopy(value)) or [])
    result = run()
    assert result == dict(DECISION, summary="Brief.")
    assert observed[-1] == result
    assert [kind for kind, *_ in calls] == ["rank", "rank_summary", "rank_summary"]
    for _, request, schema in calls[1:]:
        assert list(schema["properties"]) == ["summary"]
        assert "evidence" not in request and "previous_response" not in request
        assert request["summary"] == ORIGINAL["summary"]
    record = receipt(tmp_path)
    assert record["status"] == "accepted" and len(record["attempts"]) == 3
    assert record["attempts"][0]["response"] == ORIGINAL
    for attempt in record["attempts"][1:]:
        assert attempt["revision"] == "summary"
    assert record["attempts"][-1]["response"] == result
    assert run() == result and len(calls) == 3


def test_other_schema_errors_require_normal_retry(tmp_path, monkeypatch):
    corrected = dict(DECISION, summary="Short.")
    run, calls = exercise(tmp_path, monkeypatch, [dict(ORIGINAL, ordered_ids=["a", "a"]), corrected])
    assert run() == corrected
    assert [kind for kind, *_ in calls] == ["rank", "rank"]


def test_merged_rank_still_undergoes_task_validation(tmp_path, monkeypatch):
    fixed = dict(DECISION, summary="Valid.")
    run, calls = exercise(tmp_path, monkeypatch, [ORIGINAL, {"summary": "Invalid."}, fixed],
                          lambda row: ["unsupported"] if row["summary"] == "Invalid." else [])
    assert run() == fixed
    assert [kind for kind, *_ in calls] == ["rank", "rank_summary", "rank"]


def test_exhausted_repair_never_accepts_oversize_and_resumes_same_ranking(tmp_path, monkeypatch):
    run, calls = exercise(tmp_path, monkeypatch, [ORIGINAL, {"summary": "a"*964}, {"summary": "b"*925},
                                                 {"summary": "Corrected."}])
    with pytest.raises(rank.InvalidReviewResponse):
        run()
    assert len(calls) == rank.ATTEMPTS
    assert receipt(tmp_path)["status"] == "incomplete"
    assert run() == dict(DECISION, summary="Corrected.")
    assert [kind for kind, *_ in calls] == ["rank", "rank_summary", "rank_summary", "rank_summary"]
    for pos, length in [(2, 964), (3, 925)]:
        assert calls[pos][1]["summary"] == ORIGINAL["summary"]
        assert str(length) in " ".join(calls[pos][1]["corrections_needed"])
        assert "aaa" not in json.dumps(calls[pos][1]) and "bbb" not in json.dumps(calls[pos][1])


def test_shortening_cannot_hide_an_invalid_ranking_reason(tmp_path, monkeypatch):
    first = dict(ORIGINAL, summary="Invalid criterion. " * 51)
    fresh = dict(DECISION, ordered_ids=["a", "c", "b"], preferred_ids=["a", "c"], summary="Corrected.")
    calls = []

    def answer(kind, payload, schema):
        calls.append((kind, payload))
        if len(calls) == 1:
            return first, []
        if kind == "rank_summary":
            return {"summary": "Looks plausible."}, []
        return fresh, []

    def check(v):
        return ["Reconsider the invalid criterion."] if "Invalid criterion." in v["summary"] else []

    monkeypatch.setattr(rank, "_model_call", answer)
    result = rank._call("rank", {}, rank.RANK_SCHEMA, check, tmp_path, {})
    assert result == fresh
    assert [name for name, _ in calls] == ["rank", "rank"]
    assert calls[-1][1]["previous_response"] == first
    assert "Reconsider the invalid criterion." in calls[-1][1]["corrections_needed"]
    assert "Reconsider the invalid criterion." in receipt(tmp_path)["attempts"][0]["validation_errors"]


@pytest.mark.parametrize(("kind", "schema"), [
    ("nominate", rank.NOMINATE_SCHEMA), ("select", rank.SELECT_SCHEMA),
])
def test_shortening_preserves_screened_members_and_reviewed_count(tmp_path, monkeypatch, kind, schema):
    before = {"reviewed_count": 38, "nominated_ids": [6, 2], "summary": "a" * 951}
    if kind == "select":
        before["suggested_size"] = 2
    calls = []

    def answer(stage, payload, requested):
        calls.append((stage, payload))
        if len(calls) == 1:
            return before, []
        if stage == "rank_summary":
            return {"summary": "Shorter."}, []
        return dict(before, nominated_ids=[5, 3], summary="Changed."), []

    monkeypatch.setattr(rank, "_model_call", answer)
    req = {"evidence": {"ids": list(range(38))}}
    result = rank._call(kind, req, schema, lambda _: [], tmp_path, {})
    assert result == dict(before, summary="Shorter.")
    assert [n for n, _ in calls] == [kind, "rank_summary"]
    assert "evidence" not in calls[1][1] and "nominated_ids" not in calls[1][1]


def test_resume_validates_original_before_shortening(tmp_path, monkeypatch):
    # The task check can change between opening a previous record and resuming it.
    checks = []
    run, calls = exercise(tmp_path, monkeypatch, [
        ORIGINAL, {"summary": "x" * 920}, {"summary": "y" * 930}, dict(DECISION, summary="Full review."),
    ], lambda v: checks if v == ORIGINAL else [])
    with pytest.raises(rank.InvalidReviewResponse):
        run()
    checks.append("Reconsider membership.")
    assert run() == dict(DECISION, summary="Full review.")
    assert calls[-1][0] == "rank" and calls[-1][1]["previous_response"] == ORIGINAL
    assert "Reconsider membership." in calls[-1][1]["corrections_needed"]


def test_saved_edit_is_rechecked_but_new_full_review_takes_priority(tmp_path, monkeypatch):
    checks = []
    shortened = dict(DECISION, summary="Brief.")
    run, calls = exercise(tmp_path, monkeypatch, [ORIGINAL, {"summary": "Brief."}, shortened],
                          lambda v: checks if v == ORIGINAL else [])
    assert run() == shortened
    checks.append("The original criterion is unsupported.")
    assert run() == shortened
    assert calls[-1][0] == "rank" and checks[0] in calls[-1][1]["corrections_needed"]
    assert run() == shortened
    assert [stage for stage, _, _ in calls] == ["rank", "rank_summary", "rank"]


def test_unmatched_saved_rewrite_cannot_supply_ranked_fields(tmp_path, monkeypatch):
    full = dict(DECISION, summary="Full review.")
    run, calls = exercise(tmp_path, monkeypatch, [ORIGINAL, {"summary": "Brief."}, full])
    run()
    [path] = (tmp_path / "recommendation_review" / "components").glob("*.json")
    saved = receipt(tmp_path)
    saved["attempts"][0]["response"]["preferred_ids"] = ["c"]
    path.write_text(json.dumps(saved))
    assert run() == full
    assert calls[-1][0] == "rank"
    assert "saved edit" in " ".join(calls[-1][1]["corrections_needed"])


@pytest.mark.parametrize("bad", [
    {"summary": "Private", "unexpected_field": "do not forward"},
    {"summary": None}, RuntimeError("Private"),
])
def test_rewrite_feedback_does_not_forward_rejected_fields(tmp_path, monkeypatch, bad):
    run, calls = exercise(tmp_path, monkeypatch, [ORIGINAL, bad, {"summary": "Brief."}])
    run()
    last = calls[-1][1]
    assert last["corrections_needed"] and last["summary"] == ORIGINAL["summary"]
    assert "Private" not in json.dumps(last) and "unexpected_field" not in json.dumps(last)
