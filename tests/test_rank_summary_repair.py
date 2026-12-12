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
