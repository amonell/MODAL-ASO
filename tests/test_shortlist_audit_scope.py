"""A shorter audit schedule must preserve independent checks and exact coverage."""
import json

import pytest

from aso_agents import shortlist_review as review
from test_shortlist_review import pool, run, model


@pytest.mark.parametrize("count", range(33))
def test_assignments_are_complete_and_ordered(count):
    ids = list(range(count))
    groups = review._audit_assignments(ids)
    assert [item for group in groups for item in group] == ids
    assert all(len(group) <= review.AUDIT_BATCH_MOLECULES for group in groups)
    if count <= review.AUDIT_BATCH_MOLECULES:
        assert groups == [ids]
    elif count <= review.MAX_WORKERS * review.AUDIT_BATCH_MOLECULES:
        assert len(groups) <= review.MAX_WORKERS
    assert all(groups) or groups == [[]]


def assert_complete(tmp_path, ids):
    path, = (tmp_path / "recommendation_review/editorial").glob("*.json")
    saved = json.loads(path.read_text())
    audit = saved["audit"]
    assert audit["reviewed_ids"] == ids
    assert [item["candidate_id"] for item in audit["checks"]] == ids
    fields = [(item["candidate_id"], item["field"]) for item in audit["field_reviews"]]
    expected = [(key, field) for key in ids for field in ("why_chosen", "tradeoff", "panel_role")]
    assert sorted(fields) == sorted([*expected, ("panel", "summary"), ("panel", "size_reason")])
    assert audit["issues"] == []
    return path


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_one_complete_audit_of_a_short_draft(tmp_path, monkeypatch, count):
    audits = []
    def record(kind, payload, schema):
        if kind == "audit":
            audits.append(payload)
        return model(kind, payload, schema)
    monkeypatch.setattr(review, "_model_call", record)
    selected, _, receipt = run(pool(6), tmp_path, {"candidate_limit": count})
    assert receipt["status"] == "completed" and len(selected) == count
    ids = receipt["selected_ids"]
    request, = audits
    assert request["selected_ids"] == ids
    assert request["audit_scope"] == {"candidate_ids": ids, "include_panel_fields": True}
    assert [r["displayed_candidate"] for r in request["cited_measurements"]] == ids
    assert len(request["evidence"]["ids"]) == 6
    assert_complete(tmp_path, ids)


@pytest.mark.parametrize("count", [3, 4])
def test_truncated_review_splits_assignment_and_resumes_without_repeating_calls(tmp_path, monkeypatch, count):
    audits = []
    def limited(kind, payload, schema):
        if kind == "audit":
            audits.append(payload)
            if len(payload["selected_ids"]) > 2:
                raise review.ReviewTokenLimit("truncated")
        return model(kind, payload, schema)
    monkeypatch.setattr(review, "_model_call", limited)
    selected, _, receipt = run(pool(6), tmp_path, {"candidate_limit": count})
    assert receipt["status"] == "completed" and len(selected) == count
    ids = receipt["selected_ids"]
    first, left, right = audits
    assert first["selected_ids"] == left["selected_ids"] + right["selected_ids"] == ids
    assert left["audit_scope"]["include_panel_fields"] is True
    assert right["audit_scope"]["include_panel_fields"] is False
    for key in ("draft", "complete_panel", "evidence", "numeric_comparisons", "goal"):
        assert first[key] == left[key] == right[key]
    assert first["cited_measurements"] == left["cited_measurements"] + right["cited_measurements"]
    saved = [json.loads(p.read_text()) for p in (tmp_path / "recommendation_review/components").glob("*.json")]
    paused, = [d for d in saved if d["kind"] == "audit" and d["status"] == "incomplete"]
    assert [a.get("error_type") for a in paused["attempts"]] == ["ReviewTokenLimit"]
    assert_complete(tmp_path, ids).unlink()
    receipt_path = tmp_path / "recommendation_review.json"
    receipt_path.unlink()
    def offline(*args):
        pytest.fail("Expected an offline replay of the same two accepted assignments")
    monkeypatch.setattr(review, "_model_call", offline)
    _, _, result = run(pool(6), tmp_path, {"candidate_limit": count})
    assert result["status"] == "completed"
    assert_complete(tmp_path, ids)


def test_a_second_worker_cannot_recheck_the_panel_or_hide_an_interruption():
    calls = []
    def truncated(part, panel):
        assert not panel
        calls.append(part)
        if len(calls) == 1:
            raise review.ReviewBatchTooLarge("truncated")
        return part
    ids = list("abcd")
    assert review._audit_assignment(truncated, 1, ids) == [ids[:2], ids[2:]]
    assert calls == [ids, ids[:2], ids[2:]]
    def unavailable(*args):
        raise review.ProviderInterruption("transport", "No result received")
    with pytest.raises(review.ProviderInterruption):
        review._audit_assignment(unavailable, 0, ids)


def test_incomplete_group_does_not_pass_on_a_subset(tmp_path, monkeypatch):
    sizes = []
    def missing(kind, payload, schema):
        response, meta = model(kind, payload, schema)
        if kind == "audit":
            sizes.append(len(payload["selected_ids"]))
            response["field_reviews"].pop(0)
        return response, meta
    monkeypatch.setattr(review, "_model_call", missing)
    _, _, receipt = run(pool(6), tmp_path, {"candidate_limit": 4})
    assert receipt["status"] != "completed"
    assert sizes and set(sizes) == {4}


def test_correction_for_second_group_asks_only_for_the_assigned_fields(tmp_path, monkeypatch):
    calls = []
    def missing_once(kind, payload, schema):
        result, meta = model(kind, payload, schema)
        if kind == "audit" and not payload["audit_scope"]["include_panel_fields"]:
            calls.append(payload)
            if len(calls) == 1:
                result["field_reviews"].pop(0)
        return result, meta
    monkeypatch.setattr(review, "AUDIT_BATCH_MOLECULES", 2)
    monkeypatch.setattr(review, "_model_call", missing_once)
    _, _, receipt = run(pool(6), tmp_path, {"candidate_limit": 3})
    assert receipt["status"] == "completed"
    first, retry = calls
    assert first["selected_ids"] == retry["selected_ids"] == receipt["selected_ids"][2:]
    assert "Omit the separately assigned panel fields" in " ".join(retry["corrections_needed"])
    assert_complete(tmp_path, receipt["selected_ids"])
