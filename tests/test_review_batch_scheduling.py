"""Independent requests can finish out of order. Pauses take precedence over results."""
from collections import Counter
from contextvars import ContextVar
from threading import Barrier, Event, Lock, get_ident

import pytest

from aso_agents import safeguard_review as review
from aso_agents.provider_recovery import ProviderInterruption
from test_safeguard_coverage import proposals, reply


def test_independent_checks_keep_their_context_and_input_order(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 1)
    cases, _ = proposals(9)
    keys = [c["case_id"] for c in cases]
    local = ContextVar("example")
    local.set("this task")
    group = Barrier(4, timeout=4)
    gate = Event()
    lock = Lock()
    active = set()
    peak = []
    order = []
    traces = ["earlier"]

    def answer(payload, traces=None):
        (case,) = payload["cases"]
        idx = keys.index(case["case_id"])
        assert local.get() == "this task"
        local.set("worker")
        with lock:
            active.add(idx)
            peak.append(len(active))
        if idx < 4:
            group.wait()
        if idx == 0:
            assert gate.wait(4)
        traces.append(idx)
        with lock:
            order.append(idx)
            active.remove(idx)
        if idx == 3:
            gate.set()
        return {"decisions": [reply(case)]}

    monkeypatch.setattr(review, "_review_batch", answer)
    out = review.review_plan({}, cases, traces=traces, checkpoint_directory=tmp_path)
    assert out["status"] == "completed"
    assert max(peak) == 4 and order.index(3) < order.index(0)
    assert local.get() == "this task"
    assert list(out["decisions"]) == keys
    assert [row["case_ids"] for row in out["batches"]] == [[k] for k in keys]
    assert traces == ["earlier", *range(9)]
    assert len(list(tmp_path.glob("*.json"))) == 9
    again = review.review_plan({}, cases, traces=traces, checkpoint_directory=tmp_path)
    assert out["decisions"] == again["decisions"]
    assert all(b["attempts"][0]["reused"] for b in again["batches"])
    assert traces == ["earlier", *range(9)] and len(order) == 9


def test_repair_is_local_to_the_incomplete_batch(monkeypatch):
    cases, _ = proposals(8)
    keys = [c["case_id"] for c in cases]
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 2)
    seen = []

    def answer(payload, traces=None):
        checked = payload["cases"]
        indices = [keys.index(c["case_id"]) for c in checked]
        seen.extend(indices)
        traces.append(indices)
        if "corrections_needed" in payload:
            assert indices == [3] and set(payload["corrections_needed"]) == {keys[3]}
        elif indices == [2, 3]:
            checked = checked[:1]
        return {"decisions": [reply(c) for c in checked]}

    traces = []
    monkeypatch.setattr(review, "_review_batch", answer)
    out = review.review_plan({}, cases, traces=traces)
    assert out["status"] == "completed"
    assert Counter(seen) == Counter([*range(8), 3])
    assert traces == [[0, 1], [2, 3], [3], [4, 5], [6, 7]]
    assert [len(b["attempts"]) for b in out["batches"]] == [1, 2, 1, 1]


def test_provider_pause_stops_submission_and_preserves_batch_wide_pause(monkeypatch, tmp_path):
    cases, _ = proposals(10)
    keys = [c["case_id"] for c in cases]
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 1)
    calls = []
    barrier = Barrier(4, timeout=4)

    def pause(payload, traces=None):
        (case,) = payload["cases"]
        idx = keys.index(case["case_id"])
        calls.append(idx)
        if idx < 4:
            barrier.wait()
        if idx in (0, 1, 2, 3):
            raise ProviderInterruption("spending_limit" if idx == 2 else "connection", "unavailable")
        return {"decisions": [reply(case)]}

    monkeypatch.setattr(review, "_review_batch", pause)
    with pytest.raises(ProviderInterruption) as stopped:
        review.review_plan({}, cases, checkpoint_directory=tmp_path)
    assert stopped.value.pause_batch and stopped.value.reason == "spending_limit"
    assert sorted(calls) == list(range(4))
    assert not list(tmp_path.glob("*.json"))


def test_single_or_repeated_id_uses_the_calling_thread(monkeypatch, tmp_path):
    cases, _ = proposals(1)
    monkeypatch.setattr(review, "MAX_CASES_PER_BATCH", 1)
    calls = []

    def respond(payload, traces=None):
        calls.append(get_ident())
        return {"decisions": [reply(c) for c in payload["cases"]]}

    monkeypatch.setattr(review, "_review_batch", respond)
    first = review.review_plan({}, cases)
    current = review.review_plan({}, cases * 2, checkpoint_directory=tmp_path)
    assert first["status"] == current["status"] == "completed"
    assert calls == [get_ident()] * 2 and current["batches"][1]["attempts"][0]["reused"]
