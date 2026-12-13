"""Check that evidence pages share a single request pool and retain their original meaning."""
from contextvars import ContextVar
from copy import deepcopy
from threading import Barrier, Event, Lock

import pytest

from aso_agents import shortlist_review as review
from aso_agents import shortlist_paging as paging
from aso_agents.provider_recovery import ProviderInterruption


def entry(name, repeats=90_000):
    return {
        "id": name,
        "eligible": True,
        "identity": (name,),
        "facts": {"/contexts/0/long_log": "data " * repeats},
    }


def reply(kind, payload, schema, check, directory, configuration):
    assert kind == "evidence"
    records = payload["records"]
    result = {
        "reviewed_count": len(records),
        "selected_ids": [r["id"] for r in records[: payload["selection_limit"]]],
    }
    assert check(result) == []
    return result


def test_concurrent_pages_of_one_entry_match_serial_review(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "MAX_WORKERS", 2)
    monkeypatch.setattr(paging, "needs_paging", lambda *a: True)
    original = entry("A", 235_000)
    expected = paging.review_large_entry(deepcopy(original), {}, tmp_path, {}, reply)
    assert [s["phase"] for s in expected["evidence_review"]["passes"]].count("reduction") > 0
    context = ContextVar("parent_request")
    context.set("parent")
    end = Event()
    arrivals = []
    running = peak = 0
    lock = Lock()

    def concurrent(*args):
        nonlocal running, peak
        assert context.get() == "parent"
        scope = args[1]["review_scope"]
        with lock:
            running += 1
            peak = max(peak, running)
        if scope["phase"] == "source" and scope["page"] == 1:
            assert end.wait(timeout=4)
        response = reply(*args)
        with lock:
            arrivals.append((scope["phase"], scope["page"]))
            running -= 1
            if scope["phase"] == "source" and scope["page"] == 2:
                end.set()
            if scope["phase"] == "reduction":
                assert (
                    sum(phase == "source" for phase, _ in arrivals)
                    == expected["evidence_review"]["source_pages_reviewed"]
                )
        return response

    monkeypatch.setattr(review, "_call", concurrent)
    original_copy = deepcopy(original)
    result = review._page_large_evidence({"A": original}, {}, tmp_path, {})
    assert arrivals[0] == ("source", 2)
    assert peak == 2
    assert original_copy == original
    assert result == {"A": expected}


def test_entries_share_the_same_slots_and_preserve_order(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "MAX_WORKERS", 3)
    monkeypatch.setattr(paging, "needs_paging", lambda *a: True)
    catalog = {name: entry(name, n) for name, n in zip("acbdef", [74000, 2, 2, 3, 89000, 5])}
    catalog["skipped"] = {"id": "skipped", "eligible": False}
    expected = {
        k: paging.review_large_entry(v, {}, tmp_path, {}, reply) if v["eligible"] else v
        for k, v in catalog.items()
    }
    first = Barrier(3, timeout=4)
    calls = []
    lock = Lock()
    active = peak = 0

    def concurrent(*args):
        nonlocal active, peak
        payload = args[1]
        key = payload["molecule"]["id"]
        with lock:
            active += 1
            peak = max(peak, active)
            calls.append((key, payload["review_scope"]["page"]))
            arrive = len(calls) <= 3
        if arrive:
            first.wait()
        value = reply(*args)
        with lock:
            active -= 1
        return value

    monkeypatch.setattr(review, "_call", concurrent)
    result = review._page_large_evidence(catalog, {}, tmp_path, {})
    assert set(calls[:3]) == {("a", 1), ("b", 1), ("c", 1)}
    assert peak == 3
    assert len(calls) == sum(
        len(e.get("evidence_review", {}).get("passes", [])) for e in expected.values()
    )
    assert result == expected
    assert list(result) == list(catalog)


def test_stop_submitting_and_surface_provider_pause_across_pages(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "MAX_WORKERS", 2)
    monkeypatch.setattr(paging, "needs_paging", lambda *a: True)
    first = Barrier(2, timeout=4)
    started = []
    progress = []

    def fail(*args):
        number = args[1]["review_scope"]["page"]
        started.append(number)
        first.wait()
        if number == 1:
            raise ValueError("bad answer")
        raise ProviderInterruption("transport", "waiting for a reply")

    monkeypatch.setattr(review, "_call", fail)
    monkeypatch.setattr(review, "_progress", lambda *a, **kw: progress.append(kw))
    with pytest.raises(ProviderInterruption):
        review._page_large_evidence({"A": entry("A")}, {}, tmp_path, {})
    assert sorted(started) == [1, 2]
    assert all(e["reviewed"] == 0 for e in progress)


def test_slow_pages_show_recent_progress_before_one_entry_is_complete(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(review, "MAX_WORKERS", 1)
    monkeypatch.setattr(paging, "needs_paging", lambda *a: True)
    current = 1.0
    events = []

    def slow(*args):
        nonlocal current
        current += 125
        return reply(*args)

    monkeypatch.setattr(review, "time", SimpleNamespace(monotonic=lambda: current))
    monkeypatch.setattr(review, "_call", slow)
    monkeypatch.setattr(review, "_progress", lambda _, msg, **kw: events.append((msg, kw)))
    result = review._page_large_evidence({"A": entry("A")}, {}, tmp_path, {})
    count = len(result["A"]["evidence_review"]["passes"])
    assert count >= 3
    assert [v["pages_checked"] for _, v in events[1:-1]] == list(range(1, count))
    assert all(v["reviewed"] == 0 for _, v in events[:-1])
    assert "1 page " in events[1][0]
    assert "2 pages " in events[2][0]
    assert events[-1][1]["reviewed"] == 1


def test_long_library_shows_progress_between_percentage_updates(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(review, "MAX_WORKERS", 1)
    monkeypatch.setattr(paging, "needs_paging", lambda *a: True)
    current = 0
    progress = []

    def slow(*args):
        nonlocal current
        current += 125
        return reply(*args)

    monkeypatch.setattr(review, "time", SimpleNamespace(monotonic=lambda: current))
    monkeypatch.setattr(review, "_call", slow)
    monkeypatch.setattr(review, "_progress", lambda _, msg, **kw: progress.append(kw["reviewed"]))
    items = {str(n): entry(str(n), 1) for n in range(120)}
    review._page_large_evidence(items, {}, tmp_path, {})
    assert progress == list(range(121))
