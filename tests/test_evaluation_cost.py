"""No external provider is contacted by these tests."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
import sqlite3
import subprocess
import sys

import pytest

from aso_agents.evaluation_cost import reserve
from aso_agents.provider_recovery import ProviderInterruption


def test_live_dispatch_waits_for_temporary_reservations_but_keeps_unbilled_work_charged(plan):
    from aso_agents.evaluation_cost import generation_budget

    # Two full $0.010 reservations plus $0.001 for settled usage.
    plan.write_text(json.dumps({**json.loads(plan.read_text()), "maximum_usd": 0.021}))
    ready, finish = Event(), Event()

    def slower():
        with generation_budget("test", "fake") as pending:
            ready.set()
            assert finish.wait(10)
            pending.settle({"usage": {"input_tokens": 10, "output_tokens": 5}})

    def next_request():
        with generation_budget("test", "fake") as hold:
            hold.settle({"usage": {"input_tokens": 10, "output_tokens": 5}})
            return hold

    # One unknown bill must stay reserved even after the slow call returns.
    reserve("test", "fake").settle({})
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(slower)
        assert ready.wait(10)
        second = pool.submit(next_request)
        try:
            with pytest.raises(TimeoutError):
                second.result(timeout=.2)
        finally:
            finish.set()
        first.result(timeout=10)
        last = second.result(timeout=10)
    with sqlite3.connect(last.ledger) as db:
        assert db.execute("SELECT SUM(accounted_nusd), SUM(settled), COUNT(*) FROM calls").fetchone() == (
            10_040_000, 2, 3)


def test_settled_charge_still_has_to_leave_room_for_an_entire_generation(plan):
    from aso_agents.evaluation_cost import generation_budget

    reserve("test", "fake").settle({})
    with generation_budget("test", "fake") as hold:
        hold.settle({"usage": {"input_tokens": 1, "output_tokens": 1}})
    with pytest.raises(ProviderInterruption) as caught:
        with generation_budget("test", "fake"):
            pytest.fail("Known usage plus two whole generations exceeds this plan")
    assert caught.value.reason == "spending_limit"


def test_live_dispatches_share_available_capacity_and_failure_does_not_free_it(plan):
    from aso_agents.evaluation_cost import generation_budget

    started, finish = Event(), Event()

    def in_flight():
        with generation_budget("test", "fake"):
            started.set()
            assert finish.wait(10)
            raise RuntimeError("unknown bill")

    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(in_flight)
        assert started.wait(10)
        try:
            with generation_budget("test", "fake") as hold:
                assert not finish.is_set()
                assert hold.number == 2
        finally:
            finish.set()
        with pytest.raises(RuntimeError, match="unknown bill"):
            task.result(timeout=10)
    with pytest.raises(ProviderInterruption) as caught:
        with generation_budget("test", "fake"):
            pytest.fail("unpriced work must retain its reservation")
    assert caught.value.reason == "spending_limit"


def test_dead_worker_releases_lock_but_cannot_release_unknown_charge(plan):
    from aso_agents.evaluation_cost import generation_budget

    code = """
import os
from aso_agents.evaluation_cost import generation_budget
with generation_budget("test", "fake"):
    os._exit(73)
"""
    assert subprocess.run([sys.executable, "-c", code], timeout=30).returncode == 73
    with generation_budget("test", "fake") as second:
        assert second.number == 2
    with pytest.raises(ProviderInterruption) as caught:
        with generation_budget("test", "fake"):
            pytest.fail("Pending charge must remain reserved")
    assert caught.value.reason == "spending_limit"


def test_missing_plan_does_not_leave_marker(plan):
    from aso_agents.evaluation_cost import generation_budget

    plan.unlink()
    with pytest.raises(FileNotFoundError):
        with generation_budget("test", "fake"):
            pytest.fail("No plan")
    assert not list(plan.parent.glob("rates.json*"))


def test_reentrant_dispatch_cannot_wait_for_itself(plan):
    from aso_agents.evaluation_cost import generation_budget

    with generation_budget("test", "fake"), generation_budget("test", "fake"):
        with pytest.raises(ProviderInterruption) as caught:
            with generation_budget("test", "fake"):
                pytest.fail("No admission should be possible")
        assert caught.value.reason == "spending_limit"


@pytest.fixture
def plan(tmp_path, monkeypatch):
    path = tmp_path / "rates.json"
    path.write_text(json.dumps({"maximum_usd": 0.02, "rates": {"test/fake": {
        "maximum_input_tokens": 4000, "maximum_output_tokens": 3000,
        "input_per_million": 1, "output_per_million": 2}}}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(path))
    return path


def test_concurrent_calls_reserve_before_dispatch(plan):
    def claim(_):
        try:
            return reserve("test", "fake")
        except ProviderInterruption as exc:
            assert exc.reason == "spending_limit"

    with ThreadPoolExecutor(6) as pool:
        approved = [hold for hold in pool.map(claim, range(6)) if hold]
    assert len(approved) == 2
    approved[0].settle({"usage": {"input_tokens": 20, "output_tokens": 2, "cost": 0.005}})
    approved[0].settle({"usage": {"input_tokens": 1, "output_tokens": 1}})  # immutable
    approved[1].settle({"usage": {"input_tokens": 20, "output_tokens": 2}})
    new = reserve("test", "fake")
    with sqlite3.connect(new.ledger) as db:
        assert db.execute("SELECT SUM(accounted_nusd) FROM calls").fetchone()[0] == 15_024_000


@pytest.mark.parametrize("response", [{}, {"usage": {}}, {"usage": {"input_tokens": 0, "output_tokens": 0}},
                                       {"usage": {"input_tokens": 10, "output_tokens": 0, "cost": "NaN"}},
                                       {"usage": {"input_tokens": 1, "output_tokens": 2, "server_tool_use": True}},
                                       {"usage": {"input_tokens": 1, "output_tokens": 2, "server_tool_use": "unknown"}},
                                       {"usage": {"input_tokens": 1, "output_tokens": 2, "server_tool_use": {"calls": 1}}}])
def test_unknown_cost_keeps_reservation(plan, response):
    reserve("test", "fake").settle(response)
    reserve("test", "fake")
    with pytest.raises(ProviderInterruption) as caught:
        reserve("test", "fake")
    assert caught.value.reason == "spending_limit"


def test_unpriced_route_and_excess_bill_block_further_calls(plan):
    with pytest.raises(ProviderInterruption) as caught:
        reserve("test", "new")
    assert caught.value.reason == "unpriced_model"
    reserve("test", "fake").settle({"usage": {"input_tokens": 1, "output_tokens": 2, "cost": .011}})
    with pytest.raises(ProviderInterruption) as caught:
        reserve("test", "fake")
    assert caught.value.reason == "pricing_mismatch"


def test_plan_cannot_change_in_place_or_disable_default_calls(plan, monkeypatch):
    reserve("test", "fake")
    plan.write_text(plan.read_text() + "\n")
    with pytest.raises(ProviderInterruption) as caught:
        reserve("test", "fake")
    assert caught.value.reason == "spending_plan_changed"
    monkeypatch.delenv("ASO_EVAL_BUDGET_FILE")
    assert reserve("test", "any") is None
