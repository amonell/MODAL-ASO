"""Exercise overlapping provider calls without network or credential access."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import sqlite3
from threading import Barrier, Event
from time import monotonic
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from aso_agents import llm_provider as provider
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.telemetry import evaluation_trace
from test_provider_interruption_parity import PAYLOAD


@pytest.mark.parametrize("route", ["openrouter", "anthropic"])
def test_queued_dispatch_does_not_wait_for_every_peer(monkeypatch, tmp_path, route):
    from aso_agents import anthropic_messages, evaluation_cost

    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path))
    monkeypatch.delenv("ASO_LLM_CALL_RESOURCE", raising=False)
    config = provider.get_provider_config({
        "ASO_LLM_PROVIDER": route, "OPENROUTER_API_KEY": "dummy", "ANTHROPIC_API_KEY": "dummy",
    })
    resolved = config.resolve_model(PAYLOAD["model"])
    rate = {"maximum_input_tokens": 4000, "maximum_output_tokens": 3000,
            "input_per_million": 1, "output_per_million": 2}
    plan = tmp_path / "rates.json"
    plan.write_text(json.dumps({"maximum_usd": 0.021, "rates": {route + "/" + resolved: rate}}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(plan))
    sent = []
    started = {name: Event() for name in ("slow", "fast")}
    release = {name: Event() for name in started}
    waiting = Event()
    claim = evaluation_cost._claim

    def track(*args, **kwargs):
        try:
            return claim(*args, **kwargs)
        except evaluation_cost._PendingSettlement:
            waiting.set()
            raise

    def dispatch(**kwargs):
        name = kwargs["messages"][0]["content"][0]["text"] if route == "anthropic" else kwargs["input"]
        sent.append((name, kwargs["max_tokens" if route == "anthropic" else "max_output_tokens"]))
        if name in started:
            started[name].set()
            assert release[name].wait(10)
        return {"id": name, "status": "completed", "output": [],
                "usage": {"input_tokens": 3, "output_tokens": 1}}

    monkeypatch.setattr(evaluation_cost, "_claim", track)
    monkeypatch.setattr(
        provider, "_get_client", lambda *_: SimpleNamespace(responses=SimpleNamespace(create=dispatch))
    )
    monkeypatch.setattr(
        anthropic_messages, "send_messages", lambda _, payload, *args, **kwargs: dispatch(**payload)
    )

    def run(name):
        with evaluation_trace({}) as trace:
            observed = provider.create_response({**PAYLOAD, "input": name}, config)
        assert observed["id"] == name and len(trace.calls) == 1

    with ThreadPoolExecutor(4) as pool:
        slow = pool.submit(run, "slow")
        fast = pool.submit(run, "fast")
        try:
            assert all(ready.wait(5) for ready in started.values())
            earlier = pool.submit(run, "waiting")
            assert waiting.wait(5)
            release["fast"].set()
            fast.result(timeout=5)
            later = pool.submit(run, "later")
            earlier.result(timeout=4)
            later.result(timeout=4)
            assert not slow.done()
        finally:
            for event in release.values():
                event.set()
        slow.result(timeout=5)
    assert len(sent) == 4
    assert [name for name, _ in sent[2:]] == ["waiting", "later"]
    assert len({limit for _, limit in sent}) == 1
    with closing(sqlite3.connect(str(plan) + ".sqlite3")) as db:
        assert db.execute("SELECT COUNT(*), SUM(settled), SUM(accounted_nusd) FROM calls").fetchone() == (
            4, 4, 20_000)


@pytest.mark.parametrize("route,status", [("openrouter", 429), ("anthropic", 429), ("anthropic", 529)])
@pytest.mark.parametrize(
    "scenario",
    [
        "available",
        "still_busy",
        "explicit",
        "off",
        "wrong_key",
        "no_retry",
        "credit",
        "other_error",
        "closed_budget",
    ],
)
def test_one_unanswered_request_can_use_a_later_success(monkeypatch, tmp_path, route, status, scenario):
    from aso_agents import anthropic_messages

    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path))
    monkeypatch.setenv("ASO_LLM_RETRY_BASE_SECONDS", "0.002")
    monkeypatch.setenv("ASO_LLM_RETRY_BUDGET_SECONDS", "1")
    monkeypatch.delenv("ASO_LLM_CALL_RESOURCE", raising=False)
    monkeypatch.delenv("ASO_LLM_TRANSPORT_RETRIES", raising=False)
    config = provider.get_provider_config(
        {
            "ASO_LLM_PROVIDER": route,
            "OPENROUTER_API_KEY": "dummy",
            "OPENROUTER_ONLY_PROVIDERS": "provider/test",
            "OPENROUTER_PROVIDER_ORDER": "provider/test",
            "ANTHROPIC_API_KEY": "dummy",
        }
    )
    if scenario == "explicit":
        config = replace(config, max_retries=3)
    if scenario == "off":
        monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "0")
    if scenario == "other_error":
        status = 503
    if scenario == "credit":
        status = 402
    sent = []
    ready, denied, peer_closed = Event(), Event(), Event()
    plan = tmp_path / "rates.json"
    rate = {
        "maximum_input_tokens": 4000,
        "maximum_output_tokens": 3000,
        "input_per_million": 1,
        "output_per_million": 2,
    }
    # A request holds $0.01. With the smaller plan, four unconfirmed attempts
    # plus the accepted sibling leave too little for one more reservation.
    plan.write_text(
        json.dumps(
            {
                "maximum_usd": 0.05 if scenario == "closed_budget" else 0.06,
                "rates": {route + "/" + config.resolve_model(PAYLOAD["model"]): rate},
            }
        )
    )
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(plan))

    def content(request):
        if route == "anthropic":
            return request["messages"][0]["content"][0]["text"]
        return request["input"]

    def dispatch(**kwargs):
        if content(kwargs) == "sibling":
            ready.set()
            assert denied.wait(3)
            # This reply arrives after the route cooldown, as in a long provider turn.
            peer_closed.wait(0.06)
            peer_closed.set()
        else:
            sent.append(kwargs)
            if len(sent) <= 4 or scenario == "still_busy":
                if len(sent) == 4 or scenario in {"no_retry", "credit", "off"}:
                    denied.set()
                body = {"code": str(status), "message": "busy"}
                response = httpx.Response(
                    status,
                    request=httpx.Request("POST", "https://service.invalid"),
                    json={"error": body},
                    headers={"x-should-retry": "false"} if scenario == "no_retry" else {},
                )
                raise APIStatusError("busy", response=response, body=body)
            assert peer_closed.is_set()
        return {
            "id": "done",
            "status": "completed",
            "output": [],
            "usage": {"input_tokens": 3, "output_tokens": 1},
        }

    monkeypatch.setattr(
        provider, "_get_client", lambda *_: SimpleNamespace(responses=SimpleNamespace(create=dispatch))
    )
    monkeypatch.setattr(
        anthropic_messages, "send_messages", lambda _, payload, *args, **kwargs: dispatch(**payload)
    )
    with ThreadPoolExecutor(max_workers=1) as worker:
        sibling = replace(config, api_key="different") if scenario == "wrong_key" else config
        done = worker.submit(provider.create_response, {**PAYLOAD, "input": "sibling"}, sibling)
        if not ready.wait(2):
            done.result(timeout=1)
            pytest.fail("The peer did not reach the mock provider")
        with evaluation_trace({}) as trace:
            if scenario == "available":
                assert provider.create_response(PAYLOAD, config)["id"] == "done"
            else:
                with pytest.raises(ProviderInterruption) as exc:
                    provider.create_response(PAYLOAD, config)
                if scenario == "closed_budget":
                    assert exc.value.reason == "spending_limit"
        assert done.result()["id"] == "done"
    expected = (
        5
        if scenario in {"available", "still_busy"}
        else 1
        if scenario in {"credit", "off", "no_retry"}
        else 4
    )
    assert len(sent) == len(trace.calls) == expected
    with closing(sqlite3.connect(plan.with_suffix(".json.sqlite3"))) as db:
        entries, settled, held = db.execute(
            "SELECT COUNT(*),SUM(settled),SUM(accounted_nusd) FROM calls"
        ).fetchone()
    assert entries == expected + 1
    assert settled == 1 + (scenario == "available")
    assert held == (entries - settled) * 10_000_000 + settled * 5_000
    assert [content(c) for c in sent] == [PAYLOAD["input"]] * expected
    assert len({c["max_tokens" if route == "anthropic" else "max_output_tokens"] for c in sent}) == 1
    if expected == 5 or scenario == "closed_budget":
        assert trace.calls[3]["transport_details"]["recovery"] == "peer_answer"
        assert trace.calls[3]["status"] == "transport_retry"


def test_exhausted_peers_cannot_keep_each_other_waiting():
    from aso_agents.provider_progress import concurrent_turn, _lanes

    gate = Barrier(4, timeout=2)

    def paused():
        with concurrent_turn("all_busy") as lane:
            gate.wait()
            if not lane.recovery(0.01, 4, capacity_only=False):
                raise ProviderInterruption("transport", "no reply")

    with ThreadPoolExecutor(max_workers=4) as pool:
        workers = [pool.submit(paused) for _ in range(4)]
        for worker in workers:
            with pytest.raises(ProviderInterruption):
                worker.result(timeout=1)
    assert "all_busy" not in _lanes


def test_no_extra_attempt_after_account_stop_or_wait_limit():
    from aso_agents.provider_progress import concurrent_turn

    with concurrent_turn("limited") as pending:
        with concurrent_turn("limited"):
            with pytest.raises(ProviderInterruption):
                with concurrent_turn("limited"):
                    raise ProviderInterruption("spending_limit", "stop")
        assert pending.blocked
        assert not pending.recovery(0, 0.1, capacity_only=False)
    with concurrent_turn("limited") as fresh:
        assert not fresh.blocked
        assert not fresh.recovery(100, 1, capacity_only=False)


@pytest.mark.parametrize("route", ["openrouter", "anthropic"])
@pytest.mark.parametrize(
    "mode", ["recovered", "busy", "explicit", "insufficient_wait", "mixed", "retry_forbidden"]
)
def test_serial_recovery_requires_positive_evidence_of_provider_capacity_pressure(
    monkeypatch, tmp_path, route, mode
):
    from aso_agents import anthropic_messages

    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path))
    monkeypatch.setenv("ASO_LLM_RETRY_BASE_SECONDS", "0.003")
    monkeypatch.setenv("ASO_LLM_RETRY_BUDGET_SECONDS", "0.035" if mode == "insufficient_wait" else "2")
    monkeypatch.delenv("ASO_LLM_TRANSPORT_RETRIES", raising=False)
    if mode == "explicit":
        monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "3")
    cfg = provider.get_provider_config(
        {
            "ASO_LLM_PROVIDER": route,
            "OPENROUTER_API_KEY": "dummy",
            "OPENROUTER_ONLY_PROVIDERS": "test/us",
            "ANTHROPIC_API_KEY": "dummy",
        }
    )
    attempts = []

    def send(**kwargs):
        attempts.append((monotonic(), kwargs))
        if len(attempts) == 5 and mode == "recovered":
            return {
                "id": "accepted",
                "output": [],
                "status": "completed",
                "usage": {"input_tokens": 3, "output_tokens": 2},
            }
        status = 429 if route == "openrouter" else 529
        body = (
            {"code": 429, "metadata": {"limit_source": "upstream_provider_shared_pool"}}
            if route == "openrouter"
            else {"type": "overloaded_error", "message": "busy"}
        )
        if mode == "mixed" and len(attempts) == 2:
            status, body = 503, {"code": "server_error"}
        no = mode == "retry_forbidden" and len(attempts) == 4
        response = httpx.Response(
            status,
            request=httpx.Request("POST", "https://service.invalid"),
            json={"error": body},
            headers={"x-should-retry": "false"} if no else {},
        )
        raise APIStatusError("busy", response=response, body=body)

    monkeypatch.setattr(
        provider, "_get_client", lambda *_: SimpleNamespace(responses=SimpleNamespace(create=send))
    )
    monkeypatch.setattr(
        anthropic_messages, "send_messages", lambda _, payload, *args, **kw: send(**payload)
    )
    with evaluation_trace({}) as trace:
        if mode == "recovered":
            assert provider.create_response(PAYLOAD, cfg)["id"] == "accepted"
        else:
            with pytest.raises(ProviderInterruption):
                provider.create_response(PAYLOAD, cfg)
    recover = mode in ("recovered", "busy")
    assert len(trace.calls) == len(attempts) == (5 if recover else 4)
    if recover:
        assert trace.calls[3]["transport_details"]["recovery"] == "provider_capacity"
        assert attempts[4][0] - attempts[3][0] >= 0.024
        assert trace.calls[-1]["status"] == ("completed" if mode == "recovered" else "interrupted")
        assert attempts[3][1].get("input") == attempts[4][1].get("input")
        assert attempts[3][1].get("messages") == attempts[4][1].get("messages")
        assert attempts[3][1]["model"] == attempts[4][1]["model"]
    else:
        assert not trace.calls[3]["transport_details"].get("recovery")
