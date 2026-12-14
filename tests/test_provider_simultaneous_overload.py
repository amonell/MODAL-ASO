"""A whole group can reach the last provider wait with no successful peer."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import sqlite3
from threading import Barrier, Lock
from time import monotonic
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from aso_agents import anthropic_messages, llm_provider as provider
from aso_agents.provider_progress import concurrent_turn, _lanes
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.telemetry import evaluation_trace
from test_provider_interruption_parity import PAYLOAD


@pytest.mark.parametrize("busy", [True, False])
def test_only_one_request_may_try_capacity_before_success(busy):
    started = Barrier(4, timeout=3)
    modes = []

    def send():
        with concurrent_turn("four") as lane:
            started.wait()
            reason = lane.recovery(0, 2, capacity_only=True)
            modes.append(reason)
            if busy or not reason:
                raise ProviderInterruption("transport", "still waiting")
            return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(send) for _ in range(4)]
        for future in futures:
            if busy:
                with pytest.raises(ProviderInterruption):
                    future.result(timeout=3)
            else:
                assert future.result(timeout=3)
    assert modes[0] == "provider_capacity"
    assert modes[1:] == [None if busy else "peer_answer"] * 3
    assert "four" not in _lanes


@pytest.mark.parametrize("route", ["openrouter", "anthropic"])
@pytest.mark.parametrize(
    "case", ["available", "busy", "explicit", "unconfirmed", "blocked", "mixed", "spent"]
)
def test_correlated_provider_pressure_rejoins_regular_admission(monkeypatch, tmp_path, route, case):
    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path))
    monkeypatch.setenv("ASO_LLM_RETRY_BASE_SECONDS", "0.003")
    monkeypatch.setenv("ASO_LLM_RETRY_BUDGET_SECONDS", "5")
    monkeypatch.delenv("ASO_LLM_CALL_RESOURCE", raising=False)
    monkeypatch.delenv("ASO_LLM_TRANSPORT_RETRIES", raising=False)
    monkeypatch.delenv("ASO_EVAL_BUDGET_FILE", raising=False)
    if case == "explicit":
        monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "3")
    config = provider.get_provider_config(
        {
            "ASO_LLM_PROVIDER": route,
            "OPENROUTER_API_KEY": "dummy",
            "OPENROUTER_ONLY_PROVIDERS": "test/group",
            "ANTHROPIC_API_KEY": "dummy",
        }
    )
    plan = tmp_path / "rates.json"
    if case == "spent":
        # Each rejected generation must retain its original $0.01 hold.
        plan.write_text(
            json.dumps(
                {
                    "maximum_usd": 0.12,
                    "rates": {
                        route
                        + "/"
                        + config.resolve_model(PAYLOAD["model"]): {
                            "maximum_input_tokens": 4000,
                            "maximum_output_tokens": 3000,
                            "input_per_million": 1,
                            "output_per_million": 2,
                        }
                    },
                }
            )
        )
        monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(plan))
    # Synchronize entry into the lane. Explicit settings use serial provider
    # admission, so they must never wait at a barrier inside the provider.
    ready = Barrier(3, timeout=5)
    attempts = defaultdict(list)
    lock = Lock()

    def dispatch(**kwargs):
        label = kwargs["messages"][0]["content"][0]["text"] if route == "anthropic" else kwargs["input"]
        with lock:
            attempts[label].append((monotonic(), kwargs))
            number = len(attempts[label])
        if number == 1 and case != "explicit":
            ready.wait()
        if number == 5 and case == "available":
            return {
                "id": "answer-" + label,
                "output": [],
                "status": "completed",
                "usage": {"input_tokens": 5, "output_tokens": 2},
            }
        if case == "unconfirmed" or (case == "mixed" and label == "second"):
            status = 429
            body = {"type": "rate_limit_error", "message": "busy"}
        elif route == "openrouter":
            status, body = 429, {
                "code": 429,
                "metadata": {"limit_source": "upstream_provider_shared_pool"},
            }
        else:
            status, body = 529, {"type": "overloaded_error", "message": "busy"}
        headers = {"x-should-retry": "false"} if case == "blocked" and number == 4 else {}
        response = httpx.Response(
            status,
            request=httpx.Request("POST", "https://service.invalid"),
            json={"error": body},
            headers=headers,
        )
        raise APIStatusError("busy", response=response, body=body)

    monkeypatch.setattr(
        provider, "_get_client", lambda *_: SimpleNamespace(responses=SimpleNamespace(create=dispatch))
    )
    monkeypatch.setattr(
        anthropic_messages, "send_messages", lambda _, payload, *a, **kw: dispatch(**payload)
    )

    def run(label):
        with evaluation_trace({}) as trace:
            if case == "available":
                assert (
                    provider.create_response({**PAYLOAD, "input": label}, config)["id"]
                    == "answer-" + label
                )
            else:
                with pytest.raises(ProviderInterruption):
                    provider.create_response({**PAYLOAD, "input": label}, config)
            return trace.calls

    with ThreadPoolExecutor(max_workers=3) as pool:
        traces = list(pool.map(run, ["first", "second", "third"]))
    reasons = Counter(
        entry["transport_details"]["recovery"]
        for trace in traces
        for entry in trace
        if (entry.get("transport_details") or {}).get("recovery")
    )
    expected = {"available": [5, 5, 5], "busy": [4, 4, 5]}.get(case, [4, 4, 4])
    assert sorted(map(len, attempts.values())) == sorted(map(len, traces)) == expected
    assert reasons["provider_capacity"] == int(case in {"available", "busy", "spent"})
    assert reasons["peer_answer"] == (2 if case == "available" else 0)
    if case == "spent":
        with closing(sqlite3.connect(plan.with_suffix(".json.sqlite3"))) as db:
            assert db.execute(
                "SELECT COUNT(*), SUM(settled), SUM(accounted_nusd) FROM calls"
            ).fetchone() == (12, 0, 120_000_000)
    for calls in attempts.values():
        assert (
            len(
                {
                    body["max_tokens" if route == "anthropic" else "max_output_tokens"]
                    for _, body in calls
                }
            )
            == 1
        )
        if len(calls) == 5:
            assert calls[-1][0] - calls[3][0] >= 0.020
