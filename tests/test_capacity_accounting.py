"""Exercise real SDK exception handling offline with a budget for one generation."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import httpx
import pytest
from anthropic import Anthropic
from openai import OpenAI

from aso_agents import llm_provider as provider
from aso_agents.evaluation_cost import reserve
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.telemetry import evaluation_trace
from test_provider_interruption_parity import PAYLOAD, message


def busy(route, model, number):
    if route == "anthropic":
        uid = f"req_ExampleRequest{number}"
        return 529, {
            "type": "error", "request_id": uid,
            "error": {"type": "overloaded_error", "message": "private text"},
        }, {"request-id": uid}
    uid = f"gen-1512345678-example{number}"
    return 429, {
        "user_id": "example",
        "error": {"code": 429, "message": "private text", "metadata": {
            "provider_name": "Sample", "provider_error_code": "no_capacity",
            "limit_source": "upstream_provider_shared_pool", "is_byok": False,
        }},
        "openrouter_metadata": {
            "requested": model, "strategy": "direct", "attempt": 1, "is_byok": False,
            "endpoints": {"available": [{"provider": "Sample", "model": model, "selected": False}]},
        },
    }, {"x-generation-id": uid}


def invoke(route, tmp_path, monkeypatch, *, count=1, change=None, proxy=False, payload=PAYLOAD):
    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.setenv("ASO_LLM_RETRY_BASE_SECONDS", "0.001")
    monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "2")
    env = {
        "ASO_LLM_PROVIDER": route, "OPENROUTER_API_KEY": "dummy", "ANTHROPIC_API_KEY": "dummy",
        "OPENROUTER_ONLY_PROVIDERS": "sample", "OPENROUTER_PROVIDER_ORDER": "sample",
    }
    if proxy:
        env[route.upper() + "_BASE_URL"] = "https://gateway.invalid"
    config = provider.get_provider_config(env)
    model = config.resolve_model(payload["model"])
    plan = tmp_path / "one.json"
    rate = {"maximum_input_tokens": 4000, "maximum_output_tokens": 3000,
            "input_per_million": 1, "output_per_million": 2}
    plan.write_text(json.dumps({"maximum_usd": .01, "rates": {route + "/" + model: rate}}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(plan))
    requests = []

    def dispatch(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": {"endpoints": []}})
        requests.append(json.loads(request.content))
        if len(requests) <= count:
            status, body, headers = busy(route, model, len(requests))
            if change:
                change(body, headers)
            return httpx.Response(status, json=body, headers=headers)
        return httpx.Response(200, json=message() if route == "anthropic" else {
            "id": "gen-response", "status": "completed", "output": [], "object": "response",
            "usage": {"input_tokens": 50, "output_tokens": 7, "total_tokens": 57},
        })

    sdk = Anthropic if route == "anthropic" else OpenAI
    with sdk(api_key="dummy", max_retries=0, base_url=config.base_url,
             http_client=httpx.Client(transport=httpx.MockTransport(dispatch))) as client:
        monkeypatch.setattr(provider, "_get_client", lambda _: client)
        with evaluation_trace({}) as trace:
            try:
                outcome = provider.create_response(payload, config)["status"]
            except ProviderInterruption as exc:
                outcome = exc.reason
    ledger = plan.with_suffix(".json.sqlite3")
    assert b"private text" not in ledger.read_bytes()
    assert "private text" not in json.dumps(trace.snapshot())
    with closing(sqlite3.connect(ledger)) as db:
        rows = db.execute("SELECT settled, reserved_nusd, accounted_nusd FROM calls ORDER BY id").fetchall()
    return outcome, rows, requests, trace.calls, ledger


@pytest.mark.parametrize("route", ["openrouter", "anthropic"])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_capacity_refusal_preserves_the_budget_and_retry_bound(tmp_path, monkeypatch, route, count):
    tool = {"type": "function", "name": "check", "parameters": {"type": "object", "properties": {}}}
    outcome, rows, requests, calls, ledger = invoke(
        route, tmp_path, monkeypatch, count=count, payload={**PAYLOAD, "tools": [tool]})
    assert len(requests) == len(rows) == len(calls) == min(count + 1, 3)
    for request in requests:
        assert request.get("max_tokens", request.get("max_output_tokens")) == 900
    if count < 3:
        assert outcome == "completed" and rows[-1] == (1, 10_000_000, 64_000)
    else:
        assert outcome == "transport"
    assert rows[:count] == [(0, 10_000_000, 0)] * count
    with closing(sqlite3.connect(ledger)) as db:
        refusals = db.execute("SELECT id, status, id_sha256 FROM capacity_refusals ORDER BY id").fetchall()
    for i in range(count):
        status, _, headers = busy(route, "", i + 1)
        digest = sha256(next(iter(headers.values())).encode()).hexdigest()
        assert refusals[i] == (i + 1, status, digest)
        assert calls[i]["transport_details"]["reservation"] == "capacity_refused"


@pytest.mark.parametrize("route", ["openrouter", "anthropic"])
@pytest.mark.parametrize("case", ["proxy", "charged", "identity", "generic", "progress", "wrong_id"])
def test_uncertain_failure_keeps_full_hold(tmp_path, monkeypatch, route, case):
    def change(body, headers):
        if case == "identity":
            headers.clear()
        elif case == "charged":
            body["usage"] = {"output_tokens": 1}
        elif case == "progress":
            body["output"] = [{"type": "message"}]
        elif case == "generic":
            if route == "anthropic":
                body["error"]["type"] = "api_error"
            else:
                del body["error"]["metadata"]
        elif case == "wrong_id":
            headers.update({next(iter(headers)): "unrelated"})
    outcome, rows, requests, _, _ = invoke(route, tmp_path, monkeypatch, proxy=case == "proxy", change=change)
    assert outcome == "spending_limit" and len(requests) == 1 and rows == [(0, 10_000_000, 10_000_000)]


@pytest.mark.parametrize("case", ["fallback", "byok", "selected", "pipeline", "file", "plugin", "service",
                                      "metadata_cost", "attempts", "missing_route", "other_model", "ambiguous"])
def test_possible_router_side_charges_keep_full_hold(tmp_path, monkeypatch, case):
    def change(body, _):
        router = body["openrouter_metadata"]
        if case == "metadata_cost":
            body["error"]["metadata"]["cost"] = 1
        if case == "attempts":
            router["attempts"] = [{"status": "failed"}]
        if case == "missing_route":
            router.pop("endpoints")
        if case == "other_model":
            router["requested"] = "other"
        if case == "ambiguous":
            router["endpoints"]["available"].append({"provider": "other", "selected": False})
        if case == "selected":
            router["endpoints"]["available"][0]["selected"] = True
        if case == "fallback":
            router["attempt"] = 2
        if case == "byok":
            body["error"]["metadata"]["is_byok"] = True
        if case == "pipeline":
            router["pipeline"] = [{"name": "web search"}]
    payload = dict(PAYLOAD)
    if case == "file":
        payload["input"] = [{"role": "user", "content": [{"type": "input_file", "file_id": "example"}]}]
    if case == "plugin":
        payload["extra_body"] = {"plugins": [{"id": "web"}]}
    if case == "service":
        payload["tools"] = [{"type": "web_search_preview"}]
    outcome, rows, requests, _, _ = invoke("openrouter", tmp_path, monkeypatch, change=change, payload=payload)
    assert outcome == "spending_limit" and len(requests) == 1 and rows == [(0, 10_000_000, 10_000_000)]


@pytest.mark.parametrize("route", ["openrouter", "anthropic"])
def test_one_decline_cannot_release_two_holds(tmp_path, monkeypatch, route):
    def repeated_id(body, headers):
        if route == "anthropic":
            headers["request-id"] = body["request_id"] = "req_Repeat"
        else:
            headers["x-generation-id"] = "gen-1512345678-repeat"
    outcome, rows, requests, _, _ = invoke(route, tmp_path, monkeypatch, count=2, change=repeated_id)
    assert outcome == "spending_limit" and len(requests) == 2
    assert rows == [(0, 10_000_000, 0), (0, 10_000_000, 10_000_000)]


def test_rejected_and_settled_calls_cannot_overwrite_each_other(tmp_path, monkeypatch):
    outcome, _, _, _, ledger = invoke("anthropic", tmp_path, monkeypatch)
    assert outcome == "completed"
    # Admit a second dispatch only when its whole bound still fits.
    from aso_agents.evaluation_cost import Hold
    previous = Hold(ledger, 1, {"input_per_million": 1, "output_per_million": 2})
    previous.settle({"id": "other", "usage": {"input_tokens": 30, "output_tokens": 5}})
    assert not Hold(ledger, 2, {}).record_capacity_refusal(529, "req_Different")
    with closing(sqlite3.connect(ledger)) as db:
        assert db.execute("SELECT settled, accounted_nusd FROM calls ORDER BY id").fetchall() == [
            (0, 0), (1, 64_000)]
        assert db.execute("SELECT COUNT(*) FROM capacity_refusals").fetchone() == (1,)
        route, = db.execute("SELECT route FROM calls WHERE id=2").fetchone()
    with pytest.raises(ProviderInterruption) as blocked:
        reserve(*route.split("/", 1))
    assert blocked.value.reason == "spending_limit"
