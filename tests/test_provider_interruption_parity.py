"""Exercise direct Messages and OpenRouter Responses at the shared retry boundary."""
import json
import sqlite3
from contextlib import closing

from anthropic import Anthropic
import httpx
import pytest

from aso_agents import llm_provider as provider
from aso_agents.gui.config import Settings, configuration_preview, environment_for
from aso_agents.model_defaults import DEFAULT_ANTHROPIC_MODEL
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.telemetry import evaluation_trace


PAYLOAD = {"model": "modal-default", "input": "test only", "instructions": "Respond briefly.",
           "max_output_tokens": 900, "reasoning": {"effort": "high"}}


def message(stop="end_turn", content=None):
    return {"id": "msg_fake", "type": "message", "role": "assistant", "model": DEFAULT_ANTHROPIC_MODEL,
            "content": content or [{"type": "text", "text": "complete"}],
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 50, "output_tokens": 7}}


@pytest.fixture
def direct(monkeypatch, tmp_path):
    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path))
    monkeypatch.setenv("ASO_LLM_RETRY_BASE_SECONDS", "0.001")
    monkeypatch.delenv("ASO_LLM_TRANSPORT_RETRIES", raising=False)
    config = provider.get_provider_config({
        "ASO_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "test-key",
        "ANTHROPIC_WORKSPACE_ID": "test-workspace", "ANTHROPIC_MODEL": DEFAULT_ANTHROPIC_MODEL,
        "OPENROUTER_API_KEY": "unused", "OPENROUTER_MODEL": "unused", "OPENROUTER_MAX_RETRIES": "0",
    })
    answers, calls = [], []
    def dispatch(request):
        assert request.url.path == "/v1/messages"
        assert "authorization" not in request.headers
        assert request.headers["x-api-key"] == "test-key"
        assert request.headers["anthropic-workspace-id"] == "test-workspace"
        calls.append(json.loads(request.content))
        status, body, *headers = answers.pop(0)
        if isinstance(body, bytes):
            assert calls[-1]["stream"] is True
            return httpx.Response(status, content=body,
                                  headers={"content-type": "text/event-stream", **(headers[0] if headers else {})})
        return httpx.Response(status, json=body)

    sdk = Anthropic(api_key=config.api_key, base_url="https://service.invalid",
                    default_headers=config.default_headers, max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(dispatch)))
    def client_for(value):
        assert value.max_retries == 0
        return sdk

    monkeypatch.setattr(provider, "_get_client", client_for)
    yield config, answers, calls
    sdk.close()


def message_events(cut=None, *, error=None, stop="end_turn", text="complete"):
    initial = {**message(None), "content": [], "usage": {"input_tokens": 50, "output_tokens": 0}}
    block = {"type": "text", "text": ""}
    delta = {"type": "text_delta", "text": text}
    if stop == "tool_use":
        block = {"type": "tool_use", "id": "tool_a", "name": "calculate", "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps({"arg": text})}
    events = [
        {"type": "message_start", "message": initial},
        {"type": "content_block_start", "index": 0, "content_block": block},
        {"type": "content_block_delta", "index": 0, "delta": delta},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
         "usage": {"output_tokens": 7}},
        {"type": "message_stop"},
    ][:cut]
    if error:
        events.append({"type": "error", "error": {"type": error, "message": "private-error"}})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


@pytest.fixture
def streaming(direct, monkeypatch):
    monkeypatch.setattr("aso_agents.anthropic_messages._model_output_limit", lambda *_: 100_000)
    return (*direct, {**PAYLOAD, "max_output_tokens": 90_000})


@pytest.mark.parametrize(("cut", "code"), [
    (0, None), (3, None), (5, None), (3, "api_error"), (3, "overloaded_error"), (3, "rate_limit_error"),
])
def test_interrupted_claude_stream_recovers_only_the_finished_message(streaming, cut, code):
    config, answers, calls, payload = streaming
    answers.extend([(200, message_events(cut, error=code, text="private-answer")), (200, message_events())])
    with evaluation_trace({}) as trace:
        reply = provider.create_response(payload, config)
    assert [row["status"] for row in trace.calls] == ["transport_retry", "completed"]
    assert len(calls) == 2 and calls[0] == calls[1] and calls[1]["max_tokens"] == 90_000
    assert reply["output"][0]["content"][0]["text"] == "complete"
    assert "private" not in json.dumps([reply, reply.replay_item, trace.snapshot()])


@pytest.mark.parametrize("stop", ["end_turn", "tool_use"])
def test_unfinished_stream_never_delivers_a_tool_or_completed_decision(streaming, stop):
    config, answers, calls, payload = streaming
    answers.extend([(200, message_events(5, stop=stop, text="private-answer"))] * 4)
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        provider.create_response(payload, config)
    assert len(calls) == 4 and caught.value.reason == "transport"
    assert [row["status"] for row in trace.calls] == ["transport_retry"] * 3 + ["interrupted"]
    assert "private" not in json.dumps(trace.snapshot()) + str(caught.value)


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings:UserWarning")
def test_claude_invalid_tool_input_never_executes_an_implicit_default(direct, monkeypatch):
    from agents import Agent, Runner, function_tool

    config, answers, calls = direct
    monkeypatch.setattr(provider, "get_provider_config", lambda: config)
    executed = []

    @function_tool
    def save(value: int = 7):
        executed.append(value)
        return "stored"

    def tool(value, ident):
        return (200, message("tool_use", [{"type": "tool_use", "name": "save", "input": value, "id": ident}]))

    answers.extend([tool([], "bad"), tool({}, "corrected"), (200, message())])
    result = Runner._run_sync(Agent("test", "Save.", tools=[save]), input="Save.")
    assert result.final_output == "complete"
    assert executed == [7]
    rejection = calls[1]["messages"][-1]["content"][0]
    assert rejection["tool_use_id"] == "bad"
    assert json.loads(rejection["content"])["error"] == "invalid_tool_arguments"


def test_finished_claude_stream_preserves_tool_arguments(streaming):
    config, answers, calls, payload = streaming
    answers.append((200, message_events(stop="tool_use")))
    result = provider.create_response(payload, config)
    assert result["output"] == [{"type": "function_call", "call_id": "tool_a", "name": "calculate",
                                 "arguments": json.dumps({"arg": "complete"})}]
    assert len(calls) == 1


def test_unconfirmed_stream_keeps_the_full_reservation(streaming, tmp_path, monkeypatch):
    config, answers, calls, payload = streaming
    plan = tmp_path / "plan.json"
    rate = {"maximum_input_tokens": 10_000, "maximum_output_tokens": 90_000,
            "input_per_million": 1, "output_per_million": 1}
    plan.write_text(json.dumps({"maximum_usd": 0.10, "rates": {"anthropic/" + DEFAULT_ANTHROPIC_MODEL: rate}}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(plan))
    answers.append((200, message_events(5)))
    with pytest.raises(ProviderInterruption) as caught:
        provider.create_response(payload, config)
    assert caught.value.reason == "spending_limit" and caught.value.pause_batch
    with closing(sqlite3.connect(str(plan) + ".sqlite3")) as db:
        assert db.execute("SELECT settled, accounted_nusd FROM calls").fetchall() == [(0, 100_000_000)]
    assert len(calls) == 1


@pytest.mark.parametrize(("code", "headers"), [
    ("invalid_request_error", {}), ("api_error", {"x-should-retry": "false"}),
])
def test_claude_stream_rejection_is_not_transient(streaming, code, headers):
    config, answers, calls, payload = streaming
    answers.append((200, message_events(3, error=code, text="private-answer"), headers))
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        provider.create_response(payload, config)
    assert len(calls) == 1 and caught.value.reason == "provider_rejection"
    assert [row["status"] for row in trace.calls] == ["interrupted"]
    assert "private" not in json.dumps(trace.snapshot()) + str(caught.value)


def test_finished_claude_stream_refusal_is_a_real_outcome(streaming):
    config, answers, calls, payload = streaming
    answers.append((200, message_events(stop="refusal")))
    with pytest.raises(provider.ProviderRefusalError):
        provider.create_response(payload, config)
    assert len(calls) == 1


@pytest.mark.parametrize(("input_effort", "prepared_effort"), [
    ("high", "high"), ("minimal", "low"), ("xhigh", "high"), ("none", None),
])
def test_direct_telemetry_matches_prepared_effort(direct, input_effort, prepared_effort):
    config, answers, calls = direct
    answers.append((200, message()))
    with evaluation_trace({}) as trace:
        provider.create_response({**PAYLOAD, "reasoning": {"effort": input_effort}}, config)
    assert trace.calls[0].get("requested_reasoning_effort") == prepared_effort
    assert trace.summary()["requested_reasoning_efforts"] == ([prepared_effort] if prepared_effort else [])
    assert "output_config" not in trace.calls[0]


@pytest.mark.parametrize("reason", ["max_tokens", "model_context_window_exceeded"])
def test_truncation_pays_once_per_attempt_without_replaying_partial_tool(direct, reason):
    config, answers, calls = direct
    partial = [{"type": "tool_use", "id": "partial", "name": "save", "input": {"private": "test"}}]
    answers.extend([(200, message(reason, partial)), (200, message())])
    with evaluation_trace({}) as trace:
        response = provider.create_response(PAYLOAD, config)
    assert response["status"] == "completed"
    assert len(calls) == 2 and calls[1]["messages"] == calls[0]["messages"]
    assert calls[0]["system"] in calls[1]["system"] and "partial" not in json.dumps(calls[1])
    assert calls[1]["output_config"] == calls[0]["output_config"] == {"effort": "high"}
    assert [r["requested_max_output_tokens"] for r in trace.calls] == [900, 900]
    assert [r["dispatched_max_output_tokens"] for r in trace.calls] == [900, 900]
    assert [r["usage"]["output_tokens"] for r in trace.calls] == [7, 7]
    assert "test-key" not in json.dumps(trace.snapshot())


def test_catalog_adjustment_is_logged_for_each_claude_dispatch(direct, tmp_path, monkeypatch):
    config, answers, calls = direct
    path = tmp_path / "calls.jsonl"
    monkeypatch.setenv("ASO_EVAL_LIVE_EVENTS", str(path))
    monkeypatch.setattr("aso_agents.anthropic_messages._model_output_limit", lambda client, model: 6000)
    answers.extend([(529, {"type": "error", "error": {"type": "overloaded_error", "message": "private"}}),
                    (200, message())])
    with evaluation_trace({}) as trace:
        provider.create_response({**PAYLOAD, "max_output_tokens": 500_000}, config)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    terminal = [r for r in records if r["status"] != "started"]
    assert len(terminal) == len(trace.calls) == len(calls) == 2
    assert [r["max_tokens"] for r in calls] == [6000, 6000]
    for record in terminal + trace.calls:
        assert record["requested_max_output_tokens"] == 500_000
        assert record["dispatched_max_output_tokens"] == 6000
    assert "private" not in path.read_text() and "test-key" not in path.read_text()


@pytest.mark.parametrize("status", [429, 500, 529])
def test_transient_fault_retries_without_changing_provider_or_inputs(direct, status):
    config, answers, calls = direct
    answers.extend([(status, {"type": "error", "error": {"type": "overloaded_error", "message": "private"}}),
                    (200, message())])
    with evaluation_trace({}) as trace:
        assert provider.create_response(PAYLOAD, config)["status"] == "completed"
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "private" not in json.dumps(trace.snapshot())


@pytest.mark.parametrize("status", [400, 401, 403])
def test_configuration_problem_pauses_without_retry_or_echo(direct, status):
    config, answers, calls = direct
    answers.append((status, {"type": "error", "error": {"type": "invalid_request_error", "message": "private"}}))
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        provider.create_response(PAYLOAD, config)
    assert len(calls) == 1 and trace.calls[0]["status"] == "interrupted"
    assert "private" not in str(caught.value) + json.dumps(trace.snapshot())


def test_repeated_truncation_leaves_a_pending_result(direct):
    config, answers, calls = direct
    answers.extend([(200, message("max_tokens"))] * 2)
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        provider.create_response(PAYLOAD, config)
    assert len(calls) == 2 and caught.value.reason == "max_output_tokens"
    assert [row["status"] for row in trace.calls] == ["length_retry", "interrupted"]


def test_refusal_is_a_real_outcome(direct):
    config, answers, calls = direct
    answers.append((200, message("refusal")))
    with pytest.raises(provider.ProviderRefusalError) as exc:
        provider.create_response(PAYLOAD, config)
    assert len(calls) == 1 and exc.value.receipt["status"] == "refused"
    assert exc.value.receipt["usage"]["output_tokens"] == 7


def test_gui_uses_provider_specific_settings_and_preserves_other_provider_defaults():
    both = {"OPENROUTER_API_KEY": "unused-key", "ANTHROPIC_API_KEY": "direct-key",
            "OPENROUTER_MAX_RETRIES": "0", "OPENROUTER_MODEL": "vendor/other"}
    choice = Settings("anthropic", "", "claude-pinned", timeout_seconds=120, max_retries=2)
    env = environment_for(choice, base=both)
    assert env["ANTHROPIC_MODEL"] == "claude-pinned" and env["OPENROUTER_MODEL"] == "vendor/other"
    view = configuration_preview(choice, base=both)
    assert view["Provider"] == "anthropic" and view["SDK retries"] == 0
    assert view["Network timeout (seconds)"] == 120 and view["Transport retries"] == "2"
    assert "direct-key" not in json.dumps(view) and "unused-key" not in json.dumps(view)


@pytest.mark.parametrize("text, blocked", [
    ("Your credit balance is too low to access the Anthropic API. private", True),
    ("Bad content field. private", False),
])
def test_only_explicit_account_rejection_pauses_future_trials(direct, text, blocked):
    config, answers, calls = direct
    answers.append((400, {"type": "error", "error": {"type": "invalid_request_error", "message": text}}))
    with pytest.raises(ProviderInterruption) as caught:
        provider.create_response(PAYLOAD, config)
    assert len(calls) == 1 and "private" not in str(caught.value)
    assert caught.value.pause_batch is blocked


def test_failed_worker_cancels_queued_work_and_checks_already_completed_siblings():
    from concurrent.futures import Future
    from aso_agents.provider_recovery import guard_provider_workers
    queued, done, malformed, blocked = (Future() for _ in range(4))
    done.set_result('kept')
    malformed.set_exception(ValueError('invalid response'))
    blocked.set_exception(ProviderInterruption('spending_limit', 'Paused'))
    pending = {}
    with pytest.raises(ProviderInterruption) as caught, guard_provider_workers(pending):
        pending.update({f: n for n, f in enumerate([queued, done, malformed, blocked])})
        pending.pop(malformed)
        malformed.result()
    assert caught.value is blocked.exception()
    assert done.result() == 'kept' and queued.cancelled()


def test_review_worker_guard_preserves_original_error_and_keyboard_interrupt():
    from concurrent.futures import Future
    from aso_agents.provider_recovery import guard_provider_workers
    ordinary = ValueError('malformed reply')
    with pytest.raises(ValueError) as caught, guard_provider_workers([]):
        raise ordinary
    assert caught.value is ordinary
    cancelled = Future()
    cancelled.set_exception(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt), guard_provider_workers([cancelled]):
        raise ProviderInterruption('spending_limit', 'Paused')


def test_account_stop_survives_concurrent_errors_and_host_serialization(tmp_path, monkeypatch):
    from aso_agents import agentic_runner
    from aso_agents.provider_recovery import interruptible_turn, propagate_worker_interruptions

    blocked = ProviderInterruption("provider_rejection", "Check credits", pause_batch=True)
    interrupted = ProviderInterruption("transport", "Unavailable")
    monkeypatch.setattr(agentic_runner, "_infer_status_from_state", lambda path: {"status": "in_progress"})
    second_block = ProviderInterruption("spending_limit", "Budget")
    for errors in ([blocked, interrupted], [interrupted, blocked], [interrupted, blocked, second_block]):
        with pytest.raises(ProviderInterruption) as caught, interruptible_turn():
            propagate_worker_interruptions(errors)
        payload = agentic_runner._provider_pause(tmp_path / "run_state.json", caught.value)
        assert payload["status"] == "interrupted"
        assert payload["interruption"]["pause_batch"] is True
        assert payload["interruption"]["reason"] == "provider_rejection"
    with pytest.raises(KeyboardInterrupt):
        propagate_worker_interruptions([blocked, KeyboardInterrupt()])


@pytest.mark.parametrize("vendor", ["openrouter", "anthropic"])
def test_new_request_respects_another_workers_cooldown_before_reserving_funds(
    vendor, direct, monkeypatch,
):
    """A healthy route permits concurrent calls. A cooling route queues new calls too."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    config, answers, calls = direct
    if vendor == "openrouter":
        config = provider.get_provider_config({
            "OPENROUTER_API_KEY": "test-only", "ASO_LLM_PROVIDER": "openrouter",
            "OPENROUTER_ONLY_PROVIDERS": "fake/us", "OPENROUTER_PROVIDER_ORDER": "fake/us",
        })
        monkeypatch.setattr(provider, "_get_client", lambda *_: SimpleNamespace(
            responses=SimpleNamespace(create=lambda **kwargs: {"status": "completed", "output": []})))
    else:
        answers.extend([(200, message()), (200, message())])
    route = "llm_transport_" + ("fake_us" if vendor == "openrouter" else "anthropic")
    steps = []

    @contextmanager
    def admission(name):
        steps.append(("enter", name))
        yield
        steps.append(("release", name))

    @contextmanager
    def claim(*_):
        steps.append(("reserve", vendor))
        yield None

    monkeypatch.delenv("ASO_LLM_CALL_RESOURCE", raising=False)
    monkeypatch.setattr(provider, "acquire_resource", admission)
    monkeypatch.setattr(provider, "generation_budget", claim)
    monkeypatch.setattr(provider, "resource_cooldown_seconds", lambda key: 10 if key == route else 0)
    provider.create_response(PAYLOAD, config)
    assert steps == [("enter", route), ("reserve", vendor), ("release", route)]
    steps.clear()
    monkeypatch.setattr(provider, "resource_cooldown_seconds", lambda key: 0)
    provider.create_response(PAYLOAD, config)
    assert steps == [("reserve", vendor)]


@pytest.mark.parametrize("failure", ["anthropic", "router_http", "router_body"])
def test_exhausted_rate_limit_still_publishes_the_final_pause(failure, direct, monkeypatch):
    """A new worker must see the final rate limit even if this caller cannot retry."""
    from types import SimpleNamespace
    from openai import RateLimitError

    config, answers, calls = direct
    monkeypatch.delenv("ASO_LLM_CALL_RESOURCE", raising=False)
    if failure == "anthropic":
        answers.extend([(429, {"type": "error", "error": {"type": "rate_limit_error", "message": "busy"}})] * 5)
    else:
        config = provider.get_provider_config({
            "OPENROUTER_API_KEY": "test-only", "ASO_LLM_PROVIDER": "openrouter",
            "OPENROUTER_ONLY_PROVIDERS": "fake/us", "OPENROUTER_PROVIDER_ORDER": "fake/us",
        })

        def create(**kwargs):
            calls.append(kwargs)
            error = {"code": "rate_limit_exceeded", "message": "busy"}
            if failure == "router_body":
                return {"status": "failed", "error": error, "output": []}
            response = httpx.Response(429, json={"error": error},
                                      request=httpx.Request("POST", "https://service.invalid"))
            raise RateLimitError("busy", response=response, body=error)

        monkeypatch.setattr(provider, "_get_client", lambda *_: SimpleNamespace(
            responses=SimpleNamespace(create=create)))
    pauses = []
    monkeypatch.setattr(provider, "defer_resource", lambda name, delay: pauses.append((name, delay)))
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption):
        provider.create_response(PAYLOAD, config)
    assert len(calls) == 4
    assert len(pauses) == len(calls)
    assert len(set(name for name, _ in pauses)) == 1
    assert not trace.calls[-1]["transport_details"]["will_retry"]
    assert trace.calls[-1]["transport_details"]["cooldown_seconds"] == round(pauses[-1][1], 3)


@pytest.mark.parametrize("status,reason,delay,expected", [
    (429, None, 5, True),
    (529, None, 5, True),
    (200, "overloaded_error", 5, True),
    (200, "rate_limit_error", 5, True),
    (None, "rate_limit_exceeded", 5, True),
    (None, "provider_overloaded", 5, True),
    (400, "invalid_prompt", 5, False),
    (None, "server_error", 5, False),
    (429, "rate_limit_exceeded", 10000, False),
])
def test_final_pause_is_bounded_and_only_for_shared_provider_pressure(status, reason, delay, expected):
    policy = provider.TransportRetryPolicy(retries=3, budget_seconds=600)
    assert policy.final_provider_pause(delay, status, reason) is expected
