"""Replay transport faults without a network or paid completions."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sqlite3
from threading import Event

import httpx
import pytest
from openai import APIError, APIStatusError, OpenAI

from agents import Agent, Runner, function_tool
from aso_agents import llm_provider
from aso_agents.model_defaults import DEFAULT_OPENROUTER_MODEL, RoleOutputLimit
from aso_agents.provider_recovery import ProviderInterruption, interrupt, interruptible_turn
from aso_agents.telemetry import evaluation_trace

DONE = {"status": "completed", "id": "final", "output": [
    {"type": "message", "content": [{"type": "output_text", "text": "OK"}]}]}
LENGTH = {"status": "incomplete", "id": "truncated", "output": [],
          "incomplete_details": {"reason": "max_output_tokens"},
          "usage": {"input_tokens": 900, "output_tokens": 943472, "total_tokens": 944372,
                    "output_tokens_details": {"reasoning_tokens": 943472}}}
SERVER = {"status": "failed", "id": "interrupted", "error": {"code": "server_error"}}
PAYLOAD = {"model": "modal-default", "input": "Original instruction.", "max_output_tokens": RoleOutputLimit(600)}
CATALOG = {"data": {"endpoints": [
    {"tag": "wafer/mxfp4", "max_completion_tokens": 943718, "context_length": 1048576},
    {"tag": "other/us", "max_completion_tokens": 8192, "context_length": 32768},
    {"tag": "unavailable", "max_completion_tokens": None}]}}


class FakeClient:
    def __init__(self):
        self.responses = self
        self.posts = []
        self.answers = []
        self.gets = []

    def get(self, path, **options):
        self.gets.append(path)
        return copy.deepcopy(CATALOG)

    def create(self, **kwargs):
        self.posts.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return copy.deepcopy(answer)


def http_error(status, body=None, **headers):
    data = {"error": body or {"code": status, "message": "private prompt"}}
    res = httpx.Response(status, json=data, headers=headers,
                         request=httpx.Request("POST", "https://example.invalid/v1/responses"))
    return APIStatusError("private SDK message", response=res, body=data["error"])


@pytest.fixture
def client(monkeypatch, tmp_path):
    for key in ("ASO_LLM_TRANSPORT_RETRIES", "OPENROUTER_MODEL", "OPENROUTER_MAX_OUTPUT_TOKENS",
                "OPENROUTER_TIMEOUT_SECONDS", "OPENROUTER_MAX_RETRIES", "ASO_LLM_CALL_RESOURCE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASO_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    monkeypatch.setenv("OPENROUTER_ONLY_PROVIDERS", "wafer/mxfp4")
    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", "wafer/mxfp4")
    monkeypatch.setenv("OPENROUTER_REASONING_EFFORT", "max")
    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path / "locks"))
    monkeypatch.setenv("ASO_LLM_RETRY_BASE_SECONDS", ".001")
    stub = FakeClient()
    monkeypatch.setattr(llm_provider, "_get_client", lambda config: stub)
    llm_provider.reset_provider_runtime_for_tests()
    yield stub
    llm_provider.reset_provider_runtime_for_tests()


def test_budget_waits_without_sending_duplicate_or_small_generations(client, monkeypatch, tmp_path):
    # Room for one maximum request plus several small settled bills.
    path = tmp_path / "budget.json"
    path.write_text(json.dumps({"maximum_usd": 3, "rates": {
        "openrouter/" + DEFAULT_OPENROUTER_MODEL: {
            "maximum_input_tokens": 1048576, "maximum_output_tokens": 943718,
            "input_per_million": 1, "output_per_million": 2}}}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(path))
    started, release = Event(), Event()

    def request(**kwargs):
        client.posts.append(kwargs)
        if len(client.posts) == 1:
            started.set()
            assert release.wait(10)
        return dict(copy.deepcopy(DONE), usage={"input_tokens": 20, "output_tokens": 5})

    monkeypatch.setattr(client, "create", request)
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(llm_provider.create_response, PAYLOAD)
        assert started.wait(10)
        waiting = [pool.submit(llm_provider.create_response, PAYLOAD) for _ in range(2)]
        try:
            for call in waiting:
                with pytest.raises(TimeoutError):
                    call.result(timeout=.2)
            assert len(client.posts) == 1
        finally:
            release.set()
        for call in [first, *waiting]:
            assert call.result(timeout=10)["status"] == "completed"
    assert [p["max_output_tokens"] for p in client.posts] == [943718] * 3
    with sqlite3.connect(str(path) + ".sqlite3") as db:
        assert db.execute("SELECT COUNT(*), SUM(settled), SUM(accounted_nusd) FROM calls").fetchone() == (
            3, 3, 90_000)


def test_route_limit_replaces_only_role_defaults_and_caches_without_prompt(client, monkeypatch):
    client.answers = [DONE] * 7
    for limit in (None, RoleOutputLimit(600), RoleOutputLimit(500000), 600):
        llm_provider.create_response(dict(PAYLOAD, max_output_tokens=limit))
    monkeypatch.setenv("OPENROUTER_ONLY_PROVIDERS", "other")
    monkeypatch.delenv("OPENROUTER_PROVIDER_ORDER")
    llm_provider.create_response(PAYLOAD)
    monkeypatch.setenv("OPENROUTER_MAX_OUTPUT_TOKENS", "2000")
    llm_provider.create_response(PAYLOAD)
    llm_provider.create_response(dict(PAYLOAD, max_output_tokens=1000))
    assert [p["max_output_tokens"] for p in client.posts] == [943718] * 3 + [600, 8192, 2000, 1000]
    assert client.gets == [f"/models/{DEFAULT_OPENROUTER_MODEL}/endpoints"]
    assert PAYLOAD["max_output_tokens"] == 600


def test_catalog_failure_does_not_guess_or_block(client, monkeypatch):
    def unavailable(*args, **kwargs):
        raise http_error(404)
    monkeypatch.setattr(client, "get", unavailable)
    client.answers = [DONE, DONE]
    llm_provider.create_response(PAYLOAD)
    llm_provider.create_response(dict(PAYLOAD, max_output_tokens=700))
    assert "max_output_tokens" not in client.posts[0]
    assert client.posts[1]["max_output_tokens"] == 700


def test_other_models_keep_role_limits(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "example/model")
    client.answers = [DONE]
    llm_provider.create_response(PAYLOAD)
    assert not client.gets
    assert client.posts[0]["max_output_tokens"] == 600


@pytest.mark.parametrize("cli,gui,actual", [(None, None, "3"), (None, 0, "0"), (None, 4, "4"), ("0", 4, "0")])
def test_gui_preview_describes_effective_deepseek_recovery(cli, gui, actual):
    from aso_agents.gui.config import Settings, configuration_preview
    env = {} if cli is None else {"ASO_LLM_TRANSPORT_RETRIES": cli}
    preview = configuration_preview(Settings("openrouter", "private-key", max_retries=gui), env)
    assert DEFAULT_OPENROUTER_MODEL in preview["Model"]
    assert preview["Network timeout (seconds)"] == 300
    assert preview["Pipeline limits"] == "160 requests, 2700 active seconds"
    assert preview["SDK retries"] == 0 and preview["Transport retries"] == actual
    assert "private-key" not in str(preview)


def test_gui_preview_respects_other_models_and_explicit_timeouts():
    from aso_agents.gui.config import Settings, configuration_preview
    for model in ("openai/gpt-5.2", DEFAULT_OPENROUTER_MODEL):
        preview = configuration_preview(Settings("openrouter", "private", model, timeout_seconds=93, max_retries=2), {})
        assert preview["Network timeout (seconds)"] == 93
        assert preview["SDK retries"] == 0
        assert preview["Transport retries"] == ("0" if model == "openai/gpt-5.2" else "2")


@pytest.mark.parametrize("configured", [False, True])
def test_real_sdk_transport_has_no_hidden_read_deadline_or_nested_retries(client, configured, monkeypatch):
    observed = []

    def serve(request):
        observed.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=CATALOG)
        return httpx.Response(200, json=DONE)

    def sdk(**kwargs):
        assert kwargs["max_retries"] == 0
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(serve)))

    if configured:
        monkeypatch.setenv("OPENROUTER_TIMEOUT_SECONDS", "90")
    monkeypatch.setattr(llm_provider, "_get_client", ORIGINAL_GET_CLIENT)
    monkeypatch.setattr(llm_provider, "OpenAI", sdk)
    llm_provider.create_response(PAYLOAD)
    assert [r.method for r in observed] == ["GET", "POST"]
    assert json.loads(observed[-1].content)["max_output_tokens"] == 943718
    timeout = observed[-1].extensions["timeout"]
    assert timeout["read"] == (90 if configured else None)
    assert timeout["connect"] > 0


ORIGINAL_GET_CLIENT = llm_provider._get_client


@pytest.mark.parametrize("fault", [SERVER, http_error(503), http_error(429), httpx.ReadError("closed")])
def test_transient_retries_one_request_without_changing_inputs_or_effort(client, fault):
    client.answers = [fault, DONE]
    with evaluation_trace({}) as trace:
        assert llm_provider.create_response(PAYLOAD)["id"] == "final"
    assert len(client.posts) == 2
    for name in ("input", "model", "reasoning", "max_output_tokens"):
        assert client.posts[0][name] == client.posts[1][name]
    assert all(p["extra_body"]["provider"]["order"] == ["wafer/mxfp4"] for p in client.posts)
    assert [r["status"] for r in trace.calls] == ["transport_retry", "completed"]


def test_sdk_stream_with_canonical_overload_and_no_http_status(client):
    request = httpx.Request("POST", "https://example.invalid/v1/responses")
    fault = APIError("private", request, body={"error_type": "provider_overloaded", "code": "server_error"})
    client.answers = [fault, DONE]
    with evaluation_trace({}) as trace:
        assert llm_provider.create_response(PAYLOAD)["id"] == "final"
    assert [r["status"] for r in trace.calls] == ["transport_retry", "completed"]
    assert "private" not in json.dumps(trace.snapshot())


@pytest.mark.parametrize("source,delay,expected", [
    ("openrouter_in_flight_budget", "0.001", 2),
    ("openrouter_key_limit", "0.001", 1),
    ("openrouter_in_flight_budget", None, 1),
])
def test_credit_reason_does_not_mask_explicit_temporary_reservation(client, source, delay, expected):
    headers = {"retry-after": delay} if delay is not None else {}
    client.answers = [http_error(402, {
        "code": 402, "error_type": "payment_required", "metadata": {"limit_source": source}
    }, **headers), DONE]
    if expected == 2:
        assert llm_provider.create_response(PAYLOAD)["id"] == "final"
    else:
        with pytest.raises(ProviderInterruption) as caught:
            llm_provider.create_response(PAYLOAD)
        assert caught.value.reason == "payment_required"
    assert len(client.posts) == expected


@pytest.mark.parametrize("via_http", [True, False])
def test_recovery_resizes_for_remaining_allowed_endpoint(client, monkeypatch, via_http):
    monkeypatch.setenv("OPENROUTER_ONLY_PROVIDERS", "wafer,other")
    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", "wafer,other")
    failure = (http_error(503, {"code": 503, "metadata": {"provider_name": "wafer"}})
               if via_http else {**SERVER, "openrouter_metadata": {"attempts": [{"provider": "wafer"}]}})
    client.answers = [failure, DONE]
    assert llm_provider.create_response(PAYLOAD)["id"] == "final"
    assert client.posts[1]["extra_body"]["provider"]["only"] == ["other"]
    assert [p["max_output_tokens"] for p in client.posts] == [943718, 8192]
    assert client.posts[0]["input"] == client.posts[1]["input"]
    assert len(client.gets) == 1


@pytest.mark.parametrize("detail,permitted", [
    ("1,100,000 tokens (120,000 in the messages, 980,000 in the completion)", 928576),
    ("1,100,000 tokens, including the completion", None),
])
def test_only_explicit_input_size_can_shrink_the_completion(client, detail, permitted):
    client.answers = [http_error(400, {
        "code": "context_length_exceeded", "message": "You requested " + detail,
    }), DONE]
    if permitted:
        assert llm_provider.create_response(PAYLOAD)["id"] == "final"
        assert client.posts[1]["max_output_tokens"] == permitted
    else:
        with pytest.raises(ProviderInterruption):
            llm_provider.create_response(PAYLOAD)
        assert len(client.posts) == 1


@pytest.mark.parametrize("disabled", [None, "0", "1"])
@pytest.mark.parametrize("reviewer", [True, False])
def test_transient_exhaustion_is_not_an_infinite_retry(client, disabled, reviewer, monkeypatch):
    if disabled is not None:
        monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", disabled)
    client.answers = [SERVER] * 5
    with pytest.raises(ProviderInterruption) as caught:
        Runner._run_sync(Agent("test", "Answer.", retry_failed_generation=reviewer), input="question")
    assert caught.value.reason == "server_error"
    assert len(client.posts) == (4 if disabled is None else 1 + int(disabled))


@pytest.mark.parametrize("fault,reason", [
    (http_error(400), "provider_rejection"), (http_error(402), "provider_credit"),
    (http_error(503, **{"x-should-retry": "false"}), "transport"),
    ({**SERVER, "error_type": "authentication"}, "authentication"),
    ({**SERVER, "error_type": "permission_denied"}, "permission_denied"),
    ({"status": "failed", "error": {"code": "invalid_api_key"}}, "invalid_api_key"),
    ({**SERVER, "error_type": "payload_too_large"}, "payload_too_large"),
    ({"status": "failed", "error": {"code": "unmapped", "message": "private"}}, "provider_error"),
    ({"status": "failed", "error": {"code": "provider_error", "message": "private"}}, "provider_error"),
    (http_error(400, {"code": "context_length_exceeded", "metadata": {"input_tokens": 1100000}}),
     "context_length_exceeded"),
])
def test_permanent_rejection_never_fabricates_a_context_fix(client, fault, reason):
    client.answers = [fault]
    with pytest.raises(ProviderInterruption) as caught:
        llm_provider.create_response(PAYLOAD)
    assert caught.value.reason == reason
    assert "private" not in str(caught.value)
    assert len(client.posts) == 1


@pytest.mark.parametrize("via_http", [True, False])
def test_use_actual_remaining_context_and_keep_usage_and_privacy(client, via_http):
    error = {"code": "invalid_prompt", "metadata": {"error_type": "context_length_exceeded"},
             "message": "Maximum context length is 1,048,576 tokens. 141,000 tokens in your prompt. private"}
    client.answers = [http_error(400, error) if via_http else {**SERVER, "error": error}, DONE]
    with evaluation_trace({}) as trace:
        assert llm_provider.create_response(PAYLOAD)["id"] == "final"
    assert [r["requested_max_output_tokens"] for r in trace.calls] == [943718, 907576]
    assert [r["dispatched_max_output_tokens"] for r in trace.calls] == [943718, 907576]
    assert client.posts[0]["input"] == client.posts[1]["input"]
    assert "private" not in json.dumps(trace.snapshot())


def test_only_one_compact_retry_and_all_billed_attempts_visible(client):
    client.answers = [LENGTH, LENGTH]
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        llm_provider.create_response(PAYLOAD)
    assert caught.value.reason == "max_output_tokens"
    assert [r["status"] for r in trace.calls] == ["length_retry", "interrupted"]
    assert [r["usage"]["output_tokens"] for r in trace.calls] == [943472, 943472]
    assert client.posts[1]["input"][-1]["content"] == PAYLOAD["input"]
    assert client.posts[1]["reasoning"]["effort"] == "max"


def test_never_execute_truncated_tool_or_replay_previous_tool(client):
    executed = []

    @function_tool
    def record(value: int):
        executed.append(value)
        return "recorded"

    def action(n):
        return [{"type": "function_call", "call_id": f"call-{n}", "name": "record",
                 "arguments": json.dumps({"value": n})}]

    client.answers = [{**DONE, "output": action(1)}, {**LENGTH, "output": action(2)}, DONE]
    result = Runner._run_sync(Agent("test", "Record.", tools=[record]), input="Record once.", max_steps=1)
    assert result.final_output == "OK"
    assert executed == [1]
    assert client.posts[2]["input"][1:] == client.posts[1]["input"]
    assert "call-2" not in json.dumps(client.posts[2])


def _save_request(call_id, arguments="{}", **fields):
    return {"type": "function_call", "name": "save", "call_id": call_id,
            "arguments": arguments, **fields}


@pytest.mark.parametrize("envelope", [
    {"status": "queued"}, {"status": "in_progress"}, {"status": "cancelled"},
    {"status": None, "incomplete_details": {"reason": "length"}},
    {"status": "completed", "incomplete_details": {"reason": "length"}},
    {"status": "completed", "output": [_save_request("a"), _save_request("b", status="incomplete")]},
    {"status": "completed", "output": [_save_request("a"), {"type": "message", "status": "in_progress"}]},
    {"response": {"status": "in_progress", "output": [_save_request("a")]}},
    {"response": {"status": "completed", "output": [
        _save_request("a"), _save_request("b", type="tool_call", status="incomplete")]}},
])
def test_unfinished_response_never_dispatches_a_completed_prefix(client, envelope):
    executed = []

    @function_tool
    def save():
        executed.append(True)

    partial = {"id": "partial", **envelope}
    if "response" not in envelope:
        partial.setdefault("output", [_save_request("a")])
    client.answers = [partial, DONE]
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        Runner._run_sync(Agent("test", "Save.", tools=[save]), input="Save once.")
    assert caught.value.reason == "incomplete_response"
    assert executed == [] and len(client.posts) == 1
    assert [c["status"] for c in trace.calls] == ["interrupted"]
    assert trace.calls[0]["parsed_output"]["tool_calls"] == []


def test_unconfirmed_usage_cannot_release_budget(client, monkeypatch, tmp_path):
    path = tmp_path / "budget.json"
    path.write_text(json.dumps({"maximum_usd": 3, "rates": {
        "openrouter/" + DEFAULT_OPENROUTER_MODEL: {
            "maximum_input_tokens": 1048576, "maximum_output_tokens": 943718,
            "input_per_million": 1, "output_per_million": 2}}}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(path))
    client.answers = [{**DONE, "status": "in_progress",
                       "usage": {"input_tokens": 125, "output_tokens": 2}}]
    with pytest.raises(ProviderInterruption):
        llm_provider.create_response(PAYLOAD)
    with sqlite3.connect(str(path) + ".sqlite3") as db:
        assert db.execute("SELECT settled, accounted_nusd FROM calls").fetchall() == [(0, 2936012000)]


def test_unconfirmed_tool_and_message_are_not_answers_on_other_models(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "vendor/model")
    executed = []

    @function_tool
    def save():
        executed.append(True)

    client.answers = [{**DONE, "output": [_save_request("a"), {**DONE["output"][0], "status": "incomplete"}]}, DONE]
    result = Runner._run_sync(Agent("test", "Save.", tools=[save]), input="Save once.")
    assert result.final_output["error"] == "incomplete_response"
    assert not executed and len(client.posts) == 1


@pytest.mark.parametrize("arguments", [
    None, False, [], 0, "", "null", '["x"]', '{"value":"private"', '{"value":1,"value":2}',
    '{"value":{"x":1,"x":2}}', '{"value":NaN}', '{"value":1e999}', {"value": float("inf")},
    '```json\n{}\n```',
])
def test_bad_tool_arguments_request_a_correction_without_default_execution(client, arguments, capsys):
    executed, callbacks, events = [], [], []

    @function_tool
    def save(value: int = 0):
        executed.append(value)
        return "stored"

    agent = Agent("test", "Save.", tools=[save], log_tool_calls=True,
                  final_output_from_tool=lambda *args: callbacks.append(args))
    client.answers = [{**DONE, "output": [_save_request("bad", arguments)]}, DONE]
    with evaluation_trace({}) as trace:
        result = Runner._run_sync(agent, input="Save once.", event_callback=events.append)
    assert result.final_output == "OK"
    assert not executed and not callbacks
    assert not any(call.get("tool_executions") for call in trace.calls)
    assert [e["type"] for e in events if e["type"].startswith("tool")] == ["tool_call_rejected"]
    assert "private" not in capsys.readouterr().out + json.dumps(events)
    receipt = client.posts[1]["input"][-1]
    assert receipt["call_id"] == "bad"
    assert json.loads(receipt["output"])["error"] == "invalid_tool_arguments"
    assert "private" not in receipt["output"]


@pytest.mark.parametrize("second", [None, "  ", [], "first"])
def test_uncorrelatable_batch_never_executes_its_first_member(client, second):
    executed = []

    @function_tool
    def save():
        executed.append(True)

    client.answers = [{**DONE, "output": [_save_request("first"), _save_request(second)]}, DONE]
    with pytest.raises(RuntimeError, match="tool call id"):
        Runner._run_sync(Agent("test", "Save.", tools=[save]), input="Save.")
    assert executed == [] and len(client.posts) == 1


def test_rejected_call_does_not_lose_other_results_or_repeat_them_on_correction(client):
    executed = []

    @function_tool
    def save(value: int = 0):
        executed.append(value)
        return str(value)

    client.answers = [{"output": [_save_request("a"), _save_request("b", "null"),
                                  _save_request("c", {}), _save_request("d", {"value": 4})]},
                      {**DONE, "output": [_save_request("fix", '{"value": 2}', status="completed")]}, DONE]
    assert Runner._run_sync(Agent("test", "Save.", tools=[save]), input="Save.").final_output == "OK"
    assert executed == [0, 0, 4, 2]
    assert [r["call_id"] for r in client.posts[1]["input"][-4:]] == list("abcd")
    assert json.loads(client.posts[1]["input"][-3]["output"])["error"] == "invalid_tool_arguments"


def test_nested_validator_does_not_consume_stage_retry_on_interruption():
    async def schema_wrapper():
        try:
            interrupt("server_error", "Service unavailable")
        except Exception:
            pytest.fail("A provider interruption reached the scientific retry handler")

    with pytest.raises(ProviderInterruption), interruptible_turn():
        asyncio.run(schema_wrapper())
    with pytest.raises(ProviderInterruption):
        interrupt("server_error", "Service unavailable")


def test_interrupt_leaves_state_available_for_next_planned_action(client, monkeypatch, tmp_path):
    from aso_agents import agentic_runner, pipeline_tools
    path = tmp_path / "run_state.json"
    path.write_text(json.dumps({"phase": "intake", "status": "initialized", "run_dir": str(tmp_path)}))
    tool = "tool_parse_goal_request"
    monkeypatch.setattr(agentic_runner, "_derive_next_actions", lambda state: {
        "terminal_status": "in_progress", "next_actions": [{"tool": tool}], "allowed_next_tools": [tool]})

    def stage(**kwargs):
        try:
            llm_provider.create_response(PAYLOAD)
        except Exception:
            pytest.fail("Should not mark a biological failure")
        return {"status": "ok", "state_path": str(path)}

    monkeypatch.setattr(pipeline_tools, tool, stage)
    client.answers = [LENGTH, LENGTH, DONE]
    run = lambda: agentic_runner.run_agentic_pipeline(user_request="test", existing_state_path=str(path))
    paused = run()
    assert paused["status"] == "interrupted"
    assert paused["interruption"]["reason"] == "max_output_tokens"
    checkpoint = json.loads(path.read_text())
    assert checkpoint["status"] == "initialized" and checkpoint["active_runner"] is None
    assert "last_error" not in checkpoint
    assert run()["tool_result_status"] == "ok"
    assert len(client.posts) == 3


def test_real_cli_reports_pause_and_reuses_existing_checkpoint(client, tmp_path, monkeypatch):
    from aso_agents.cli import _run
    from aso_agents.gui.presentation import result_message
    monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "0")
    monkeypatch.setenv("ASO_RUNS_DIR", str(tmp_path / "output"))
    client.answers = [SERVER, LENGTH]
    records = []
    for attempt, reason in enumerate(["server_error", "max_output_tokens"]):
        flags = ["--raw-cli", "--no-stream-ui", "--skip-ensembl-check"]
        if attempt:
            flags.extend(["--agentic-state-path", records[-1]["state_path"]])
        else:
            flags.extend(["--", "Summarize the supplied table."])
        with pytest.raises(SystemExit) as exc:
            _run(flags, result_callback=records.append)
        assert exc.value.code == 75
        assert records[-1]["status"] == "interrupted"
        assert records[-1]["interruption"]["reason"] == reason
        state = Path(records[-1]["state_path"])
        assert state.is_file() and state.is_relative_to(tmp_path)
        assert str(state) in result_message(records[-1])
    assert len(client.posts) == 2 and records[0]["state_path"] == records[1]["state_path"]


def test_off_switch_also_disables_implicit_retry_after_length_stop(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MAX_RETRIES", "0")
    client.answers = [LENGTH]
    with pytest.raises(ProviderInterruption, match="max_output_tokens"):
        llm_provider.create_response(PAYLOAD)
    assert len(client.posts) == 1


def test_incomplete_tool_batch_is_never_dispatched_on_other_models(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "vendor/model")
    invoked = []

    @function_tool
    def save():
        invoked.append(True)

    client.answers = [{**LENGTH, "output": [{"type": "function_call", "name": "save",
                                             "arguments": "{}", "call_id": "partial"}]}]
    result = Runner._run_sync(Agent("test", "Save.", tools=[save]), input="Save once.")
    assert result.final_output["reason"] == "max_output_tokens" and not invoked


@pytest.mark.parametrize("source, blocked", [
    ("openrouter_key_limit", True), ("openrouter_credits", True),
    ("openrouter_in_flight_budget", False), ("unknown", False)
])
def test_batch_stop_requires_confirmed_account_exhaustion(client, source, blocked):
    client.answers = [http_error(402, {"code": 402, "error_type": "payment_required",
                                     "metadata": {"limit_source": source}})]
    with pytest.raises(ProviderInterruption) as caught:
        llm_provider.create_response(PAYLOAD)
    assert len(client.posts) == 1
    assert caught.value.reason == "payment_required"
    assert caught.value.pause_batch is blocked


def test_active_route_pause_prevents_a_second_worker_consuming_a_hold(client, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from aso_agents import resource_limits

    # Use the actual file lock and admission path. No real sleep or SDK calls.
    now = [100.]
    def wait(delay):
        now[0] += delay

    monkeypatch.setattr(resource_limits, "time", SimpleNamespace(
        time=lambda: now[0], monotonic=lambda: now[0], monotonic_ns=lambda: int(now[0]*1e9),
        sleep=wait,
    ))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"maximum_usd": 3, "rates": {
        "openrouter/" + DEFAULT_OPENROUTER_MODEL: {
            "maximum_input_tokens": 1048576, "maximum_output_tokens": 943718,
            "input_per_million": 1, "output_per_million": 1,
        }
    }}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(path))
    resource_limits.defer_resource("llm_transport_wafer_mxfp4", 12)
    sends = []
    def endpoint(**request):
        sends.append(now[0])
        if now[0] < 112:
            raise http_error(429)
        return {**DONE, "usage": {"input_tokens": 15, "output_tokens": 5}}

    monkeypatch.setattr(client, "create", endpoint)
    assert llm_provider.create_response(PAYLOAD)["id"] == "final"
    assert sends == [112.]
    with sqlite3.connect(str(path) + ".sqlite3") as db:
        assert db.execute("select count(*),sum(settled) from calls").fetchone() == (1, 1)
