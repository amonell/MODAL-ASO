"""Exercise both providers at the shared runner boundary and Claude's real SDK wire format."""
import json
from types import SimpleNamespace

import httpx
import pytest
from anthropic import Anthropic

from agents import Agent, Runner, function_tool
from aso_agents import llm_provider as providers
from aso_agents.anthropic_messages import normalize_message, prepare_messages, send_messages
from aso_agents.model_defaults import DEFAULT_ANTHROPIC_MODEL


def config(**extra):
    return providers.get_provider_config({"ASO_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "test", **extra})


def message(blocks, reason="end_turn"):
    return {"id": "msg_test", "model": DEFAULT_ANTHROPIC_MODEL, "type": "message", "role": "assistant",
            "content": blocks, "stop_reason": reason, "stop_sequence": None, "usage": {"input_tokens": 17, "output_tokens": 9}}


def test_transcript_rule_uses_native_structured_output():
    from aso_agents.transcript_rules import _rule_agent

    request = prepare_messages({"model": DEFAULT_ANTHROPIC_MODEL, "input": "Reference selection",
                                **_rule_agent.model_settings.extra_body}, config())
    fmt = request["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert set(fmt["schema"]["required"]) == {"selection", "objective_labels", "rule_quote"}
    assert fmt["schema"]["additionalProperties"] is False


def test_native_sdk_parallel_tool_continuation_and_attribution(monkeypatch):
    calls = []
    def handle(req):
        assert req.url.path == "/v1/messages" and req.headers["x-api-key"] == "test"
        body = json.loads(req.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(200, json=message([
                {"type": "thinking", "thinking": "private", "signature": "signed"},
                *[{"type": "tool_use", "id": f"call{i}", "name": "sample", "input": {"s": str(i)}} for i in (1, 2)]
            ], "tool_use"))
        return httpx.Response(200, json=message([{"type": "text", "text": "done"}]))
    sdk = Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(providers, "_get_client", lambda _: sdk)
    monkeypatch.setattr(providers, "get_provider_config", lambda **_: config_value)
    config_value = providers.ProviderConfig("anthropic", "test", "https://api.anthropic.com", {}, "stateless", {})
    @function_tool
    def sample(s: str):
        return {"value": s}
    result = Runner._run_sync(Agent(name="contract", instructions="Answer", tools=[sample]), "go")
    assert result.final_output == "done"
    assert calls[0]["system"] == "Answer" and calls[0]["model"] == DEFAULT_ANTHROPIC_MODEL
    assert calls[0]["tools"][0]["input_schema"]["properties"]["s"] == {"type": "string"}
    assert calls[1]["messages"][-2]["content"][0]["signature"] == "signed"
    assert [x["tool_use_id"] for x in calls[1]["messages"][-1]["content"]] == ["call1", "call2"]
    assert "private" not in json.dumps(result.responses)
    assert result.responses[0]["response"]["usage"]["output_tokens"] == 9


def test_native_hosted_search_pause_usage_and_citations(monkeypatch):
    cfg = config()
    messages = iter([message([{"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}], "pause_turn"),
        message([{"type": "text", "text": "answer", "citations": [{"type": "web_search_result_location",
                  "url": "https://example.org", "title": "source"}]}])])
    calls = []
    def send(**req):
        calls.append(req)
        return next(messages)
    monkeypatch.setattr(providers, "_get_client", lambda _: SimpleNamespace(messages=SimpleNamespace(create=send)))
    response = providers.create_response({"model": "modal-small", "input": "find",
                    "tools": [providers.build_hosted_web_search_tool(cfg, max_uses=2)]}, cfg)
    assert calls[0]["tools"][0]["max_uses"] == 2
    assert calls[1]["messages"][-1]["content"][0]["type"] == "server_tool_use"
    assert response["output"][0]["content"][0]["annotations"][0]["url"] == "https://example.org"
    assert "replay_item" not in json.dumps(response)


@pytest.mark.parametrize(("reason", "status"), [("refusal", "failed"), ("max_tokens", "incomplete"), ("end_turn", "completed")])
def test_stop_reason_and_token_limit(reason, status):
    cfg = config(ANTHROPIC_MAX_OUTPUT_TOKENS="400")
    req, _ = providers.prepare_responses_payload({"model": "modal-default", "input": "x", "max_output_tokens": 1500,
        "text": {"format": {"type": "json_schema", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}}}, cfg)
    assert req["max_tokens"] == 400 and req["output_config"]["format"]["type"] == "json_schema"
    result = normalize_message(message([{"type": "text", "text": "partial"}], reason))
    assert result["status"] == status
    assert bool(result["output"]) == (status == "completed")
    with pytest.raises(ValueError, match="history"):
        prepare_messages({"previous_response_id": "x"}, cfg)


def test_large_intake_schema_has_room_and_respects_explicit_budgets():
    from aso_agents.structured_outputs import REQUEST_WORKBENCH_OUTPUT_SCHEMA

    payload = {"model": DEFAULT_ANTHROPIC_MODEL, "input": "Intake",
               "text": {"format": {"type": "json_schema", "schema": REQUEST_WORKBENCH_OUTPUT_SCHEMA}}}
    assert prepare_messages(payload, config())["max_tokens"] == 32768
    assert prepare_messages({**payload, "max_output_tokens": 900}, config())["max_tokens"] == 900
    assert prepare_messages(payload, config(ANTHROPIC_MAX_OUTPUT_TOKENS="1400"))["max_tokens"] == 1400


@pytest.mark.parametrize(("setting", "anthropic", "other"), [(None, "high", "max"), ("max", "max", "max"),
                                                           ("low", "low", "low")])
def test_request_planner_effort_defaults_only_on_the_direct_route(monkeypatch, setting, anthropic, other):
    import runpy
    from aso_agents import request_workbench_agent

    for variable in ("ASO_REQUEST_WORKBENCH_REASONING_EFFORT", "ASO_GOAL_INTAKE_REASONING_EFFORT"):
        monkeypatch.delenv(variable, raising=False)
    if setting:
        monkeypatch.setenv("ASO_REQUEST_WORKBENCH_REASONING_EFFORT", setting)
    settings = runpy.run_path(request_workbench_agent.__file__)["REQUEST_WORKBENCH_SETTINGS"]
    for provider, effort in (("anthropic", anthropic), ("openrouter", other), ("openai", other)):
        payload = {}
        settings.apply(payload, provider=provider)
        assert payload["reasoning"] == {"effort": effort}


def test_clarification_and_nullable_schemas_use_supported_claude_formats():
    from jsonschema import Draft202012Validator
    from aso_agents.pipeline_tools import _request_clarification_review_schema

    def request(schema):
        return prepare_messages({"model": DEFAULT_ANTHROPIC_MODEL, "input": "Review",
                                 "text": {"format": {"type": "json_schema", "schema": schema}}}, config())

    empty = _request_clarification_review_schema(0)
    grammar = request(empty)["output_config"]["format"]["schema"]
    assert "enum" not in grammar["properties"]["blocking_question_indexes"]["items"]
    validator = Draft202012Validator(empty["properties"]["blocking_question_indexes"])
    assert validator.is_valid([]) and not validator.is_valid([0])
    assert _request_clarification_review_schema(2)["properties"]["blocking_question_indexes"]["items"]["enum"] == [0, 1]
    for field in ({"type": ["string", "null"]}, {"type": "array", "items": {"type": "integer", "enum": []}}):
        schema = {"type": "object", "properties": {"observation": field}, "required": ["observation"]}
        prepared = request(schema)
        assert "format" not in prepared.get("output_config", {})
        assert json.loads(prepared["system"].split("\n")[-1]) == schema


def test_model_catalog_clamps_large_role_budgets_on_the_wire():
    lookups = []
    limits = []

    def handle(request):
        if request.method == "GET":
            lookups.append(request.url.path)
            return httpx.Response(200, json={"id": DEFAULT_ANTHROPIC_MODEL, "type": "model",
                "display_name": "Test", "created_at": "2026-01-01T00:00:00Z", "max_tokens": 6000})
        limits.append(json.loads(request.content)["max_tokens"])
        return httpx.Response(200, json=message([{"type": "text", "text": "OK"}]))

    with Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
        for budget in (500_000, 32_768, 150):
            request = prepare_messages({"model": DEFAULT_ANTHROPIC_MODEL, "input": "OK",
                                        "max_output_tokens": budget}, config())
            response = send_messages(client, request, {}, report_model_limit=True)
            assert response["status"] == "completed"
            assert response.get("model_output_token_limit") == (6000 if budget > 6000 else None)
            assert request["max_tokens"] == budget
    assert lookups == ["/v1/models/" + DEFAULT_ANTHROPIC_MODEL]
    assert limits == [6000, 6000, 150]


def test_stream_rejects_same_array_violation():
    from contextlib import nullcontext
    stream = (SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text=part))
              for part in ['{"ids":[1,', '1]}'])
    sdk = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: nullcontext(stream)))
    recorded = []
    data = send_messages(sdk, {"max_tokens": 1200}, {"ids": {"uniqueItems": True}},
                         on_dispatch_limit=recorded.append)
    assert recorded == [1200]
    assert data["incomplete_details"]["reason"] == "invalid_structured_output" and not data["output"]


def test_failed_model_lookup_does_not_claim_a_message_was_dispatched(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr("aso_agents.anthropic_messages._model_output_limit", unavailable)
    recorded = []
    with pytest.raises(RuntimeError, match="catalog unavailable"):
        send_messages(None, {"model": "example", "max_tokens": 10000}, {}, on_dispatch_limit=recorded.append)
    assert recorded == []
