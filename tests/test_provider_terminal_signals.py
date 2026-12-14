"""Contradictory status signals cannot release a reply to a tool runner."""
import json

import pytest

from aso_agents import llm_provider as provider
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.structured_stream import StreamInterrupted, consume_guarded_response
from aso_agents.telemetry import evaluation_trace
from test_deepseek_recovery import DONE, PAYLOAD, client
from test_provider_interruption_parity import PAYLOAD as DIRECT_PAYLOAD, direct, message
from test_structured_stream import Stream, completed, events


@pytest.mark.parametrize("event,status", [
    ("response.failed", "completed"),
    ("response.incomplete", "completed"),
    ("response.completed", "failed"),
    ("response.completed", "incomplete"),
    ("response.completed", {"state": "invalid"}),
])
def test_disagreement_between_terminal_event_and_result_never_releases_text(event, status):
    response = {**completed(), "status": status}
    stream = Stream([{"type": event, "response": response}])
    with pytest.raises(StreamInterrupted):
        consume_guarded_response(stream, {})
    assert stream.closed


@pytest.mark.parametrize("event,expected", [
    ("response.failed", "failed"),
    ("response.incomplete", "incomplete"),
    ("response.completed", "completed"),
])
def test_explicit_terminal_event_is_authoritative_if_status_omitted(event, expected):
    response = completed()
    del response["status"]
    stream = Stream([{"type": event, "response": response}])
    result = consume_guarded_response(stream, {})
    assert result["status"] == expected and stream.closed
    assert result["usage"] == response["usage"]
    assert "status" not in response


@pytest.mark.parametrize("closing", [
    {"type": "response.completed", "response": {**completed(), "id": "another"}},
    {"type": "response.completed", "response": None},
    {"type": "response.output_text.delta", "delta": None},
])
def test_inconsistent_stream_is_a_transport_interruption(closing):
    stream = Stream([*events(""), closing])
    with pytest.raises(StreamInterrupted):
        consume_guarded_response(stream, {})
    assert stream.closed


@pytest.mark.parametrize("status", ["completed", None])
def test_success_like_body_with_error_never_becomes_a_valid_tool_call(client, status):
    data = {**DONE, "error": {"code": "invalid_request", "message": "private-prompt"},
            "output": [{"type": "function_call", "name": "record", "arguments": "{}",
                        "call_id": "unexpected"}]}
    if status is None:
        data.pop("status", None)
    client.answers = [data]
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        provider.create_response(PAYLOAD)
    assert len(client.posts) == 1
    assert "private-prompt" not in str(caught.value) + json.dumps(trace.snapshot())
    assert trace.calls[-1]["status"] == "interrupted"


@pytest.mark.parametrize("reason,content", [
    ("end_turn", [{"type": "tool_use", "id": "a", "name": "record", "input": {}}]),
    ("stop_sequence", [{"type": "tool_use", "id": "a", "name": "record", "input": {}}]),
    ("tool_use", [{"type": "text", "text": "unfinished-private"}]),
])
def test_claude_stop_must_agree_with_client_tool_blocks(direct, reason, content):
    config, answers, calls = direct
    answers.append((200, message(reason, content)))
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        provider.create_response(DIRECT_PAYLOAD, config)
    assert len(calls) == 1
    assert "unfinished-private" not in str(caught.value) + json.dumps(trace.snapshot())
    assert trace.calls[-1]["status"] == "interrupted"


def test_compatible_shape_without_status_or_error_still_works(client):
    reply = {**DONE, "error": None}
    reply.pop("status", None)
    client.answers = [reply]
    assert provider.create_response(PAYLOAD)["output"] == DONE["output"]


def test_error_only_reply_can_recover_without_delivering_an_empty_answer(client):
    client.answers = [{"error": {"code": "server_error", "message": "private-detail"},
                       "error_type": "provider_overloaded"}, DONE]
    with evaluation_trace({}) as trace:
        reply = provider.create_response(PAYLOAD)
    assert [row["status"] for row in trace.calls] == ["transport_retry", "completed"]
    assert len(client.posts) == 2 and client.posts[0]["input"] == client.posts[1]["input"]
    assert reply["id"] == "final"
    assert "private-detail" not in json.dumps(trace.snapshot())


def test_missing_status_does_not_override_a_permanent_error(client):
    client.answers = [{"error": {"code": "server_error", "message": "private-detail"},
                       "error_type": "authentication"}]
    with evaluation_trace({}) as trace, pytest.raises(ProviderInterruption) as caught:
        provider.create_response(PAYLOAD)
    assert caught.value.reason == "authentication"
    assert len(client.posts) == 1 and "private-detail" not in json.dumps(trace.snapshot())


def test_unrelated_server_work_does_not_trigger_a_client_action(direct):
    config, answers, calls = direct
    answers.append((200, message("end_turn", [
        {"type": "server_tool_use", "id": "server", "name": "web_search", "input": {}},
        {"type": "text", "text": "Finished."},
    ])))
    reply = provider.create_response(DIRECT_PAYLOAD, config)
    assert len(calls) == 1
    assert [item["type"] for item in reply["output"]] == ["message"]


def test_mixed_tools_still_deliver_only_the_requested_client_operation(direct):
    config, answers, calls = direct
    answers.append((200, message("tool_use", [
        {"type": "server_tool_use", "id": "server", "name": "web_search", "input": {}},
        {"type": "tool_use", "id": "client", "name": "calculate", "input": {"n": 12}},
    ])))
    reply = provider.create_response(DIRECT_PAYLOAD, config)
    assert len(calls) == 1
    assert [item["call_id"] for item in reply["output"]] == ["client"]
    assert len(reply.replay_item["content"]) == 2
