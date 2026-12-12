"""A completed controller must not pay for another model round-trip."""
from pathlib import Path
import json

import pytest

from agents import Agent, Runner, function_tool
from aso_agents import agentic_runner as runtime, llm_provider


def action(name, number=1):
    return {"type": "function_call", "name": name, "call_id": f"call_{number}", "arguments": "{}"}


def run(tmp_path, monkeypatch, *, status="ok", complete=True, integrity=True, path_matches=True,
        parallel=False, generic=False, waiting=False):
    monkeypatch.setenv("ASO_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    path = tmp_path / "run_state.json"
    path.write_text("{}")
    tools, events, calls = [], [], []

    @function_tool
    def finalize_run_state(state_path: str = ""):
        tools.append("finalize")
        state = {"status": "completed" if complete else "running",
                 "phase": "pipeline_complete" if complete else "other",
                 "integrity": {"ok": integrity, "blocking_errors": [] if integrity else ["missing"]},
                 "planning": {"terminal_status": "run_complete", "stop_reason": "integrity_ok"},
                 "pending_questions": ["unresolved"] if waiting else []}
        path.write_text(json.dumps(state))
        return {"status": status, "state_path": state_path if path_matches else str(tmp_path / "different.json"),
                "integrity": {"ok": True}, "terminal_status": "run_complete"}

    @function_tool
    def read_run_state():
        tools.append("read")
        return {"status": "ok"}

    agent = Agent("test", "Follow the plan.", tools=[finalize_run_state, read_run_state])
    monkeypatch.setattr(runtime, "pipeline_controller_agent", agent)
    monkeypatch.setattr(runtime, "_derive_next_actions", lambda data: data["planning"])
    if not generic:
        agent = runtime._RunController(str(path)).agent

    def send(payload, config=None):
        calls.append(payload)
        if len(calls) == 1:
            items = [action("finalize_run_state")]
            if parallel:
                items.append(action("read_run_state", 2))
            return {"id": "initial", "status": "completed", "output": items}
        return {"id": "after", "status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "follow-up"}]}]}

    monkeypatch.setattr(llm_provider, "create_response", send)
    result = Runner._run_sync(agent, "finish", event_callback=events.append)
    return result, tools, events, calls


def test_success_uses_the_verified_state_and_preserves_trace(tmp_path, monkeypatch):
    result, tools, events, calls = run(tmp_path, monkeypatch)
    assert tools == ["finalize"] and len(calls) == 1
    assert len(result.responses) == 1
    assert result.responses[0]["parsed"]["tool_calls"][0]["name"] == "finalize_run_state"
    value = runtime._parse_json_object(result.final_output)
    assert value["status"] == "run_complete"
    assert value["completion_source"] == "verified_run_state"
    assert value["stop_reason"] == "integrity_ok"
    assert [e["type"] for e in events][-2:] == ["tool_result", "final_output"]


@pytest.mark.parametrize("kwargs", [
    {"complete": False}, {"integrity": False}, {"status": "retryable_error"},
    {"waiting": True}, {"path_matches": False}, {"parallel": True}, {"generic": True},
])
def test_no_early_completion_for_unverified_state_or_unrelated_agents(tmp_path, monkeypatch, kwargs):
    result, tools, _, calls = run(tmp_path, monkeypatch, **kwargs)
    assert len(calls) == 2 and result.final_output == "follow-up"
    assert tools == (["finalize", "read"] if kwargs.get("parallel") else ["finalize"])
