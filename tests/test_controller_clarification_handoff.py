"""A controller can pose a question. Only the caller can answer it."""
import json
from pathlib import Path

import pytest

from agents import Runner, function_tool
from aso_agents import agentic_runner as runtime, llm_provider, pipeline_tools


def state(path, *, pending=True, kind="general"):
    record = {
        "request": "Summarize the attached file.",
        "run_dir": str(path.parent),
        "status": "needs_user_input" if pending else "initialized",
        "phase": "task_waiting_for_clarification" if pending else "initialized",
        "flags": {}, "events": [], "stage_attempts": {},
        "pending_questions": ["Which column contains the readings?"] if pending else [],
        "clarification": {"kind": kind, "restart_stage": "intake"},
    }
    path.write_text(json.dumps(record))
    return record


def test_controller_can_ask_and_apply_but_cannot_supply_a_reply(tmp_path):
    controller = runtime._RunController(str(tmp_path / "run_state.json"))
    for agent in (runtime.pipeline_controller_agent, controller.agent):
        names = {t.__name__ for t in agent.tools}
        assert {"request_clarification", "apply_clarification_to_goal"} <= names
        assert "submit_clarification_answers" not in names
        assert "submit_clarification_answers" not in agent.instructions
    assert callable(runtime.submit_clarification_answers)


@pytest.mark.parametrize("kind", ["general", "isoform_scope", "isoform_transcript_scope"])
@pytest.mark.parametrize("waiting", [True, False])
def test_planner_never_offers_the_user_reply_as_a_model_action(tmp_path, kind, waiting):
    path = tmp_path / "run_state.json"
    record = state(path, kind=kind)
    if not waiting:
        record["pending_questions"] = []
    plan = pipeline_tools._derive_next_actions(record)
    assert plan["terminal_status"] == "needs_user_input"
    assert plan["next_actions"] == plan["allowed_next_tools"] == []
    assert "submit_clarification_answers" not in pipeline_tools._allowed_tools_after_last_tool(None)
    assert "submit_clarification_answers" not in pipeline_tools._allowed_tools_after_last_tool("request_clarification")


def action(name, args=None, number=1):
    return {"type": "function_call", "name": name, "call_id": f"c{number}", "arguments": json.dumps(args or {})}


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("tool_status", ["ok", "needs_user_input"])
def test_saved_question_returns_to_caller_before_a_model_can_answer(
        tmp_path, monkeypatch, provider, tool_status):
    path = tmp_path / "run_state.json"
    state(path, pending=False)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    calls, events = [], []

    @function_tool
    def tool_inspect_file(state_path: str):
        state(Path(state_path))
        return {"status": tool_status, "state_path": state_path,
                "needs_user_input": tool_status == "needs_user_input"}

    monkeypatch.setattr(runtime.pipeline_controller_agent, "tools",
                        [*runtime.pipeline_controller_agent.tools, tool_inspect_file])

    def send(payload, config=None):
        calls.append(payload)
        if len(calls) == 1:
            items = [action("tool_inspect_file")]
        elif len(calls) == 2:
            items = [action("submit_clarification_answers", {"answers": ["Column 3", "Column 4"]}, 2)]
        else:
            items = [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]
        return {"id": f"r{len(calls)}", "status": "completed", "output": items}

    monkeypatch.setattr(llm_provider, "create_response", send)
    controller = runtime._RunController(str(path))
    result = Runner._run_sync(controller.agent, "Inspect the file", event_callback=events.append)
    updated = json.loads(path.read_text())
    assert updated["pending_questions"] == ["Which column contains the readings?"]
    assert not updated.get("clarification_history")
    assert len(calls) == 1
    assert [e["type"] for e in events][-2:] == ["tool_result", "final_output"]
    final = json.loads(result.final_output)
    assert final["status"] == "needs_user_input"
    assert final["pending_questions"] == updated["pending_questions"]
    assert final["state_path"] == str(path)


@pytest.mark.parametrize("reason", ["other_path", "no_question", "not_terminal", "bad_result"])
def test_tool_output_cannot_manufacture_a_pause(tmp_path, reason):
    path = tmp_path / "run_state.json"
    record = state(path, pending=reason != "not_terminal")
    if reason == "no_question":
        record["pending_questions"] = []
        path.write_text(json.dumps(record))
    result = {"status": "fatal_error" if reason == "bad_result" else "ok",
              "state_path": str(tmp_path / "other.json" if reason == "other_path" else path),
              "needs_user_input": True, "questions": ["Made up?"]}
    agent = runtime._RunController(str(path)).agent
    assert agent.final_output_from_tool("request_clarification", result) is None


def test_only_the_callers_reply_resumes_the_saved_run(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    record = state(path)
    # No model may run until the caller provides an answer.
    monkeypatch.setattr(Runner, "_run_sync", lambda *a, **k: pytest.fail("unexpected model call"))
    first = runtime.run_agentic_pipeline(user_request=record["request"], existing_state_path=str(path))
    assert first["status"] == "needs_user_input" and first["pending_questions"] == record["pending_questions"]
    before = json.loads(path.read_text())
    assert not before.get("clarification_history")

    def after_submission(current, **kwargs):
        current = json.loads(Path(current).read_text())
        assert current["clarification"]["answer_source"] == "external_user"
        assert current["clarification_history"][-1]["answer_source"] == "external_user"
        assert current["clarification"]["last_answers"][0]["answer"] == "Reading 2"
        plan = pipeline_tools._derive_next_actions(current)
        assert plan["next_actions"][0]["tool"] == "apply_clarification_to_goal"
        return {"status": "in_progress"}

    monkeypatch.setattr(runtime, "_run_planned_next_action_once", after_submission)
    result = runtime.run_agentic_pipeline(user_request=record["request"], existing_state_path=str(path),
        clarification_answers=[{"question": record["pending_questions"][0], "answer": "Reading 2"}])
    assert result["status"] == "in_progress"


def test_previous_answer_cannot_resolve_a_different_pending_question(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    record = state(path)
    record["clarification"].update(
        pending_apply=False, answer_source="external_user",
        last_answers=[{"question": "Which worksheet?", "answer": "Sheet 1"}],
    )
    path.write_text(json.dumps(record))
    monkeypatch.setattr(pipeline_tools, "provider_credentials_available", lambda: False)
    controller = runtime._RunController(str(path))
    reply = controller._bind(pipeline_tools.apply_clarification_to_goal)()
    assert reply["status"] == "needs_user_input"
    assert reply["pending_questions"] == record["pending_questions"]
    assert json.loads(path.read_text()) == record


def test_other_runnable_work_is_preserved(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    state(path)
    monkeypatch.setattr(runtime, "_derive_next_actions", lambda s: {
        "terminal_status": "in_progress", "next_actions": [{"tool": "tool_analyze_artifact"}]})
    agent = runtime._RunController(str(path)).agent
    result = {"status": "ok", "needs_user_input": True, "state_path": str(path)}
    assert agent.final_output_from_tool("request_clarification", result) is None


def test_a_stale_answer_tool_call_cannot_change_the_state(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    record = state(path)
    monkeypatch.setenv("ASO_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    calls = []

    def send(payload, config=None):
        calls.append(payload)
        if len(calls) == 1:
            items = [action("submit_clarification_answers", {"answers": ["Column 1"]}),
                     action("read_run_state", number=2)]
        else:
            items = [{"type": "message", "content": [{"type": "output_text", "text": "waiting"}]}]
        return {"id": f"step{len(calls)}", "status": "completed", "output": items}

    monkeypatch.setattr(llm_provider, "create_response", send)
    controller = runtime._RunController(str(path))
    Runner._run_sync(controller.agent, "Review the file")
    assert json.loads(path.read_text()) == record
