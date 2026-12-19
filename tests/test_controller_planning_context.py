"""The controller can act on the same authoritative plan without asking for it twice."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from agents import function_tool
from aso_agents import agentic_runner as runtime, pipeline_tools


def make_state(root):
    path = root / "run_state.json"
    path.write_text(json.dumps({
        "request": "Summarize the attached file.",
        "run_dir": str(root), "status": "initialized", "phase": "initialized",
        "flags": {}, "events": [], "stage_attempts": {}, "extra_internal": "not in the controller view"
    }))
    return path


def test_initial_snapshot_matches_a_normal_read_and_does_not_finalize(tmp_path, monkeypatch):
    path = make_state(tmp_path)
    expected = pipeline_tools.read_run_state(str(path))
    assert expected["status"] == "ok"
    calls = []

    def run(agent, *, input, **kwargs):
        payload = json.loads(input)
        calls.append(payload["planning"])
        assert payload["planning"] == expected["planning"]
        assert payload["controller_state"] == expected["state"]
        assert "extra_internal" not in input
        assert "read_run_state" in {tool.__name__ for tool in agent.tools}
        return SimpleNamespace(final_output={"status": "run_complete"}, responses=[])

    monkeypatch.setattr(runtime.Runner, "_run_sync", run)
    monkeypatch.setattr(runtime, "_run_planned_next_action_once", lambda *a, **k: None)
    r = runtime.run_agentic_pipeline(user_request="Summarize the attached file.", existing_state_path=str(path))
    assert calls == [expected["planning"]]
    assert r["status"] == "in_progress"


def test_snapshot_comes_from_the_bound_state_after_tool_completion(tmp_path):
    path = make_state(tmp_path)
    controller = runtime._RunController(str(path))
    reply = {"status": "ok", "state": "unrelated tool output"}

    @function_tool
    def tool_example(state_path: str):
        assert Path(state_path) == path
        data = json.loads(path.read_bytes())
        data.update(status="needs_user_input", phase="needs_user_input", pending_questions=["Which file?"])
        path.write_text(json.dumps(data))
        return reply

    result = controller._bind(tool_example)(state_path=str(tmp_path / "wrong.json"))
    expected = pipeline_tools.read_run_state(str(path))
    assert result["planning"] == expected["planning"]
    assert result["controller_state"] == expected["state"]
    assert "Which file?" in json.dumps(result["controller_state"])
    assert result["state"] == reply["state"]
    assert "planning" not in reply
    assert not (tmp_path / "wrong.json").exists()


def test_same_controller_call_without_progress_pauses_before_fourth_execution(tmp_path):
    path = make_state(tmp_path)
    calls = []

    @function_tool
    def inspect_step(state_path: str, name: str):
        calls.append(name)
        return {"status": "ok", "planning": {"allowed_next_tools": []}}

    controller = runtime._RunController(str(path))
    bound = controller._bind(inspect_step)
    with pytest.raises(runtime.ProviderInterruption, match="fourth time") as exc:
        with runtime.interruptible_turn():
            for _ in range(4):
                bound(name="same")
    assert calls == ["same"] * 3
    assert exc.value.reason == "repeated_controller_action"
    assert runtime._provider_pause(path, exc.value)["interruption"]["kind"] == "review_pause"
    # An explicit resume starts a new controller pass.
    runtime._RunController(str(path))._bind(inspect_step)(name="same")
    assert len(calls) == 4


@pytest.mark.parametrize("change", ["reply", "state", "argument", "other tool", "external tool"])
def test_controller_continues_when_step_changes(tmp_path, change):
    path = make_state(tmp_path)
    calls = []
    controller = runtime._RunController(str(path))

    @function_tool
    def inspect_step(state_path: str, name: str):
        calls.append(name)
        if change == "state":
            Path(state_path).write_text(json.dumps({"current_step": len(calls)}))
        return {"status": "ok", "planning": {}, "n": len(calls) if change == "reply" else 0}

    @function_tool
    def other(state_path: str):
        return {"status": "ok", "planning": {}}

    @function_tool
    def external():
        return {"changed": True}

    bound = controller._bind(inspect_step)
    for i in range(6):
        if i == 3 and change == "other tool":
            controller._bind(other)()
        if i == 3 and change == "external tool":
            controller._bind(external)()
        bound(name=str(i) if change == "argument" else "same")
    assert len(calls) == 6


def test_existing_plans_reads_finalization_and_errors_are_not_decorated(tmp_path, monkeypatch):
    path = make_state(tmp_path)
    controller = runtime._RunController(str(path))
    def unexpected_snapshot():
        raise AssertionError("unneeded state read")

    monkeypatch.setattr(controller, "planning_context", unexpected_snapshot)
    for name, item in [
        ("read_run_state", {"status": "ok", "state": {}}),
        ("finalize_run_state", {"status": "ok", "terminal_status": "run_complete"}),
        ("tool_example", {"status": "ok", "planning": {"allowed_next_tools": []}}),
        ("tool_example", {"status": "retryable_error"}),
        ("tool_example", {"status": "fatal_error"}),
        ("tool_example", {"error": "bad input"}),
    ]:
        def fn(state_path: str):
            return item
        fn.__name__ = name
        assert controller._bind(function_tool(fn))() == item


def test_failed_inline_read_preserves_the_operation_result(tmp_path):
    controller = runtime._RunController(str(tmp_path / "missing.json"))

    @function_tool
    def tool_example(state_path: str):
        return {"status": "ok", "observed": 7}

    assert controller.planning_context() == {}
    assert controller._bind(tool_example)() == {"status": "ok", "observed": 7}


def test_relocated_state_is_refreshed_before_getting_the_plan(tmp_path):
    path = make_state(tmp_path)
    controller = runtime._RunController(str(path))
    target = tmp_path / "active" / "run_state.json"
    target.parent.mkdir()

    @function_tool
    def tool_move(state_path: str):
        Path(state_path).rename(target)
        return {"status": "ok", "state_path": str(target)}

    result = controller._bind(tool_move)()
    assert controller.path == target
    assert result["planning"] == pipeline_tools.read_run_state(str(target))["planning"]


@pytest.mark.parametrize("name,field", [
    ("tool_build_routing_plan", "planner_plan"),
    ("tool_execute_route_goal", "goal_result"),
])
def test_routing_evidence_stays_in_state_and_direct_results(tmp_path, name, field):
    path = make_state(tmp_path)
    controller = runtime._RunController(str(path))
    bulky = {"evidence": ["detail" * 2000] * 300}
    reply = {"status": "ok", "state_path": str(path), "total_steps": 3, field: bulky}

    def route(state_path: str):
        assert Path(state_path) == path
        return reply

    route.__name__ = name
    tool = function_tool(route)
    view = controller._bind(tool)()
    assert field not in view and view["total_steps"] == 3
    assert view["planning"] == pipeline_tools.read_run_state(str(path))["planning"]
    assert len(json.dumps(view)) < 16000
    assert tool(state_path=str(path))[field] is bulky
    for status in ("fatal_error", "retryable_error", "needs_user_input"):
        reply["status"] = status
        assert controller._bind(tool)() == reply
    assert runtime._controller_receipt(name, {"status": "ok", field: bulky})[field] is bulky
    assert runtime._controller_receipt("other", reply) is reply
