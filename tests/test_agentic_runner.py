from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aso_agents import agentic_runner
from aso_agents import pipeline_tools

from aso_agents.pipeline import controller as pipeline_controller
from aso_agents.pipeline import regions as pipeline_regions
from aso_agents.pipeline import request_intake as pipeline_request_intake
from aso_agents.pipeline import resolution as pipeline_resolution
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import scoring as pipeline_scoring


def test_unsupported_chemistry_pauses_for_a_user_decision(tmp_path, monkeypatch):
    from aso_agents.chemistry_contracts import UnsupportedChemistryError
    path = tmp_path / "run_state.json"
    path.write_text(json.dumps({"status": "isoforms_resolved", "phase": "isoforms_resolved",
        "run_dir": str(tmp_path), "request": "Use full MOE for an RNase-H gapmer.",
        "pending_questions": [], "stage_attempts": {}, "events": []}))
    monkeypatch.setattr(agentic_runner, "_derive_next_actions", lambda state: pipeline_tools._derive_next_actions(state) if state.get("pending_questions") else {
        "terminal_status": "in_progress", "next_actions": [{"tool": "tool_build_gapmer_regions"}],
        "allowed_next_tools": ["tool_build_gapmer_regions"]})
    def unsupported(**kwargs):
        raise UnsupportedChemistryError("The requested mechanism requires a DNA gap.")
    monkeypatch.setattr(pipeline_regions, "tool_build_gapmer_regions", unsupported)
    result = agentic_runner._run_planned_next_action_once(path)
    saved = json.loads(path.read_text())
    assert result["status"] == "needs_user_input"
    assert saved["pending_questions"] and saved["last_error"] is None
    assert saved["clarification"]["restart_stage"] == "intake"
    assert saved["active_runner"] is None
    assert "DNA gap" in saved["clarification"]["reason"]


def test_unplanned_branch_tool_cannot_advance_steric_tiling_state(tmp_path: Path) -> None:
    state_path = tmp_path / "run_state.json"
    state = {
        "version": "2",
        "status": "tiling_config_ready",
        "phase": "tiling_config_ready",
        "run_dir": str(tmp_path),
        "last_tool": "evaluate_step_output",
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")
    before = state_path.read_bytes()

    planning = pipeline_tools._derive_next_actions(state)
    assert planning["next_actions"][0]["tool"] == "tool_run_steric_tiling"
    assert "tool_run_gapmer_tiling" in planning["allowed_next_tools"]
    assert "restart_from_stage" not in planning["allowed_next_tools"]
    assert "restart_from_stage" not in [action["tool"] for action in planning["next_actions"]]

    ungrounded_restart = pipeline_tools.restart_from_stage(
        state_path=str(state_path), stage="steric_tiling",
        issue_summary="Try the same setup again.",
    )
    assert ungrounded_restart["error"] == "tool_not_allowed_in_current_state"
    assert state_path.read_bytes() == before

    rejected = pipeline_tools.tool_run_gapmer_tiling(state_path=str(state_path))
    assert rejected["status"] == "retryable_error"
    assert rejected["error"] == "tool_not_selected_by_current_plan"
    assert rejected["next_actions"][0]["tool"] == "tool_run_steric_tiling"
    assert state_path.read_bytes() == before


def test_existing_state_runs_planned_action_without_model_controller(tmp_path: Path, monkeypatch: Any) -> None:
    events = []
    state_path = tmp_path / "run_state.json"
    state = {
        "version": "2",
        "status": "goal_schema_ready",
        "phase": "goal_schema_ready",
        "run_dir": str(tmp_path),
        "last_tool": "evaluate_step_output",
        "planning": {},
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")

    def fake_derive(_state: dict[str, Any]) -> dict[str, Any]:
        return {
            "terminal_status": "in_progress",
            "next_actions": [{"tool": "tool_resolve_isoforms_and_sites"}],
            "allowed_next_tools": ["tool_resolve_isoforms_and_sites"],
        }

    def fake_resolve(*, state_path: str, **_kwargs: Any) -> dict[str, Any]:
        assert events[-1]["type"] == "tool_call"
        assert events[-1]["tool"] == "tool_resolve_isoforms_and_sites"
        payload = json.loads(Path(state_path).read_text(encoding="utf-8"))
        payload["status"] = "resolution_ready"
        payload["phase"] = "resolution_ready"
        payload["last_tool"] = "tool_resolve_isoforms_and_sites"
        Path(state_path).write_text(json.dumps(payload), encoding="utf-8")
        return {"status": "ok", "state_path": state_path, "run_dir": str(tmp_path)}

    def fail_controller(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("model controller should not be called for planned deterministic action")

    monkeypatch.setattr(agentic_runner, "_derive_next_actions", fake_derive)
    monkeypatch.setattr(pipeline_resolution, "tool_resolve_isoforms_and_sites", fake_resolve)
    monkeypatch.setattr(agentic_runner.Runner, "_run_sync", fail_controller)

    result = agentic_runner.run_agentic_pipeline(
        user_request="resolve test",
        existing_state_path=str(state_path),
        max_steps=1,
        event_callback=events.append,
    )

    assert result["deterministic_controller"] is True
    assert result["deterministic_tool"] == "tool_resolve_isoforms_and_sites"
    assert result["status"] == "in_progress"
    assert [event["type"] for event in events] == ["tool_call", "tool_result"]
    assert events[-1]["result"]["status"] == "ok"

    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert payload["active_runner"] is None
    assert payload["runner_history"][-2]["event"] == "started"
    assert payload["runner_history"][-1]["event"] == "finished"


def test_interrupted_planned_action_marks_recoverable_state(tmp_path: Path, monkeypatch: Any) -> None:
    events = []
    state_path = tmp_path / "run_state.json"
    state = {
        "version": "2",
        "status": "steric_expression_ready",
        "phase": "steric_expression_ready",
        "run_dir": str(tmp_path),
        "last_tool": "evaluate_step_output",
        "stage_attempts": {},
        "planning": {},
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")

    def fake_derive(_state: dict[str, Any]) -> dict[str, Any]:
        return {
            "terminal_status": "in_progress",
            "next_actions": [{"tool": "tool_run_splice_eval"}],
            "allowed_next_tools": ["tool_run_splice_eval"],
        }

    def fake_splice_eval(*, state_path: str, **_kwargs: Any) -> dict[str, Any]:
        raise KeyboardInterrupt()

    monkeypatch.setattr(agentic_runner, "_derive_next_actions", fake_derive)
    monkeypatch.setattr(pipeline_scoring, "tool_run_splice_eval", fake_splice_eval)

    with pytest.raises(KeyboardInterrupt):
        agentic_runner._run_planned_next_action_once(state_path, event_callback=events.append)

    assert [event["type"] for event in events] == ["tool_call", "tool_result"]
    assert events[-1]["result"]["status"] == "interrupted"

    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["phase"] == "controller_tool_failed"
    assert payload["active_runner"] is None
    assert payload["last_error"]["kind"] == "deterministic_tool_interrupted"
    assert payload["last_error"]["tool"] == "tool_run_splice_eval"

    planning = pipeline_tools._derive_next_actions(payload)
    assert planning["terminal_status"] == "in_progress"
    assert planning["next_actions"][0]["tool"] == "tool_run_splice_eval"


def test_deterministic_tool_exception_restarts_its_stage_once(tmp_path: Path) -> None:
    state = {
        "version": "2",
        "status": "failed",
        "phase": "controller_tool_failed",
        "run_dir": str(tmp_path),
        "last_tool": "evaluate_step_output",
        "last_error": {
            "kind": "deterministic_tool_exception",
            "tool": "tool_score_gapmer_uniqueness",
            "message": "unexpected implementation error",
        },
        "runner_history": [
            {
                "event": "failed",
                "status": "deterministic_tool_exception",
                "tool": "tool_score_gapmer_uniqueness",
            }
        ],
        "retry_policy": {"max_stage_retries": 1},
        "stage_attempts": {},
    }

    planning = pipeline_tools._derive_next_actions(state)

    assert planning["terminal_status"] == "in_progress"
    assert planning["next_actions"][0]["tool"] == "restart_from_stage"
    assert planning["next_actions"][0]["arguments"]["stage"] == "gapmer_scoring"

    state["runner_history"].append(dict(state["runner_history"][0]))
    exhausted = pipeline_tools._derive_next_actions(state)

    assert exhausted["terminal_status"] == "fatal"
    assert exhausted["stop_reason"] == "deterministic_tool_exception_retry_exhausted"


def test_unknown_atomic_error_retries_from_producer_metadata(
    tmp_path: Path,
) -> None:
    state = {
        "version": "2",
        "status": "failed",
        "phase": "tool_parse_goal_failed",
        "run_dir": str(tmp_path),
        "last_tool": "evaluate_step_output",
        "last_error": {
            "kind": "new_intake_validation_failure",
            "failed_tool": "tool_parse_goal_request",
            "stage": "intake",
            "message": "A schema-bound intake checker rejected the result.",
            "attempt": 1,
            "retryable": True,
        },
        "retry_policy": {"max_stage_retries": 1},
        "stage_attempts": {"intake": 1},
    }

    planning = pipeline_tools._derive_next_actions(state)

    assert planning["terminal_status"] == "in_progress"
    assert planning["next_actions"][0]["tool"] == "tool_parse_goal_request"
    assert planning["next_actions"][0]["arguments"]["force_rerun"] is True

    state["stage_attempts"]["intake"] = 2
    exhausted = pipeline_tools._derive_next_actions(state)

    assert exhausted["terminal_status"] == "fatal"
    assert exhausted["stop_reason"] == "intake_retry_exhausted"


def test_planned_action_follows_goal_dir_rename(tmp_path: Path, monkeypatch: Any) -> None:
    old_run = tmp_path / "goal_111_GOAL"
    agentic_dir = old_run / "agentic_111"
    agentic_dir.mkdir(parents=True)
    state_path = agentic_dir / "run_state.json"
    state = {
        "version": "2",
        "status": "initialized",
        "phase": "initialized",
        "run_dir": str(old_run),
        "last_tool": "evaluate_step_output",
        "events": [],
        "snapshot_seq": 0,
        "planning": {},
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")

    def fake_derive(_state: dict[str, Any]) -> dict[str, Any]:
        return {
            "terminal_status": "in_progress",
            "next_actions": [{"tool": "tool_parse_goal_request"}],
            "allowed_next_tools": ["tool_parse_goal_request"],
        }

    def fake_parse(*, state_path: str, **_kwargs: Any) -> dict[str, Any]:
        old_state = Path(state_path)
        source_run = old_state.parent.parent
        new_run = source_run.parent / "goal_111_MAPT"
        source_run.rename(new_run)
        new_state = new_run / old_state.parent.name / old_state.name
        payload = json.loads(new_state.read_text(encoding="utf-8"))
        payload["status"] = "intake_ready"
        payload["phase"] = "intake_ready"
        payload["run_dir"] = str(new_run)
        payload["last_tool"] = "tool_parse_goal_request"
        new_state.write_text(json.dumps(payload), encoding="utf-8")
        return {"status": "ok", "state_path": str(new_state), "run_dir": str(new_run)}

    monkeypatch.setattr(agentic_runner, "_derive_next_actions", fake_derive)
    monkeypatch.setattr(pipeline_request_intake, "tool_parse_goal_request", fake_parse)

    result = agentic_runner._run_planned_next_action_once(state_path)

    assert result is not None
    assert result["status"] != "fatal"
    assert "state_read_failed" not in str(result.get("error") or "")
    assert Path(result["state_path"]).is_file()
    assert Path(result["state_path"]).parent.parent.name == "goal_111_MAPT"
    assert not old_run.exists()
    assert (tmp_path / "goal_111_MAPT" / "agentic_111" / "run_state.json").is_file()
    assert not (tmp_path / "goal_111_GOAL").exists()

    inferred = agentic_runner._infer_status_from_state(state_path)
    assert inferred["status"] != "fatal"
    assert Path(inferred["state_path"]).parent.parent.name == "goal_111_MAPT"


def test_progress_signature_tracks_string_last_tool_and_active_runner(tmp_path: Path) -> None:
    state_path = tmp_path / "run_state.json"
    state_path.write_text(
        json.dumps(
            {
                "snapshot_seq": 7,
                "updated_at": "2026-08-02T00:00:00Z",
                "status": "steric_expression_ready",
                "phase": "steric_expression_ready",
                "last_tool": "tool_annotate_offtarget_expression",
                "tool_history": [
                    {"tool": "tool_annotate_offtarget_expression", "status": "ok"},
                ],
                "active_runner": {
                    "tool": "tool_run_splice_eval",
                    "pid": 12345,
                    "heartbeat_at": "2026-08-02T00:01:00Z",
                },
            }
        ),
        encoding="utf-8",
    )

    signature = pipeline_tools._agentic_progress_signature(str(state_path))

    assert signature is not None
    assert "tool_annotate_offtarget_expression" in signature
    assert "ok" in signature
    assert "tool_run_splice_eval" in signature
    assert 12345 in signature


def test_active_execution_tool_can_request_clarification(tmp_path: Path) -> None:
    state_path = tmp_path / "run_state.json"
    state = {
        "version": "2",
        "status": "preflight_ready",
        "phase": "preflight_ready",
        "run_dir": str(tmp_path),
        "last_tool": "evaluate_step_output",
        "active_runner": {
            "tool": "tool_materialize_region_constraints",
            "pid": 12345,
            "heartbeat_at": "2026-08-02T00:01:00Z",
        },
        "planning": {},
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")

    result = pipeline_tools.request_clarification(
        state_path=str(state_path),
        questions=["Which exact site should be targeted?"],
        reason="site_coordinates_missing",
        clarification_kind="goal_intake",
        restart_stage="intake",
    )

    assert result["status"] == "ok"
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert payload["status"] == "needs_user_input"
    assert payload["pending_questions"] == ["Which exact site should be targeted?"]


def test_fresh_controller_binds_all_tools_and_final_status_to_its_own_state(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agents import _build_function_schema

    run = tmp_path / "managed"
    answer = tmp_path / "outputs" / "answer_question.json"
    answer.parent.mkdir()
    answer.write_text('{"answer_summary": "There were six rows."}')
    original = answer.read_bytes()
    monkeypatch.setattr(pipeline_controller, "_make_managed_run_dir", lambda _: str(run))

    def dispatch(agent, *, input, **kwargs):
        canonical = Path(json.loads(input)["existing_state_path"])
        assert json.loads(canonical.read_text())["request"] == "Count the rows."
        tools = {tool.__name__: tool for tool in agent.tools}
        assert "initialize_run_state" not in tools
        for tool in tools.values():
            assert "state_path" not in _build_function_schema(tool)["parameters"]["properties"]
        assert tools["read_run_state"](state_path=str(answer))["state_path"] == str(canonical)
        # This run is awaiting intake. A tool may decline an out-of-order call.
        # The resulting controller text still cannot complete the run.
        tools["request_clarification"](state_path=str(answer), questions=["Which table?"], reason="Input needed.")
        spoofed = {"status": "run_complete", "state_path": str(answer), "error": "stale error"}
        return SimpleNamespace(final_output=spoofed, responses=[{"parsed": {"tool_calls": [
            {"name": "read_run_state", "arguments": {"state_path": str(answer)}}]}}])

    monkeypatch.setattr(agentic_runner.Runner, "_run_sync", dispatch)
    result = agentic_runner.run_agentic_pipeline(user_request="Count the rows.", max_steps=1)
    assert result["status"] == "in_progress"
    assert result["state_status"] == "initialized"
    assert "error" not in result
    assert result["controller_reported_state_path"] == str(answer)
    assert Path(result["state_path"]).is_relative_to(run)
    assert Path(result["agent_trace_path"]).parent == Path(result["state_path"]).parent
    assert not (answer.parent / "agent_trace.json").exists()
    assert answer.read_bytes() == original


def test_answer_artifact_cannot_be_resumed_as_a_run(tmp_path, monkeypatch):
    answer = tmp_path / "answer.json"
    answer.write_text('{"answer_summary": "There were six rows."}')
    original = answer.read_bytes()
    monkeypatch.setattr(agentic_runner.Runner, "_run_sync", lambda *_a, **_kw: pytest.fail("Invalid state"))
    result = agentic_runner.run_agentic_pipeline(user_request="Resume.", existing_state_path=str(answer))
    assert result["status"] == "fatal" and result["error"]["kind"] == "invalid_run_state"
    assert answer.read_bytes() == original


def test_simultaneous_new_runs_get_distinct_controller_states(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(pipeline_runtime, "managed_runs_root", lambda: tmp_path)
    monkeypatch.setattr(pipeline_tools.time, "time", lambda: 111)
    requests = ["First saved table", "Second saved table"]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(pipeline_tools.initialize_run_state, requests))
    assert all(result["status"] == "ok" for result in results)
    assert len({result["run_dir"] for result in results}) == 2
    for request, result in zip(requests, results):
        assert json.loads(Path(result["state_path"]).read_text())["request"] == request


def test_binding_keeps_tool_constraints_and_does_not_modify_shared_schemas(tmp_path):
    from agents import _build_function_schema

    def detail(state_path: str, field: str):
        return {"path": state_path, "field": field}

    detail._tool_parameters_schema = {
        "type": "object", "additionalProperties": False,
        "properties": {"state_path": {"type": "string"}, "field": {"enum": ["status", "phase"]}},
        "required": ["state_path", "field"],
    }
    bound = agentic_runner._RunController(str(tmp_path / "run_state.json"))._bind(detail)
    schema = _build_function_schema(bound)["parameters"]
    assert schema["properties"] == {"field": {"enum": ["status", "phase"]}}
    assert schema["required"] == ["field"]
    assert "state_path" in detail._tool_parameters_schema["properties"]
    assert bound(field="phase") == {"path": str(tmp_path / "run_state.json"), "field": "phase"}
