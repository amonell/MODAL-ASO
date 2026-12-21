import inspect
import json
import os
from pathlib import Path
import signal
import socket
from contextlib import contextmanager
from copy import copy
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable, Dict, Iterator, Optional

from agents import Runner
from .artifact_io import controller_json, file_sha256, json_sha256
from .chemistry_contracts import UnsupportedChemistryError
from .provider_recovery import ProviderInterruption, interrupt, interruptible_turn
from .review_limits import pipeline_window

from .pipeline_controller_agent import pipeline_controller_agent
from .pipeline_tools import (
    _derive_next_actions,
    _event,
    _is_execution_tool_name,
    _load_state,
    _record_clarification,
    _state_path_to_obj,
    read_run_state,
    request_clarification,
    submit_clarification_answers,
)


_DETERMINISTIC_CONTROLLER_TOOL_NAMES = {
    "apply_clarification_to_goal",
    "evaluate_step_output",
    "finalize_run_state",
    "inspect_run_outputs",
    "request_clarification",
    "restart_from_stage",
    "tool_analyze_artifact",
    "tool_annotate_offtarget_expression",
    "tool_answer_question",
    "tool_apply_gapmer_constraints",
    "tool_build_composite_report",
    "tool_build_gapmer_regions",
    "tool_build_report_payload",
    "tool_build_routing_plan",
    "tool_build_steric_regions",
    "tool_collect_steric_results",
    "tool_compare_aso_sets",
    "tool_derive_exploratory_steric_regions",
    "tool_download_reference_assets",
    "tool_emit_tiling_config",
    "tool_evaluate_existing_aso_set",
    "tool_execute_design_task",
    "tool_execute_route_goal",
    "tool_filter_steric_tiles",
    "tool_materialize_region_constraints",
    "tool_parse_goal_request",
    "tool_persist_run_outputs",
    "tool_reference_preflight",
    "tool_resolve_isoforms_and_sites",
    "tool_run_gapmer_tiling",
    "tool_run_sandbox_analysis",
    "tool_run_splice_eval",
    "tool_run_steric_tiling",
    "tool_score_gapmer_uniqueness",
    "tool_score_steric_uniqueness",
    "tool_summarize_routes",
    "tool_trace_filter_decisions",
    "tool_validate_goal_schema",
    "tool_write_aux_exports",
    "tool_write_markdown_report",
}


class _RunnerTerminationSignal(BaseException):
    def __init__(self, signum: int) -> None:
        self.signum = int(signum)
        super().__init__(f"received signal {self.signum}")


def _runner_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _append_runner_history(state: Dict[str, Any], entry: Dict[str, Any]) -> None:
    history = state.get("runner_history")
    if not isinstance(history, list):
        history = []
        state["runner_history"] = history
    history.append(entry)
    if len(history) > 200:
        del history[:-200]


def _live_state_path(state_path: Path | str) -> Path:
    """Return the current state file, following goal_*_GOAL renames when needed."""
    return _state_path_to_obj(str(state_path))


def _mutate_runner_state(
    state_path: Path,
    snapshot_reason: str,
    mutator: Callable[[Dict[str, Any]], None],
) -> None:
    live_path = _live_state_path(state_path)
    try:
        state = _load_state(str(live_path))
    except Exception:
        return
    if not isinstance(state, dict):
        return
    try:
        mutator(state)
        state["updated_at"] = _runner_timestamp()
        tmp_path = live_path.with_name(f".{live_path.name}.{os.getpid()}.{snapshot_reason}.tmp")
        try:
            tmp_path.write_text(controller_json(state), encoding="utf-8")
            os.replace(tmp_path, live_path)
        finally:
            tmp_path.unlink(missing_ok=True)
    except Exception:
        return


def _mark_deterministic_tool_started(state_path: Path, tool_name: str) -> None:
    now = _runner_timestamp()

    def _mutator(state: Dict[str, Any]) -> None:
        lease = {
            "status": "running",
            "tool": tool_name,
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "host": socket.gethostname(),
            "started_at": now,
            "heartbeat_at": now,
        }
        state["active_runner"] = lease
        _append_runner_history(state, {"event": "started", **lease})
        _event(state, "runner_active", f"Started deterministic tool {tool_name} with pid {os.getpid()}.")

    _mutate_runner_state(state_path, f"{tool_name}_started", _mutator)


def _mark_deterministic_tool_finished(state_path: Path, tool_name: str, result_status: str) -> None:
    now = _runner_timestamp()

    def _mutator(state: Dict[str, Any]) -> None:
        lease = state.get("active_runner") if isinstance(state.get("active_runner"), dict) else {}
        finished = {
            "event": "finished",
            "status": str(result_status or "unknown"),
            "tool": tool_name,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_at": lease.get("started_at") if isinstance(lease, dict) else None,
            "ended_at": now,
        }
        state["last_runner"] = finished
        state["active_runner"] = None
        _append_runner_history(state, finished)
        _event(state, "runner_idle", f"Finished deterministic tool {tool_name} with status {finished['status']}.")

    _mutate_runner_state(state_path, f"{tool_name}_finished", _mutator)


def _mark_deterministic_tool_failed(
    state_path: Path,
    tool_name: str,
    *,
    kind: str,
    message: str,
    status: str = "failed",
) -> None:
    now = _runner_timestamp()

    def _mutator(state: Dict[str, Any]) -> None:
        state["status"] = status
        state["phase"] = "controller_tool_failed"
        state["last_error"] = {
            "kind": kind,
            "tool": tool_name,
            "message": message,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "ts": now,
        }
        failed = {
            "event": "failed",
            "status": kind,
            "tool": tool_name,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "ended_at": now,
        }
        state["last_runner"] = failed
        state["active_runner"] = None
        _append_runner_history(state, failed)
        _event(state, "controller_tool_failed", f"Deterministic tool {tool_name} stopped: {message}", level="error")

    _mutate_runner_state(state_path, f"{tool_name}_{kind}", _mutator)


@contextmanager
def _termination_signal_guard() -> Iterator[None]:
    previous_handlers: Dict[int, Any] = {}

    def _handler(signum: int, _frame: Any) -> None:
        raise _RunnerTerminationSignal(signum)

    for signum in (getattr(signal, "SIGHUP", None), getattr(signal, "SIGTERM", None)):
        if not isinstance(signum, int):
            continue
        try:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, _handler)
        except Exception:
            previous_handlers.pop(signum, None)
    try:
        yield
    finally:
        for signum, previous in previous_handlers.items():
            try:
                signal.signal(signum, previous)
            except Exception:
                continue


def _parse_json_object(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            decoder = json.JSONDecoder()
            idx = 0
            objects: list = []
            text = value.strip()
            while idx < len(text):
                while idx < len(text) and text[idx].isspace():
                    idx += 1
                if idx >= len(text):
                    break
                try:
                    obj, end = decoder.raw_decode(text, idx)
                except Exception:
                    idx += 1
                    continue
                if isinstance(obj, dict):
                    objects.append(obj)
                idx = end
            if objects and isinstance(objects[-1], dict):
                recovered = dict(objects[-1])
                recovered.setdefault("raw_output", value)
                recovered.setdefault("json_recovered", True)
                return recovered
            return {"status": "fatal", "error": "controller_non_json_output", "raw_output": value}
        if isinstance(parsed, dict):
            return parsed
        return {"status": "fatal", "error": "controller_output_not_object", "raw_output": value}
    return {"status": "fatal", "error": f"controller_output_type_{type(value).__name__}"}


def _canonical_state_path(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    return str(_state_path_to_obj(value.strip()))


def _execute_tool(tool, name, arguments):
    """Route an unsupported requirement to the user through either dispatch path."""
    try:
        return tool(**arguments)
    except UnsupportedChemistryError as exc:
        if not _is_execution_tool_name(name):
            raise
        return _record_clarification(
            str(_live_state_path(arguments["state_path"])), from_execution=True,
            questions=[f"{exc.reason} Which chemistry or design requirement would you like to change?"],
            reason=exc.reason, context=exc.reason,
            clarification_kind="goal_intake", restart_stage="intake",
        )


def _controller_receipt(tool_name: str, result: Any) -> Any:
    """Leave persisted routing evidence out of the controller's chat history.

    The runner only dispatches the next allowed action. The tool's full return
    value remains available to direct callers, and the host reads the plan and
    per-goal results from the run state. Preserve errors and user questions.
    """
    if not isinstance(result, dict) or result.get("status") != "ok":
        return result
    persisted_field = {
        "tool_build_routing_plan": "planner_plan",
        "tool_execute_route_goal": "goal_result",
    }.get(tool_name)
    if not persisted_field or persisted_field not in result or not result.get("state_path"):
        return result
    return {key: value for key, value in result.items() if key != persisted_field}


class _RunController:
    """Bind every model-dispatched tool and its trace to this invocation's state."""

    def __init__(self, state_path: str):
        self.path = _live_state_path(state_path)
        self.last_call = None
        self.last_reply = None
        self.unchanged = 0
        self.agent = copy(pipeline_controller_agent)
        self.agent.tools = [self._bind(tool) for tool in pipeline_controller_agent.tools]
        self.agent.final_output_from_tool = self._verified_terminal

    def planning_context(self) -> Dict[str, Any]:
        """Use the public controller view of the current state, never the raw run file."""
        try:
            view = read_run_state(str(_live_state_path(self.path)))
        except ProviderInterruption:
            raise
        except (OSError, ValueError, KeyError, TypeError):
            # Keep a successful operation intact if the supplementary read
            # fails. The controller still has its explicit state tool.
            return {}
        if view.get("status") != "ok" or not isinstance(view.get("planning"), dict):
            return {}
        return {"planning": view["planning"], "controller_state": view.get("state")}

    def _verified_terminal(self, name: str, result: Any) -> Optional[str]:
        """Return a saved question to the caller or a verified final result."""
        if not isinstance(result, dict) or result.get("status") not in ("ok", "needs_user_input"):
            return None
        plan = result.get("planning")
        asking = (
            result.get("needs_user_input") is True or result.get("status") == "needs_user_input"
            or (isinstance(plan, dict) and plan.get("terminal_status") == "needs_user_input")
        )
        completed = (
            name == "finalize_run_state" and result.get("status") == "ok"
            and result.get("terminal_status") == "run_complete"
        )
        if not (asking or completed):
            return None
        path = _live_state_path(self.path)
        if _canonical_state_path(result.get("state_path")) != str(path):
            return None
        saved = _infer_status_from_state(path)
        if asking:
            # A tool can pause one part of a composite request while other
            # tasks remain runnable. Only the saved run-level plan can stop it.
            if (saved.get("status") != "needs_user_input" or not saved.get("pending_questions")
                    or (saved.get("planning") or {}).get("terminal_status") != "needs_user_input"):
                return None
            return json.dumps({
                "status": "needs_user_input", "terminal_status": "needs_user_input",
                "state_path": str(path), "pending_questions": saved["pending_questions"],
                "stop_reason": saved["planning"].get("stop_reason"),
            }, ensure_ascii=False)
        integrity = saved.get("integrity")
        if (saved.get("status") != "run_complete" or saved.get("state_status") != "completed"
                or saved.get("state_phase") != "pipeline_complete" or saved.get("pending_questions")
                or not isinstance(integrity, dict) or integrity.get("ok") is not True
                or integrity.get("blocking_errors")):
            return None
        # The caller rereads the canonical record for paths, planning, review
        # status, integrity and warnings, just as for a model-written reply.
        return json.dumps({
            "status": "run_complete", "terminal_status": "run_complete",
            "completion_source": "verified_run_state", "state_path": str(path),
            "run_dir": saved.get("run_dir"),
            "stop_reason": (saved.get("planning") or {}).get("stop_reason") or "integrity_ok",
        }, ensure_ascii=False)

    def _bind(self, tool: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
        signature = inspect.signature(tool)
        if "state_path" not in signature.parameters:
            @wraps(tool)
            def direct(*args, **kwargs):
                # A tool without a state file can still produce new evidence.
                self.unchanged = 0
                return tool(*args, **kwargs)
            return direct
        # An old automatic runner record may still exist after an interruption.
        # The model can request a saved question, never supply its content.
        bound = set(signature.parameters) if tool is request_clarification else {"state_path"}

        @wraps(tool)
        def invoke(**arguments: Any) -> Dict[str, Any]:
            current = _live_state_path(self.path)
            for key in bound:
                arguments.pop(key, None)
            arguments["state_path"] = str(current)
            previous = self._call_key(current, tool.__name__, arguments)
            if previous and previous == self.last_call and self.unchanged >= 3:
                interrupt("repeated_controller_action",
                          f"Paused before repeating {tool.__name__} a fourth time. Three identical "
                          "calls returned the same result without updating the saved state. "
                          "Check the last action and any missing input before resuming.")
            result = _execute_tool(tool, tool.__name__, arguments)
            # A host tool may move a legacy state into its managed run folder.
            if not current.exists() and isinstance(result, dict) and result.get("state_path"):
                self.path = _live_state_path(result["state_path"])
            if (isinstance(result, dict) and result.get("status") == "ok"
                    and "planning" not in result and "controller_state" not in result
                    and tool.__name__ not in {"read_run_state", "finalize_run_state"}):
                result = {**result, **self.planning_context()}
            receipt = _controller_receipt(tool.__name__, result)
            # Any saved progress, different arguments, intervening tool or
            # changed result resets the count. Keep no second copy of the output.
            after = self._call_key(current, tool.__name__, arguments)
            try:
                reply = json_sha256(receipt) if previous and previous == after else None
            except (TypeError, ValueError, OverflowError, RecursionError):
                reply = None
            if not reply:
                self.unchanged = 0
            elif previous == self.last_call and reply == self.last_reply:
                self.unchanged += 1
            else:
                self.unchanged = 1
            self.last_call, self.last_reply = previous, reply
            return receipt

        invoke.__signature__ = signature.replace(parameters=[
            param for name, param in signature.parameters.items() if name not in bound
        ])
        schema = getattr(tool, "_tool_parameters_schema", None)
        if schema is not None:
            invoke._tool_parameters_schema = {
                **schema,
                "properties": {key: value for key, value in schema["properties"].items() if key not in bound},
                "required": [key for key in schema.get("required", []) if key not in bound],
            }
        return invoke

    @staticmethod
    def _call_key(path, name, arguments):
        try:
            info = path.stat()
            # Some filesystems coalesce successive writes of the same size.
            # Hash small states too. Large pipeline records are atomically
            # replaced, so use their inode and timestamps without rereading
            # hundreds of megabytes for each request.
            state = file_sha256(path) if info.st_size <= 1024 * 1024 else None
            return (name, json_sha256(arguments), info.st_dev, info.st_ino, info.st_size,
                    info.st_mtime_ns, info.st_ctime_ns, state)
        except (OSError, TypeError, ValueError, OverflowError, RecursionError):
            return None


def _infer_status_from_state(state_path: Path) -> Dict[str, Any]:
    live_path = _live_state_path(state_path)
    try:
        payload = json.loads(live_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "fatal", "error": f"state_read_failed: {exc}"}
    if not isinstance(payload, dict):
        return {"status": "fatal", "error": "state_not_object"}

    state_status = str(payload.get("status") or "").strip().lower()
    run_dir = payload.get("run_dir")
    response: Dict[str, Any] = {
        "state_path": str(live_path),
        "run_dir": run_dir,
    }
    artifacts = payload.get("artifacts")
    if isinstance(artifacts, dict):
        paths = artifacts.get("paths")
        if isinstance(paths, dict):
            exists = artifacts.get("exists") if isinstance(artifacts.get("exists"), dict) else {}
            response["artifacts"] = {
                key: value
                for key, value in paths.items()
                if bool(exists.get(key))
            }
    planning = payload.get("planning")
    from .recommendation_status import completion_review, unfulfilled_panel_notice
    recommendation_review = completion_review(run_dir, response.get('artifacts'))
    if recommendation_review:
        response['recommendation_review'] = recommendation_review
    derived_planning: Dict[str, Any] = {}
    try:
        derived_planning = _derive_next_actions(payload)
    except Exception:
        derived_planning = {}
    if isinstance(derived_planning, dict) and derived_planning:
        planning = derived_planning
    if isinstance(planning, dict):
        response["planning"] = planning
    planning_terminal = (
        str(planning.get("terminal_status") or "").strip().lower()
        if isinstance(planning, dict)
        else ""
    )
    pending_questions = payload.get("pending_questions")
    if isinstance(pending_questions, list) and pending_questions:
        response["pending_questions"] = pending_questions
    state_phase = str(payload.get("phase") or "").strip().lower()
    response["state_status"] = state_status
    if state_phase:
        response["state_phase"] = state_phase
    replay = payload.get("replay")
    if isinstance(replay, dict):
        commands = replay.get("commands")
        if isinstance(commands, list):
            latest_logs: Dict[str, str] = {}
            for entry in commands:
                if not isinstance(entry, dict):
                    continue
                stage = entry.get("stage")
                log_path = entry.get("log_path")
                if isinstance(stage, str) and isinstance(log_path, str) and stage.strip() and log_path.strip():
                    latest_logs[stage] = log_path
            if latest_logs:
                response["logs"] = latest_logs
    if planning_terminal == "needs_user_input":
        response["status"] = "needs_user_input"
        return response
    if planning_terminal == "out_of_scope" or state_status == "out_of_scope":
        response["status"] = "out_of_scope"
        clarification = payload.get("clarification") if isinstance(payload.get("clarification"), dict) else {}
        reason = str(clarification.get("reason") or "").strip()
        if reason:
            response["reason"] = reason
        return response
    def failure(error):
        response["status"] = "fatal"
        response["error"] = error or "controller_failed"
        if isinstance(payload.get("integrity"), dict):
            response["integrity"] = payload.get("integrity")
        if message := unfulfilled_panel_notice(response):
            response["error"] = {**response["error"], "message": message}
        return response

    if planning_terminal == "fatal":
        return failure(payload.get("last_error"))
    if planning_terminal == "run_complete":
        response["status"] = "run_complete"
        if isinstance(payload.get("integrity"), dict):
            response["integrity"] = payload.get("integrity")
        return response
    if planning_terminal == "in_progress":
        response["status"] = "in_progress"
        return response
    if state_status == "completed":
        integrity = payload.get("integrity") if isinstance(payload.get("integrity"), dict) else None
        if integrity is not None:
            response["integrity"] = integrity
            if integrity.get("ok") is False:
                return failure({"kind": "integrity_check_failed", "blocking_errors": integrity.get("blocking_errors") or []})
        response["status"] = "run_complete"
        return response
    if state_status in {"intake_partial", "needs_user_input", "awaiting_user_input"}:
        response["status"] = "needs_user_input"
        return response
    if state_status in {"failed", "resolution_failed", "pipeline_failed", "intake_failed"}:
        return failure(payload.get("last_error"))
    if state_status in {"initialized", "intake_ready", "resolution_ready"}:
        response["status"] = "in_progress"
        return response
    response["status"] = "in_progress"
    return response


def _first_deterministic_action(planning: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    actions = planning.get("next_actions")
    if not isinstance(actions, list):
        return None
    allowed_raw = planning.get("allowed_next_tools")
    allowed = {
        str(item or "").strip()
        for item in allowed_raw
        if str(item or "").strip()
    } if isinstance(allowed_raw, list) else set()
    for item in actions:
        if not isinstance(item, dict):
            continue
        tool_name = str(item.get("tool") or "").strip()
        if not tool_name or tool_name not in _DETERMINISTIC_CONTROLLER_TOOL_NAMES:
            continue
        if allowed and tool_name not in allowed:
            continue
        arguments = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        if tool_name == "restart_from_stage" and not arguments:
            continue
        return item
    return None


def _provider_pause(state_path: Path, exc: ProviderInterruption, tool: str = "") -> Dict[str, Any]:
    # Keep the last durable planning state. Advancing it or assigning a stage
    # failure here would consume a scientific repair attempt on an empty turn.
    live_path = _live_state_path(state_path)
    if tool:
        _mark_deterministic_tool_finished(live_path, tool, "interrupted")
    result = _infer_status_from_state(live_path)
    from .review_limits import REASONS
    kind = "review_pause" if exc.reason in REASONS else "provider_interruption"
    interruption = {"kind": kind, "reason": exc.reason, "message": str(exc)}
    if exc.pause_batch:
        interruption["pause_batch"] = True
    if tool:
        interruption["tool"] = tool
    result.update(status="interrupted", state_path=str(live_path), interruption=interruption)
    return result


def _run_planned_next_action_once(
    state_path: Path,
    event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Optional[Dict[str, Any]]:
    state_path = _live_state_path(state_path)
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    planning = _derive_next_actions(payload)
    if not isinstance(planning, dict):
        return None
    terminal = str(planning.get("terminal_status") or "").strip().lower()
    if terminal and terminal != "in_progress":
        inferred = _infer_status_from_state(state_path)
        inferred["deterministic_controller"] = True
        return inferred
    action = _first_deterministic_action(planning)
    if not isinstance(action, dict):
        return None
    tool_name = str(action.get("tool") or "").strip()
    arguments = dict(action.get("arguments") if isinstance(action.get("arguments"), dict) else {})

    from . import pipeline_tools as tool_module

    tool = getattr(tool_module, tool_name, None)
    if not callable(tool):
        return None
    arguments["state_path"] = str(state_path)
    _mark_deterministic_tool_started(state_path, tool_name)
    Runner._emit_event(event_callback, {
        "type": "tool_call", "agent": "deterministic_planned_action",
        "tool": tool_name, "arguments": arguments,
    })
    tool_result: Any = {"status": "interrupted"}
    try:
        with _termination_signal_guard(), interruptible_turn():
            tool_result = _execute_tool(tool, tool_name, arguments)
    except ProviderInterruption as exc:
        return _provider_pause(state_path, exc, tool_name)
    except KeyboardInterrupt:
        live_path = _live_state_path(state_path)
        _mark_deterministic_tool_failed(
            live_path,
            tool_name,
            kind="deterministic_tool_interrupted",
            message="controller interrupted by KeyboardInterrupt",
        )
        raise
    except _RunnerTerminationSignal as exc:
        live_path = _live_state_path(state_path)
        _mark_deterministic_tool_failed(
            live_path,
            tool_name,
            kind="deterministic_tool_interrupted",
            message=f"controller received signal {exc.signum}",
        )
        raise KeyboardInterrupt(f"controller received signal {exc.signum}") from exc
    except Exception as exc:
        live_path = _live_state_path(state_path)
        tool_result = {"status": "error", "error": str(exc)}
        _mark_deterministic_tool_failed(
            live_path,
            tool_name,
            kind="deterministic_tool_exception",
            message=str(exc),
        )
        return {
            "status": "fatal",
            "state_path": str(live_path),
            "error": {
                "kind": "deterministic_tool_exception",
                "tool": tool_name,
                "message": str(exc),
            },
            "deterministic_controller": True,
            "deterministic_tool": tool_name,
        }
    finally:
        Runner._emit_event(event_callback, {
            "type": "tool_result", "agent": "deterministic_planned_action",
            "tool": tool_name, "arguments": arguments, "result": _controller_receipt(tool_name, tool_result),
        })
    if not isinstance(tool_result, dict):
        tool_result = {"status": "unknown", "raw_result": tool_result}
    tool_status = str(tool_result.get("status") or "").strip().lower()
    live_path = _live_state_path(str(tool_result.get("state_path") or state_path))
    _mark_deterministic_tool_finished(live_path, tool_name, tool_status or "unknown")
    result = _infer_status_from_state(live_path)
    if tool_status == "fatal_error":
        result["status"] = "fatal"
        result["error"] = tool_result
    result["deterministic_controller"] = True
    result["deterministic_tool"] = tool_name
    result["tool_result_status"] = tool_status or None
    result["state_path"] = str(live_path)
    if tool_result.get("run_dir"):
        result["run_dir"] = tool_result.get("run_dir")
    return result


def _write_decision_log(
    state_path: Path,
    controller_input: Dict[str, Any],
    responses: Any,
    final_output: Any,
) -> str:
    decision_log_path = state_path.parent / "decision_log.md"
    lines = [
        "# Agentic Decision Log",
        "",
        f"- controller_agent: {pipeline_controller_agent.name}",
        f"- state_path: {state_path}",
        "",
        "## Input",
        "```json",
        json.dumps(controller_input, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Tool Calls",
    ]
    response_list = responses if isinstance(responses, list) else []
    if not response_list:
        lines.append("- none")
    else:
        for idx, item in enumerate(response_list, start=1):
            parsed = item.get("parsed") if isinstance(item, dict) else None
            tool_calls = parsed.get("tool_calls") if isinstance(parsed, dict) else None
            if not isinstance(tool_calls, list) or not tool_calls:
                continue
            lines.append(f"### Step {idx}")
            for call in tool_calls:
                name = call.get("name")
                arguments = call.get("arguments")
                if isinstance(arguments, str):
                    arg_text = arguments
                else:
                    arg_text = json.dumps(arguments, ensure_ascii=False)
                lines.append(f"- `{name}` args: `{arg_text}`")
    lines.extend(
        [
            "",
            "## Final Output",
            "```json",
            json.dumps(final_output, ensure_ascii=False, indent=2)
            if not isinstance(final_output, str)
            else final_output,
            "```",
            "",
        ]
    )
    decision_log_path.write_text("\n".join(lines), encoding="utf-8")
    return str(decision_log_path)


@pipeline_window()
def run_agentic_pipeline(
    *,
    user_request: str,
    skip_router: bool = False,
    skip_ensembl_check: bool = False,
    skip_shortlist: bool = False,
    router_max_steps: int = 25,
    router_log_tool_calls: bool = False,
    router_debug_dir: Optional[str] = None,
    router_print_summary: bool = False,
    existing_state_path: Optional[str] = None,
    clarification_answers: Optional[list[Dict[str, Any]]] = None,
    clarification_answer_summary: str = "",
    max_steps: int = 120,
    event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    existing_state_path_resolved = _canonical_state_path(existing_state_path)

    use_planned_action = bool(existing_state_path_resolved or skip_shortlist)
    # State identity and CLI flags come from the caller, including on a fresh run.
    if not existing_state_path_resolved:
        from .pipeline_tools import initialize_run_state
        initialized = initialize_run_state(
            request=user_request, skip_router=skip_router,
            skip_ensembl_check=skip_ensembl_check, skip_shortlist=skip_shortlist,
            router_max_steps=router_max_steps, router_log_tool_calls=router_log_tool_calls,
            router_debug_dir=router_debug_dir or "", router_print_summary=router_print_summary,
        )
        if initialized.get("status") != "ok":
            return {"status": "fatal", "error": {"kind": "initialization_failed", "details": initialized}}
        existing_state_path_resolved = _canonical_state_path(initialized["state_path"])
    if existing_state_path_resolved:
        try:
            state = _load_state(existing_state_path_resolved)
        except (OSError, ValueError) as exc:
            return {"status": "fatal", "state_path": existing_state_path_resolved,
                    "error": {"kind": "invalid_run_state", "message": str(exc)}}
        if not isinstance(state, dict) or not (
            (state.get("phase") and state.get("status"))
            or (state.get("run_dir") and isinstance(state.get("flags"), dict))
        ):
            return {"status": "fatal", "state_path": existing_state_path_resolved,
                    "error": {"kind": "invalid_run_state", "message": "Provide the state file for the run to resume."}}
        saved_skip = (state.get("flags") or {}).get("skip_shortlist") is True
        if skip_shortlist and not saved_skip:
            def mark_skip(state):
                state.setdefault("flags", {})["skip_shortlist"] = True
            _mutate_runner_state(Path(existing_state_path_resolved), "skip_shortlist_requested", mark_skip)
            if (_load_state(existing_state_path_resolved).get("flags") or {}).get("skip_shortlist") is not True:
                return {"status": "fatal", "state_path": existing_state_path_resolved,
                        "error": {"kind": "skip_shortlist_not_recorded"}}
        skip_shortlist = bool(skip_shortlist or saved_skip)

    # Deterministically apply externally provided clarification answers before
    # controller execution so user input is not re-serialized by the LLM.
    if (
        existing_state_path_resolved
        and isinstance(clarification_answers, list)
        and clarification_answers
    ):
        submit_result = submit_clarification_answers(
            state_path=existing_state_path_resolved,
            answers=clarification_answers,
            from_caller=True,
            answer_summary=(clarification_answer_summary or "").strip(),
        )
        submit_status = str(submit_result.get("status") or "").strip().lower()
        if submit_status == "needs_user_input":
            return {
                **_infer_status_from_state(Path(existing_state_path_resolved)),
                **submit_result,
                "state_path": existing_state_path_resolved,
            }
        if submit_status != "ok":
            return {
                "status": "fatal",
                "error": {
                    "kind": "clarification_submit_failed",
                    "details": submit_result,
                },
                "state_path": existing_state_path_resolved,
            }
        if not clarification_answer_summary:
            clarification_answer_summary = "Clarification answers were pre-applied by runner."

    controller_input = {
        "request": user_request,
        "flags": {
            "skip_router": bool(skip_router),
            "skip_shortlist": bool(skip_shortlist),
            "skip_ensembl_check": bool(skip_ensembl_check),
            "router_max_steps": int(max(1, router_max_steps)),
            "router_log_tool_calls": bool(router_log_tool_calls),
            "router_debug_dir": (router_debug_dir or "").strip(),
            "router_print_summary": bool(router_print_summary),
        },
    }
    if existing_state_path_resolved:
        controller_input["existing_state_path"] = existing_state_path_resolved
    if clarification_answer_summary:
        controller_input["clarification_answer_summary"] = clarification_answer_summary

    if use_planned_action:
        deterministic = _run_planned_next_action_once(
            Path(existing_state_path_resolved), event_callback=event_callback,
        )
        if isinstance(deterministic, dict):
            deterministic.setdefault("controller_agent", "deterministic_planned_action")
            deterministic.setdefault("controller_steps", 0)
            return deterministic

    controller = _RunController(existing_state_path_resolved)
    try:
        with interruptible_turn():
            controller_input.update(controller.planning_context())
            run_result = Runner._run_sync(
                controller.agent,
                input=json.dumps(controller_input, ensure_ascii=False),
                max_steps=max_steps,
                event_callback=event_callback,
            )
    except ProviderInterruption as exc:
        return _provider_pause(controller.path, exc)
    parsed = _parse_json_object(run_result.final_output)
    parsed.setdefault("controller_agent", pipeline_controller_agent.name)
    parsed.setdefault("controller_steps", len(run_result.responses or []))

    resolved_state = _live_state_path(controller.path)
    state_path = str(resolved_state)
    reported = parsed.get("state_path")
    if isinstance(reported, str) and reported != state_path:
        parsed["controller_reported_state_path"] = reported
    parsed["state_path"] = state_path
    try:
        trace_path = resolved_state.parent / "agent_trace.json"
        trace_payload = {
            "trace_format": "compact_v1",
            "controller_input": controller_input,
            "controller_agent": pipeline_controller_agent.name,
            "controller_steps": len(run_result.responses or []),
            "responses": run_result.responses or [],
            "final_output": run_result.final_output,
        }
        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        parsed["agent_trace_path"] = str(trace_path)
        parsed["decision_log_path"] = _write_decision_log(
            resolved_state, controller_input, run_result.responses or [], run_result.final_output,
        )
    except (OSError, TypeError, ValueError) as exc:
        parsed["agent_trace_error"] = str(exc)
    parsed["controller_status_raw"] = parsed.get("status")
    for field in ("error", "run_dir", "artifacts", "pending_questions"):
        parsed.pop(field, None)
    parsed.update(_infer_status_from_state(resolved_state))
    return parsed
