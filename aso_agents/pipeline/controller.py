"""Initialize a run and present a compact view of state and progress."""

import shutil
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import (
    checkpoints as checkpoint_store, clarifications as clarification_rules,
    design_goals as goal_preparation, exports as report_exports, planning as action_plan,
    recommendations as panel_review, runtime as runtime_services, stage as stage_control,
    state as run_state, task_graph as task_dependencies, tasks as task_results,
)
from .controller_policy import _is_execution_tool_name
from agents import function_tool
from aso_agents.provider_recovery import ProviderInterruption


def _make_managed_run_dir(structured_goal: Optional[Dict[str, Any]] = None) -> str:
    """Create a managed goal_* workspace under the repo runs directory."""
    gene = None
    if isinstance(structured_goal, dict):
        gene = structured_goal.get("gene_symbol") or structured_goal.get("gene_id")
    safe_gene = checkpoint_store._sanitize_run_dir_gene_label(gene)
    root = runtime_services.managed_runs_root()
    stamp = int(time.time())
    while True:
        run_dir = root / f"goal_{stamp}_{safe_gene}"
        try:
            run_dir.mkdir(parents=True)
            return str(run_dir)
        except FileExistsError:
            # Multiple CLI invocations can start in the same second.
            stamp = time.time_ns()


def _agentic_state_dir_for_run(run_dir: str, run_id: str) -> Path:
    return run_state._write_run_path(run_dir, run_id)


def _relocate_agentic_state_into_run_dir(
    state: Dict[str, Any],
    state_path: str,
    run_dir: str,
) -> str:
    """Move a top-level runs/agentic_* folder into the goal run dir when needed."""
    run_dir_text = str(run_dir or "").strip()
    state_path_text = str(state_path or "").strip()
    if not run_dir_text or not state_path_text:
        return state_path_text
    try:
        current_dir = run_state._state_path_to_obj(state_path_text).parent
        run_path = Path(run_dir_text).expanduser()
        if not run_path.is_absolute():
            run_path = (runtime_services._repo_root() / run_path).resolve()
        else:
            run_path = run_path.resolve(strict=False)
        current_resolved = current_dir.resolve(strict=False)
        dest_dir = run_state._write_run_path(run_path, current_dir.name)
        if current_resolved == dest_dir.resolve(strict=False):
            return str(current_resolved / "run_state.json")
        if current_resolved.parent == dest_dir.parent:
            return str(current_resolved / "run_state.json")
        if not current_dir.name.startswith("agentic_"):
            return state_path_text
        if dest_dir.exists():
            if dest_dir.resolve(strict=False) == current_resolved:
                return str(dest_dir / "run_state.json")
            return state_path_text
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(current_resolved), str(dest_dir))
        new_state_path = str(dest_dir / "run_state.json")
        rewritten = checkpoint_store._rewrite_path_prefix(state, str(current_resolved), str(dest_dir))
        if isinstance(rewritten, dict):
            state.clear()
            state.update(rewritten)
        state["run_dir"] = run_dir_text
        state["agentic_run_id"] = dest_dir.name
        run_state._event(
            state,
            "agentic_state_relocated",
            f"Moved agentic state into {run_path.name}/{dest_dir.name}.",
        )
        run_state._save_state(new_state_path, state, snapshot_reason="agentic_state_relocated")
        return new_state_path
    except Exception:
        return state_path_text


def _trusted_run_dir_override(value: Any) -> Tuple[str, str]:
    text = str(value or "").strip()
    if not text:
        return "", ""
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = runtime_services._repo_root() / candidate
    try:
        candidate = candidate.resolve(strict=False)
        runs_root = (runtime_services.managed_runs_root()).resolve(strict=False)
    except Exception:
        return "", text
    try:
        candidate.relative_to(runs_root)
    except ValueError:
        return "", str(candidate)
    if candidate == runs_root:
        return "", str(candidate)
    return str(candidate), ""


@function_tool
def initialize_run_state(
    request: str,
    skip_router: bool = False,
    skip_ensembl_check: bool = False,
    skip_shortlist: bool = False,
    router_max_steps: int = 25,
    router_log_tool_calls: bool = False,
    router_debug_dir: str = "",
    router_print_summary: bool = False,
    run_dir_override: str = "",
    design_objective_preseed: Any = None,
    request_envelope_preseed: Any = None,
) -> Dict[str, Any]:
    """Create a canonical run state file for agentic execution."""
    request_text = (request or "").strip()
    if not request_text:
        return {"status": "fatal_error", "error": "empty_request"}

    if router_max_steps < 1:
        router_max_steps = 1

    run_id = f"agentic_{int(time.time())}"
    run_dir_text, ignored_run_dir_override = _trusted_run_dir_override(run_dir_override)
    ignored_run_dir_override_reason = ""
    if run_dir_text and task_dependencies._request_text_is_analysis_only_artifact_request(request_text):
        ignored_run_dir_override = run_dir_text
        ignored_run_dir_override_reason = "artifact_analysis_input_run"
        run_dir_text = ""
    if run_dir_text:
        Path(run_dir_text).expanduser().mkdir(parents=True, exist_ok=True)
    else:
        run_dir_text = _make_managed_run_dir(None)
    state_dir = _agentic_state_dir_for_run(run_dir_text, run_id)
    state_path = state_dir / "run_state.json"
    if state_path.exists():
        return {
            "status": "fatal_error",
            "error": "run_state_exists",
            "state_path": str(state_path),
        }

    state: Dict[str, Any] = {
        "version": "2",
        "created_at": run_state._timestamp(),
        "updated_at": run_state._timestamp(),
        "status": "initialized",
        "phase": "initialized",
        "request": request_text,
        "flags": {
            "skip_router": bool(skip_router),
            "skip_shortlist": bool(skip_shortlist),
            "skip_ensembl_check": bool(skip_ensembl_check),
            "router_max_steps": int(router_max_steps),
            "router_log_tool_calls": bool(router_log_tool_calls),
            "router_debug_dir": (router_debug_dir or "").strip(),
            "router_print_summary": bool(router_print_summary),
        },
        "run_dir": run_dir_text or None,
        "agentic_run_id": run_id,
        "artifacts": {},
        "retry_policy": {
            "max_stage_retries": 1,
            "max_external_service_retries": 8,
        },
        "stage_attempts": {},
        "replay": {"commands": []},
        "events": [],
        "last_error": None,
        "clarification": {"isoform_scope_confirmed": False},
        "pending_questions": [],
        "clarification_qa_history": [],
        "pending_clarification_restart_stage": "",
        "pending_clarification_issue_summary": "",
        "invalidated_artifacts": [],
        "force_rerun_stages": [],
    }
    normalized_preseed = goal_preparation._normalized_design_objective_preseed(design_objective_preseed)
    if normalized_preseed:
        state["design_objective_preseed"] = deepcopy(normalized_preseed)
    if isinstance(request_envelope_preseed, dict) and request_envelope_preseed:
        state["request_envelope_preseed"] = deepcopy(
            request_envelope_preseed
        )
        state["request_envelope"] = deepcopy(request_envelope_preseed)
    if ignored_run_dir_override:
        state["ignored_run_dir_override"] = ignored_run_dir_override
        if ignored_run_dir_override_reason:
            state["ignored_run_dir_override_reason"] = ignored_run_dir_override_reason
        run_state._event(
            state,
            "initialized",
            (
                "Ignored run_dir_override because artifact-analysis requests must treat referenced runs as inputs."
                if ignored_run_dir_override_reason
                else "Ignored run_dir_override outside the managed runs directory."
            ),
            level="warning",
        )
    task_results._ensure_v2_request_metadata(state)
    run_state._mark_last_tool(state, "initialize_run_state", "ok")
    run_state._event(state, "initialized", "Run state created.")
    run_state._save_state(str(state_path), state, snapshot_reason="initialize")
    return {
        "status": "ok",
        "state_path": str(state_path),
        "state_dir": str(state_dir),
        "run_id": run_id,
        "run_dir": run_dir_text,
    }


def _trim_event_for_controller(event: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(event, dict):
        return None
    trimmed: Dict[str, Any] = {}
    for key in ("ts", "phase", "level"):
        value = event.get(key)
        if value not in (None, ""):
            trimmed[key] = value
    message = str(event.get("message") or "").strip()
    if message:
        if len(message) > 240:
            message = message[:240] + "... <truncated>"
        trimmed["message"] = message
    return trimmed or None


def _compact_error_for_controller(error: Any, *, depth: int = 0) -> Any:
    if not isinstance(error, dict):
        text = str(error or "").strip()
        return text[:600] if text else None

    compact: Dict[str, Any] = {}
    for key in (
        "kind",
        "message",
        "attempt",
        "max_stage_retries",
        "max_external_service_retries",
        "retryable_external_service",
        "external_service",
        "log_path",
        "hint",
    ):
        value = error.get(key)
        if value not in (None, "", [], {}):
            compact[key] = value

    service_errors = error.get("service_errors")
    if isinstance(service_errors, list) and service_errors:
        compact["service_errors"] = []
        for item in service_errors[:4]:
            if not isinstance(item, dict):
                continue
            service_item = {
                key: item.get(key)
                for key in ("task_id", "gene_symbol", "gene_id", "species")
                if item.get(key) not in (None, "")
            }
            detail = str(item.get("error") or "").strip()
            if detail:
                service_item["error"] = detail[:600]
            compact["service_errors"].append(service_item)

    blocking_errors = error.get("blocking_errors")
    if isinstance(blocking_errors, list) and blocking_errors:
        compact["blocking_errors"] = deepcopy(blocking_errors[:8])

    child_result = error.get("child_result")
    if isinstance(child_result, dict) and depth < 2:
        child_summary = {
            key: child_result.get(key)
            for key in (
                "status",
                "terminal_status",
                "stop_reason",
                "state_path",
                "run_dir",
            )
            if child_result.get(key) not in (None, "", [], {})
        }
        nested_error = _compact_error_for_controller(
            child_result.get("last_error") or child_result.get("error"),
            depth=depth + 1,
        )
        if nested_error not in (None, "", [], {}):
            child_summary["last_error"] = nested_error
        compact["child_result"] = child_summary

    return compact


def _compact_state_for_controller(state: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "version": state.get("version"),
        "created_at": state.get("created_at"),
        "updated_at": state.get("updated_at"),
        "status": state.get("status"),
        "phase": state.get("phase"),
        "run_dir": state.get("run_dir"),
        "request_id": state.get("request_id"),
        "request_mode": state.get("request_mode"),
        "response_mode": state.get("response_mode"),
        "workflow_name": state.get("workflow_name"),
        "current_task_id": state.get("current_task_id"),
        "last_tool": state.get("last_tool"),
        "last_error": _compact_error_for_controller(state.get("last_error")),
    }
    request_summary = str(state.get("request_summary") or "").strip()
    if request_summary:
        summary["request_summary"] = request_summary
    request_classifications = state.get("request_classifications")
    if isinstance(request_classifications, list) and request_classifications:
        summary["request_classifications"] = [str(item) for item in request_classifications[:8]]
    final_outputs = state.get("final_outputs")
    if isinstance(final_outputs, list) and final_outputs:
        compact_outputs: List[Any] = []
        for item in final_outputs[:8]:
            if isinstance(item, dict):
                compact_item = {
                    key: item.get(key)
                    for key in ("kind", "task_id", "label")
                    if item.get(key) not in (None, "")
                }
                compact_outputs.append(compact_item or item)
            else:
                compact_outputs.append(item)
        summary["final_outputs"] = compact_outputs
    task_statuses = state.get("task_statuses")
    if isinstance(task_statuses, dict) and task_statuses:
        compact_statuses: Dict[str, Any] = {}
        for task_id, payload in list(task_statuses.items())[:8]:
            if not isinstance(payload, dict):
                continue
            compact_statuses[str(task_id)] = {
                key: payload.get(key)
                for key in ("task_type", "status", "native")
                if payload.get(key) not in (None, "")
            }
        if compact_statuses:
            summary["task_statuses"] = compact_statuses
    task_graph = state.get("task_graph")
    if isinstance(task_graph, dict):
        tasks = task_graph.get("tasks")
        if isinstance(tasks, list) and tasks:
            summary["task_graph"] = {
                "task_ids": [
                    str(task.get("task_id") or "")
                    for task in tasks[:8]
                    if isinstance(task, dict) and str(task.get("task_id") or "").strip()
                ],
                "dependency_count": len(task_graph.get("dependencies") or []),
            }
    recovered_from_snapshot = state.get("_state_recovered_from_snapshot")
    if isinstance(recovered_from_snapshot, str) and recovered_from_snapshot.strip():
        summary["recovered_from_snapshot"] = recovered_from_snapshot.strip()
    pending_questions = state.get("pending_questions")
    if isinstance(pending_questions, list) and pending_questions:
        summary["pending_questions"] = [str(item) for item in pending_questions[:8]]
    clarification = state.get("clarification")
    if isinstance(clarification, dict) and clarification:
        compact_clarification = {}
        for key in ("kind", "reason", "restart_stage", "questions_count", "requested_at"):
            value = clarification.get(key)
            if value not in (None, ""):
                compact_clarification[key] = value
        if compact_clarification:
            summary["clarification"] = compact_clarification
    artifacts = state.get("artifacts")
    if isinstance(artifacts, dict):
        paths = artifacts.get("paths")
        if isinstance(paths, dict) and paths:
            summary["artifact_keys"] = sorted(str(key) for key in paths.keys())
    stage_attempts = state.get("stage_attempts")
    if isinstance(stage_attempts, dict) and stage_attempts:
        summary["stage_attempts"] = stage_attempts
    retry_policy = state.get("retry_policy")
    if isinstance(retry_policy, dict) and retry_policy:
        summary["retry_policy"] = retry_policy
    events = state.get("events")
    if isinstance(events, list) and events:
        trimmed_events = [
            item
            for item in (_trim_event_for_controller(event) for event in events[-4:])
            if isinstance(item, dict) and item
        ]
        if trimmed_events:
            summary["recent_events"] = trimmed_events
    tool_history = state.get("tool_history")
    if isinstance(tool_history, list) and tool_history:
        compact_history: List[Dict[str, Any]] = []
        for entry in tool_history[-6:]:
            if not isinstance(entry, dict):
                continue
            compact_entry = {}
            for key in ("ts", "tool", "status"):
                value = entry.get(key)
                if value not in (None, ""):
                    compact_entry[key] = value
            if compact_entry:
                compact_history.append(compact_entry)
        if compact_history:
            summary["recent_tool_history"] = compact_history
    return summary


@function_tool
def read_run_state(state_path: str) -> Dict[str, Any]:
    """Read and return a controller-oriented run state summary plus planning fields."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    planning = action_plan._derive_next_actions(state)
    compact_state = _compact_state_for_controller(state)
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "state": compact_state,
        "planning": planning,
        "terminal_status": planning.get("terminal_status"),
        "next_actions": planning.get("next_actions"),
        "allowed_next_tools": planning.get("allowed_next_tools"),
        "clarification_request": planning.get("clarification_request"),
        "pending_questions": planning.get("pending_questions"),
    }


@function_tool
def evaluate_step_output(
    state_path: str,
    issue_summary: str = "",
    force_branch: str = "",
) -> Dict[str, Any]:
    """Evaluate the most recent execution-step output and record branch recommendations."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    run_state._mark_last_tool(state, "evaluate_step_output", "started")

    history = state.get("tool_history") if isinstance(state.get("tool_history"), list) else []
    assessed_tool = ""
    for entry in reversed(history[:-1] if history else []):
        if not isinstance(entry, dict):
            continue
        tool = str(entry.get("tool") or "").strip()
        if _is_execution_tool_name(tool):
            assessed_tool = tool
            break
    if not assessed_tool:
        run_state._mark_last_tool(state, "evaluate_step_output", "fatal_error")
        run_state._event(state, "evaluation_failed", "No execution tool found to evaluate.", level="error")
        run_state._save_state(state_path, state, snapshot_reason="evaluation_failed")
        return {
            "status": "fatal_error",
            "error": "no_execution_tool_to_evaluate",
            "state_path": str(run_state._state_path_to_obj(state_path)),
        }

    run_dir_raw = state.get("run_dir")
    run_dir = run_dir_raw.strip() if isinstance(run_dir_raw, str) and run_dir_raw.strip() else ""
    artifacts: Dict[str, Any] = {}
    if run_dir:
        artifacts = run_state._discover_core_artifacts(run_dir)
        state["artifacts"] = artifacts

    status = str(state.get("status") or "").strip().lower()
    phase = str(state.get("phase") or "").strip().lower()
    last_error = state.get("last_error") if isinstance(state.get("last_error"), dict) else {}
    error_kind = str(last_error.get("kind") or "").strip()
    metadata_retry_tool, metadata_retry_stage = (
        stage_control._retry_target_from_error_metadata(last_error)
    )
    forced = str(force_branch or "").strip().lower()

    assessment = "ok"
    if status in {"needs_user_input", "awaiting_user_input"}:
        assessment = "needs_user_input"
    elif status == "failed" or phase.endswith("_failed"):
        assessment = "error"
    elif status == "completed":
        assessment = "complete"

    recommended_actions: List[Dict[str, Any]] = []

    def _recommend(tool: str, reason: str, arguments: Optional[Dict[str, Any]] = None) -> None:
        item: Dict[str, Any] = {"tool": tool, "reason": reason}
        if isinstance(arguments, dict) and arguments:
            item["arguments"] = arguments
        recommended_actions.append(item)

    summary = str(issue_summary or "").strip()
    if forced == "clarify":
        _recommend("request_clarification", "Forced clarification branch requested by controller.")
    elif forced == "restart":
        restart_stage = stage_control._restart_stage_for_tool(assessed_tool) or "resolution"
        _recommend(
            "restart_from_stage",
            "Forced restart branch requested by controller.",
            {
                "stage": restart_stage,
                "issue_summary": summary or f"Manual restart requested after evaluating {assessed_tool}.",
            },
        )
    elif forced == "retry":
        retry_tool = stage_control._retry_tool_for_error_kind(error_kind) or assessed_tool
        _recommend(
            retry_tool,
            "Forced retry branch requested by controller.",
            {"force_rerun": True, "issue_summary": summary or f"Retry requested after evaluating {assessed_tool}."},
        )
    elif assessment == "error":
        retry_tool = stage_control._retry_tool_for_error_kind(error_kind)
        if retry_tool:
            restart_stage = stage_control._restart_stage_for_tool(retry_tool) or "resolution"
            retry_stage = task_dependencies._normalize_restart_stage(restart_stage)
            can_retry = action_plan._stage_can_retry(state, retry_stage) if retry_stage else False
            if can_retry:
                _recommend(
                    retry_tool,
                    f"Retry recommended for {error_kind or assessed_tool}.",
                    {
                        "force_rerun": True,
                        "issue_summary": summary or f"Retrying after evaluation of {assessed_tool}.",
                    },
                )
            else:
                _recommend(
                    "restart_from_stage",
                    "Retry budget exhausted; restart from checkpoint.",
                    {
                        "stage": restart_stage,
                        "issue_summary": summary or f"Retry exhausted after {assessed_tool}; restarting from {restart_stage}.",
                    },
                )
        elif error_kind == "integrity_check_failed":
            blocking = (
                last_error.get("blocking_errors")
                if isinstance(last_error.get("blocking_errors"), list)
                else []
            )
            if "routing_missing_after_splice_eval" in blocking or "router_missing_when_expected" in blocking:
                _recommend("tool_build_routing_plan", "Integrity failure indicates routing must run.")
            elif "tiling_failed" in blocking:
                _recommend("tool_run_steric_tiling", "Integrity failure indicates tiling results must be regenerated.")
            else:
                _recommend("inspect_run_outputs", "Inspect artifacts to determine recovery path.")
        elif error_kind == "missing_reference_data":
            _recommend("inspect_run_outputs", "Missing references detected; inspect and provision required assets.")
        elif metadata_retry_tool and action_plan._stage_can_retry(
            state, metadata_retry_stage
        ):
            _recommend(
                metadata_retry_tool,
                "Retry the failed atomic stage using producer-owned retry metadata.",
                {
                    "force_rerun": True,
                    "issue_summary": summary
                    or str(last_error.get("message") or error_kind).strip(),
                },
            )
        else:
            _recommend("inspect_run_outputs", "Unknown failure state; inspect outputs before next action.")
    else:
        _recommend("read_run_state", "Evaluation complete; continue planner loop.")

    evaluation_payload: Dict[str, Any] = {
        "ts": run_state._timestamp(),
        "assessed_tool": assessed_tool,
        "state_status": status,
        "state_phase": phase,
        "assessment": assessment,
        "issue_summary": summary,
        "force_branch": forced,
        "error_kind": error_kind,
        "recommended_actions": recommended_actions,
    }
    if run_dir:
        evaluation_payload["run_dir"] = run_dir
    state["evaluation"] = evaluation_payload
    run_state._mark_last_tool(state, "evaluate_step_output", "ok")
    run_state._event(state, "evaluation", f"Evaluated output from {assessed_tool} with assessment={assessment}.")
    run_state._save_state(state_path, state, snapshot_reason="evaluate_step_output")
    planning = action_plan._derive_next_actions(state)
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir or None,
        "evaluation": evaluation_payload,
        "recommended_actions": recommended_actions,
        "planning": planning,
        "terminal_status": planning.get("terminal_status"),
        "next_actions": planning.get("next_actions"),
        "allowed_next_tools": planning.get("allowed_next_tools"),
    }


@function_tool
def finalize_run_state(state_path: str) -> Dict[str, Any]:
    """Finalize terminal run status from artifacts + integrity checks."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    run_state._mark_last_tool(state, "finalize_run_state", "started")
    run_dir = state.get("run_dir")
    if not isinstance(run_dir, str) or not run_dir.strip():
        run_state._mark_last_tool(state, "finalize_run_state", "fatal_error")
        run_state._save_state(state_path, state, snapshot_reason="finalize_missing_run_dir")
        return {"status": "fatal_error", "error": "missing_run_dir_in_state"}
    run_dir = run_dir.strip()
    runnable_task_ids = task_results._runnable_task_ids_for_state(state)
    if runnable_task_ids:
        state["last_error"] = None
        run_state._mark_last_tool(state, "finalize_run_state", "ok")
        run_state._event(
            state,
            "finalization_deferred",
            f"Finalization deferred; {len(runnable_task_ids)} task(s) remain runnable.",
        )
        run_state._save_state(state_path, state, snapshot_reason="finalize_deferred")
        return {
            "status": "ok",
            "terminal_status": "in_progress",
            "deferred": True,
            "reason": "runnable_tasks_remaining",
            "runnable_task_ids": runnable_task_ids,
            "state_path": str(run_state._state_path_to_obj(state_path)),
            "run_dir": run_dir,
        }
    panel_review._emit_v2_generated_design_artifacts(run_dir)
    flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
    skip_router = bool(flags.get("skip_router", False))
    artifacts = run_state._discover_core_artifacts(run_dir)
    integrity = checkpoint_store._extract_pipeline_integrity(run_dir, artifacts, skip_router=skip_router)
    blocking_outputs = integrity.get("blocking_errors") or []
    requested_outputs = report_exports._requested_output_paths(
        run_dir, (state.get("request_envelope") or {}).get("final_outputs"))
    if requested_outputs or any(error.startswith("requested_output_") for error in blocking_outputs):
        try:
            delivery = report_exports._materialize_requested_final_outputs(state, run_dir)
        except ProviderInterruption:
            raise
        except Exception as exc:
            delivery = {"ok": False, "error": str(exc)}
        state["requested_output_delivery"] = delivery
        # A writer can create files before execution or content validation
        # fails. Report their current physical state while retaining the
        # delivery failure and all independent scientific blockers.
        integrity = checkpoint_store._extract_pipeline_integrity(run_dir, artifacts, skip_router=skip_router)
        if not delivery.get("ok"):
            integrity["blocking_errors"].append("requested_output_delivery_failed")
            integrity["ok"] = False
    state["artifacts"] = artifacts
    state["integrity"] = integrity
    if integrity.get("ok"):
        state["status"] = "completed"
        state["phase"] = "pipeline_complete"
        state["last_error"] = None
        run_state._mark_last_tool(state, "finalize_run_state", "ok")
        run_state._event(state, "pipeline_complete", "Finalization succeeded; integrity checks passed.")
        run_state._save_state(state_path, state, snapshot_reason="finalize_complete")
        return {
            "status": "ok",
            "terminal_status": "run_complete",
            "state_path": str(run_state._state_path_to_obj(state_path)),
            "run_dir": run_dir,
            "integrity": integrity,
            "artifacts": artifacts,
        }
    blocking = integrity.get("blocking_errors") if isinstance(integrity.get("blocking_errors"), list) else []
    state["status"] = "failed"
    state["phase"] = "pipeline_failed"
    state["last_error"] = {"kind": "integrity_check_failed", "blocking_errors": blocking}
    run_state._mark_last_tool(state, "finalize_run_state", "retryable_error")
    run_state._event(state, "pipeline_failed", "Finalization failed; integrity checks did not pass.", level="error")
    run_state._save_state(state_path, state, snapshot_reason="finalize_failed")
    return {
        "status": "retryable_error",
        "terminal_status": "fatal",
        "error": "integrity_check_failed",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "integrity": integrity,
        "artifacts": artifacts,
    }


@function_tool
def restart_from_stage(
    state_path: str,
    stage: str,
    issue_summary: str,
) -> Dict[str, Any]:
    """Restart execution from a selected stage and invalidate downstream artifacts after recording an issue summary."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    disallowed = clarification_rules._reject_disallowed_tool_call(
        state_path=state_path,
        state=state,
        tool_name="restart_from_stage",
    )
    if isinstance(disallowed, dict):
        return disallowed

    restart_stage = task_dependencies._normalize_restart_stage(stage)
    if restart_stage not in set(task_dependencies._DAG_STAGE_ORDER + ["pipeline", "routing"]):
        return {"status": "fatal_error", "error": "invalid_restart_stage"}
    summary = str(issue_summary or "").strip()
    if not summary:
        summary = str(state.get("pending_clarification_issue_summary") or "").strip()
    if not summary:
        return {"status": "fatal_error", "error": "missing_issue_summary"}

    run_dir = state.get("run_dir")
    if not isinstance(run_dir, str) or not run_dir.strip():
        return {"status": "fatal_error", "error": "missing_run_dir_in_state"}
    run_dir = run_dir.strip()

    current_task_type = task_dependencies._current_task_type(state)
    restart_task_workflow = (
        restart_stage == "pipeline"
        and bool(current_task_type)
        and current_task_type != "design_new_asos"
    )
    if restart_task_workflow:
        from ..task_recovery import reset_task_and_dependents
        affected = reset_task_and_dependents(state, str(state.get("current_task_id") or ""))
        # A workbench task may consume earlier design/analysis outputs. Its
        # restart must not delete those inputs or enter the design-stage DAG.
        invalidation = {
            "status": "ok", "restart_stage": restart_stage,
            "issue_summary": summary, "reason": "manual_task_restart",
            "invalidated_task_ids": affected, "removed_paths": [],
            "missing_paths": [], "skipped_paths": [],
        }
        state.setdefault("invalidated_artifacts", []).append({"ts": run_state._timestamp(), **invalidation})
        state["last_issue_summary"] = summary
    else:
        invalidation = checkpoint_store._invalidate_downstream_outputs(
            state,
            run_dir=run_dir,
            restart_stage=restart_stage,
            issue_summary=summary,
            reason="manual_restart",
        )
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    clarification_rules._append_unique_force_stage(state, restart_stage)
    stage_attempts = state.get("stage_attempts")
    if isinstance(stage_attempts, dict):
        if restart_stage == "pipeline":
            stage_attempts.clear()
        else:
            restart_index = task_dependencies._DAG_STAGE_ORDER.index(restart_stage)
            downstream_stages = set(task_dependencies._DAG_STAGE_ORDER[restart_index:])
            for attempt_stage in list(stage_attempts):
                if task_dependencies._normalize_restart_stage(attempt_stage) in downstream_stages:
                    stage_attempts.pop(attempt_stage, None)

    if restart_stage == "intake":
        state["status"] = "initialized"
        state["phase"] = "restart_intake_pending"
        state["pending_questions"] = []
        state["clarification_queue"] = []
        state["blocked_task_ids"] = []
        state["task_validation"] = {}
        task_results._clear_intake_request_metadata_cache(state, run_dir)
    elif restart_stage == "resolution":
        state["status"] = "intake_ready"
        state["phase"] = "restart_resolution_pending"
    elif restart_stage == "preflight":
        state["status"] = "resolution_ready"
        state["phase"] = "restart_preflight_pending"
    elif restart_stage == "region_assembly":
        state["status"] = "preflight_ready"
        state["phase"] = "restart_region_assembly_pending"
    elif restart_stage == "steric_tiling":
        state["status"] = "region_assembly_ready"
        state["phase"] = "restart_steric_tiling_pending"
    elif restart_stage == "steric_scoring":
        state["status"] = "steric_tiling_ready"
        state["phase"] = "restart_steric_scoring_pending"
    elif restart_stage == "splice_eval":
        state["status"] = "steric_scoring_ready"
        state["phase"] = "restart_splice_eval_pending"
    elif restart_stage == "routing":
        state["status"] = "splice_eval_ready"
        state["phase"] = "restart_routing_pending"
    elif restart_stage == "gapmer_tiling":
        state["status"] = "routing_ready"
        state["phase"] = "restart_gapmer_tiling_pending"
    elif restart_stage == "gapmer_scoring":
        state["status"] = "gapmer_tiling_ready"
        state["phase"] = "restart_gapmer_scoring_pending"
    elif restart_stage == "report":
        composite_task_ids = [
            str(task.get("task_id") or "").strip()
            for task in task_results._task_graph_tasks(state)
            if str(task.get("task_type") or "").strip().lower() == "build_composite_report"
            and str(task.get("task_id") or "").strip()
        ]
        if composite_task_ids:
            task_statuses = state.get("task_statuses")
            if not isinstance(task_statuses, dict):
                task_statuses = {}
                state["task_statuses"] = task_statuses
            for task_id in composite_task_ids:
                entry = task_statuses.get(task_id)
                if not isinstance(entry, dict):
                    entry = {"task_type": "build_composite_report", "native": True}
                    task_statuses[task_id] = entry
                entry["status"] = "pending"
                entry["updated_at"] = run_state._timestamp()
            state["current_task_id"] = composite_task_ids[0]
            state["status"] = "request_parsed_ready"
            state["phase"] = "restart_report_pending"
        else:
            state["status"] = "gapmer_scoring_ready"
            state["phase"] = "restart_report_pending"
    elif restart_task_workflow:
        state["status"] = "request_parsed_ready"
        state["phase"] = "restart_task_pending"
    else:
        state["status"] = "resolution_ready"
        state["phase"] = "restart_pipeline_pending"
    state["pending_clarification_restart_stage"] = ""
    state["pending_clarification_issue_summary"] = ""
    state["last_error"] = None
    run_state._mark_last_tool(state, "restart_from_stage", "ok")
    run_state._event(
        state,
        state["phase"],
        f"Restart from {restart_stage} requested; invalidated {len(invalidation.get('removed_paths') or [])} artifacts.",
    )
    run_state._save_state(state_path, state, snapshot_reason=f"restart_{restart_stage}")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "restart_stage": restart_stage,
        "invalidation": invalidation,
    }


@function_tool
def inspect_run_outputs(state_path: str) -> Dict[str, Any]:
    """Inspect and summarize key artifacts generated for the current run."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    disallowed = clarification_rules._reject_disallowed_tool_call(
        state_path=state_path,
        state=state,
        tool_name="inspect_run_outputs",
    )
    if isinstance(disallowed, dict):
        return disallowed
    run_state._mark_last_tool(state, "inspect_run_outputs", "started")

    run_dir = state.get("run_dir")
    if not isinstance(run_dir, str) or not run_dir.strip():
        run_state._mark_last_tool(state, "inspect_run_outputs", "fatal_error")
        return {"status": "fatal_error", "error": "missing_run_dir_in_state"}
    run_dir = run_dir.strip()

    flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
    skip_router = bool(flags.get("skip_router", False))
    artifact_summary = run_state._discover_core_artifacts(run_dir)
    integrity = checkpoint_store._extract_pipeline_integrity(run_dir, artifact_summary, skip_router=skip_router)
    status_before = str(state.get("status") or "").strip().lower()
    phase_before = str(state.get("phase") or "").strip().lower()
    in_progress_run = status_before not in {"completed", "failed"} and not phase_before.endswith("_failed")
    completed = bool(integrity.get("ok"))
    state["artifacts"] = artifact_summary
    state["integrity"] = integrity
    if in_progress_run:
        state["status"] = status_before or state.get("status")
        state["phase"] = phase_before or state.get("phase")
        state["last_error"] = None
        run_state._mark_last_tool(state, "inspect_run_outputs", "ok")
    elif completed:
        state["phase"] = "pipeline_complete"
        state["status"] = "completed"
        state["last_error"] = None
        run_state._mark_last_tool(state, "inspect_run_outputs", "ok")
    else:
        state["phase"] = "pipeline_failed"
        state["status"] = "failed"
        state["last_error"] = {
            "kind": "integrity_check_failed",
            "blocking_errors": integrity.get("blocking_errors") or [],
        }
        run_state._mark_last_tool(state, "inspect_run_outputs", "retryable_error")
    run_state._event(state, "inspect", f"Artifact inspection complete (report_md={completed}).")
    planning = action_plan._derive_next_actions(state)
    state["planning"] = planning
    run_state._save_state(state_path, state, snapshot_reason="inspect")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "artifacts": artifact_summary,
        "integrity": integrity,
        "completed": completed,
        "planning": planning,
        "terminal_status": planning.get("terminal_status"),
        "next_actions": planning.get("next_actions"),
        "allowed_next_tools": planning.get("allowed_next_tools"),
        "clarification_request": planning.get("clarification_request"),
    }
