"""Track task dependencies and collect completion or clarification from child runs."""

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifact_paths as input_paths, artifacts as file_inventory, checkpoints as checkpoint_store,
    clarifications as clarification_rules, contracts as request_contracts,
    goal_validation as goal_checks, provided_inputs, runtime as runtime_services,
    stage as stage_control, state as run_state, task_graph as task_dependencies,
)
from aso_agents.file_clarification import INPUT_REASON
from aso_agents.run_layout import ARTIFACTS_DIRNAME, CONTROLLER_DIRNAME, iter_run_path_candidates
from aso_agents.species_config import normalize_species


def _task_runtime_status_from_state(state: Dict[str, Any]) -> str:
    task_type = task_dependencies._current_task_type(state)
    if task_type and task_dependencies._task_is_logically_complete(state, task_type):
        return "completed"
    status = str(state.get("status") or "").strip().lower()
    phase = str(state.get("phase") or "").strip().lower()
    pending_questions = state.get("pending_questions")
    if isinstance(pending_questions, list) and pending_questions:
        return "blocked"
    if status in {"needs_user_input", "awaiting_user_input", "clarification_answers_ready"}:
        return "blocked"
    if status == "completed":
        return "completed"
    if status == "failed" or phase.endswith("_failed"):
        return "failed"
    if status == "initialized":
        return "pending"
    return "in_progress"


def _sync_task_runtime_from_state(state: Dict[str, Any]) -> None:
    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    tasks = task_graph.get("tasks") if isinstance(task_graph.get("tasks"), list) else []
    if not tasks:
        return
    task_statuses = state.get("task_statuses")
    if not isinstance(task_statuses, dict):
        task_statuses = {}
        state["task_statuses"] = task_statuses
    task_artifacts = state.get("task_artifacts")
    if not isinstance(task_artifacts, dict):
        task_artifacts = {}
        state["task_artifacts"] = task_artifacts

    current_task_id = str(state.get("current_task_id") or "").strip()
    known_task_ids = [
        str(task.get("task_id") or "").strip()
        for task in tasks
        if isinstance(task, dict) and str(task.get("task_id") or "").strip()
    ]
    if not current_task_id or current_task_id not in known_task_ids:
        current_task_id = known_task_ids[0] if known_task_ids else ""
        state["current_task_id"] = current_task_id

    runtime_status = _task_runtime_status_from_state(state)
    task_validation = state.get("task_validation") if isinstance(state.get("task_validation"), dict) else {}
    for task in tasks:
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        entry = task_statuses.get(task_id)
        if not isinstance(entry, dict):
            entry = {}
            task_statuses[task_id] = entry
        entry["task_type"] = str(task.get("task_type") or "").strip()
        entry["native"] = bool(task.get("native", True))
        validation_entry = task_validation.get(task_id) if isinstance(task_validation.get(task_id), dict) else {}
        validation_status = str(validation_entry.get("status") or "").strip().lower()
        entry_status = str(entry.get("status") or "").strip().lower()
        design_outcome = entry.get("design_outcome") if isinstance(entry.get("design_outcome"), dict) else {}
        completed_design_outcome = str(design_outcome.get("outcome_status") or "").strip().lower() in {
            "completed_with_candidates",
            "completed_no_candidates",
        }
        if entry_status == "completed" or completed_design_outcome:
            entry["status"] = "completed"
        elif validation_status in {"blocked", "invalid"}:
            entry["status"] = validation_status
        elif task_id == current_task_id:
            entry["status"] = runtime_status
        elif entry_status == "in_progress":
            entry["status"] = "pending"
        elif entry_status in {"blocked", "invalid"} and validation_status not in {"blocked", "invalid"}:
            entry["status"] = "pending"
        elif entry.get("status") in (None, ""):
            entry["status"] = "pending"
        entry["updated_at"] = run_state._timestamp()

    run_dir = state.get("run_dir")
    if isinstance(run_dir, str) and run_dir.strip() and current_task_id:
        # A status update uses file existence only. Stage decisions still
        # read the complete goal and evaluate the current stage markers.
        discovered = run_state._core_artifact_files(run_dir.strip())
        entry = task_artifacts.get(current_task_id)
        if not isinstance(entry, dict):
            entry = {}
            task_artifacts[current_task_id] = entry
        entry["run_dir"] = run_dir.strip()
        entry["paths"] = deepcopy(discovered.get("paths") if isinstance(discovered, dict) else {})
        entry["exists"] = deepcopy(discovered.get("exists") if isinstance(discovered, dict) else {})


def _sync_request_metadata_from_envelope(
    state: Dict[str, Any],
    request_envelope: Dict[str, Any],
) -> None:
    state["request_id"] = str(request_envelope.get("request_id") or state.get("request_id") or "").strip()
    state["request_mode"] = task_dependencies._normalize_request_mode(request_envelope.get("request_mode"))
    state["response_mode"] = task_dependencies._normalize_response_mode(request_envelope.get("response_mode"))
    state["workflow_name"] = str(request_envelope.get("workflow_name") or "design_new_asos").strip() or "design_new_asos"
    state["workflow_stage_order"] = task_dependencies._normalize_workflow_stage_order(
        request_envelope.get("workflow_stage_order"),
        state.get("workflow_name"),
    )
    state["request_summary"] = str(request_envelope.get("request_summary") or state.get("request_summary") or "").strip()
    state["request_classifications"] = task_dependencies._normalize_request_classifications(
        request_envelope.get("request_classifications"),
        request_envelope.get("structured_goal") if isinstance(request_envelope.get("structured_goal"), dict) else None,
    )
    state["final_outputs"] = request_contracts._normalize_final_outputs(
        request_envelope.get("final_outputs"),
        str((request_envelope.get("tasks") or [{}])[0].get("task_id") or "").strip(),
    )
    tasks = task_dependencies._normalize_request_tasks(
        request_envelope.get("tasks"),
        request_envelope.get("structured_goal") if isinstance(request_envelope.get("structured_goal"), dict) else None,
        request_envelope.get("default_context") if isinstance(request_envelope.get("default_context"), dict) else None,
    )
    task_ids = {
        str(task.get("task_id") or "").strip()
        for task in tasks
        if isinstance(task, dict) and str(task.get("task_id") or "").strip()
    }
    dependencies = request_contracts._normalize_request_dependencies(request_envelope.get("task_dependencies"), task_ids, tasks)
    state["task_graph"] = {"tasks": tasks, "dependencies": dependencies}
    task_statuses = state.get("task_statuses")
    if not isinstance(task_statuses, dict):
        task_statuses = {}
        state["task_statuses"] = task_statuses
    completed = {
        task_id for task_id, entry in task_statuses.items()
        if isinstance(entry, dict) and entry.get("status") == "completed"
    }
    if state.get("status") == "completed":
        completed.update(task_ids)
    validation = goal_checks._request_validation_summary(
        {**deepcopy(request_envelope), "tasks": deepcopy(tasks), "task_dependencies": deepcopy(dependencies)},
        completed_task_ids=completed,
    )
    merged_validation = deepcopy(validation.get("tasks") if isinstance(validation.get("tasks"), dict) else {})
    valid_task_id_order = [
        str(task.get("task_id") or "").strip()
        for task in tasks
        if isinstance(task, dict) and str(task.get("task_id") or "").strip()
    ]
    valid_task_ids = set(valid_task_id_order)
    existing_validation = state.get("task_validation") if isinstance(state.get("task_validation"), dict) else {}
    existing_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    clarification_queue_by_task: Dict[str, Dict[str, Any]] = {}
    blocked_task_ids: Set[str] = set(str(item) for item in (validation.get("blocked_task_ids") or []) if str(item).strip())
    invalid_task_ids: Set[str] = set(str(item) for item in (validation.get("invalid_task_ids") or []) if str(item).strip())

    def _queue_blocked_task(task_id: str, entry: Dict[str, Any]) -> None:
        issues = [str(item).strip() for item in (entry.get("issues") or []) if str(item).strip()]
        questions = clarification_rules._normalize_questions_input(entry.get("questions"))
        reason = str(entry.get("reason") or "").strip()
        clarification_queue_by_task[task_id] = {
            "task_id": task_id,
            "label": str(entry.get("label") or entry.get("task_type") or task_id).strip() or task_id,
            "missing_fields": issues,
            "questions": questions,
            "reason": reason or "task_context_missing",
        }

    for task_id_text, merged_entry in merged_validation.items():
        if not isinstance(merged_entry, dict):
            continue
        if str(merged_entry.get("status") or "").strip().lower() == "blocked":
            _queue_blocked_task(str(task_id_text or "").strip(), merged_entry)

    for task_id, entry in existing_validation.items():
        task_id_text = str(task_id or "").strip()
        if task_id_text not in valid_task_ids or not isinstance(entry, dict):
            continue
        runtime_status = str(entry.get("status") or "").strip().lower()
        if runtime_status not in {"blocked", "invalid"}:
            continue
        merged_entry = merged_validation.get(task_id_text) if isinstance(merged_validation.get(task_id_text), dict) else {}
        parsed_status = str(merged_entry.get("status") or "").strip().lower()
        active_runtime_clarification = bool(
            runtime_status == "blocked"
            and task_id_text == str(state.get("current_task_id") or "").strip()
            and clarification_rules._normalize_questions_input(state.get("pending_questions"))
        )
        # The latest LLM-parsed envelope is authoritative. Child-run blocks
        # are independently restored from task_artifacts below.
        if parsed_status not in {"blocked", "invalid"} and not active_runtime_clarification:
            continue
        merged_entry.update(deepcopy(entry))
        merged_entry["task_id"] = task_id_text
        merged_validation[task_id_text] = merged_entry
        if runtime_status == "invalid":
            invalid_task_ids.add(task_id_text)
            blocked_task_ids.discard(task_id_text)
        else:
            blocked_task_ids.add(task_id_text)
            invalid_task_ids.discard(task_id_text)
            _queue_blocked_task(task_id_text, merged_entry)

    for task_id, artifact_entry in existing_artifacts.items():
        task_id_text = str(task_id or "").strip()
        if task_id_text not in valid_task_ids or not isinstance(artifact_entry, dict):
            continue
        child_status = str(artifact_entry.get("child_status") or "").strip().lower()
        child_questions = clarification_rules._normalize_questions_input(artifact_entry.get("child_pending_questions"))
        if child_status != "needs_user_input" or not child_questions:
            continue
        merged_entry = (
            merged_validation.get(task_id_text)
            if isinstance(merged_validation.get(task_id_text), dict)
            else {"task_id": task_id_text}
        )
        merged_entry["status"] = "blocked"
        merged_entry["questions"] = child_questions
        merged_entry["reason"] = (
            str(merged_entry.get("reason") or "").strip()
            or "Child design run requires clarification before it can resume."
        )
        existing_issues = [str(item).strip() for item in (merged_entry.get("issues") or []) if str(item).strip()]
        if "child_design_clarification_needed" not in existing_issues:
            existing_issues.append("child_design_clarification_needed")
        merged_entry["issues"] = existing_issues
        merged_validation[task_id_text] = merged_entry
        blocked_task_ids.add(task_id_text)
        invalid_task_ids.discard(task_id_text)
        _queue_blocked_task(task_id_text, merged_entry)

    state["task_validation"] = merged_validation
    state["blocked_task_ids"] = [task_id for task_id in valid_task_id_order if task_id in blocked_task_ids]
    state["invalid_task_ids"] = [task_id for task_id in valid_task_id_order if task_id in invalid_task_ids]
    state["clarification_queue"] = [
        deepcopy(clarification_queue_by_task[task_id])
        for task_id in valid_task_id_order
        if task_id in clarification_queue_by_task
    ]
    state["task_contexts"] = {
        str(task.get("task_id") or "").strip(): deepcopy(task.get("context") if isinstance(task.get("context"), dict) else {})
        for task in tasks
        if isinstance(task, dict) and str(task.get("task_id") or "").strip()
    }
    task_artifacts = state.get("task_artifacts")
    if not isinstance(task_artifacts, dict):
        task_artifacts = {}
        state["task_artifacts"] = task_artifacts
    stale_task_ids = [task_id for task_id in list(task_statuses.keys()) if str(task_id) not in task_ids]
    for task_id in stale_task_ids:
        task_statuses.pop(task_id, None)
    stale_artifact_task_ids = [task_id for task_id in list(task_artifacts.keys()) if str(task_id) not in task_ids]
    for task_id in stale_artifact_task_ids:
        task_artifacts.pop(task_id, None)
    for task in tasks:
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        existing = task_statuses.get(task_id)
        if not isinstance(existing, dict):
            existing = {}
            task_statuses[task_id] = existing
        existing["task_type"] = str(task.get("task_type") or "").strip()
        existing["native"] = bool(task.get("native", True))
        existing.setdefault("status", "pending")
        task_artifacts.setdefault(task_id, {})
    current_task_id = str(state.get("current_task_id") or "").strip()
    if not current_task_id or current_task_id not in task_ids:
        preferred = ""
        blocked = set(str(item) for item in state.get("blocked_task_ids") or [])
        invalid = set(str(item) for item in state.get("invalid_task_ids") or [])
        for task in tasks:
            candidate = str(task.get("task_id") or "").strip()
            if candidate and candidate not in blocked and candidate not in invalid:
                preferred = candidate
                break
        state["current_task_id"] = preferred or (str(tasks[0].get("task_id") or "").strip() if tasks else "")
    sandbox_usage = state.get("sandbox_usage")
    if not isinstance(sandbox_usage, dict):
        sandbox_usage = {}
        state["sandbox_usage"] = sandbox_usage
    sandbox_usage.setdefault("used", False)
    sandbox_usage.setdefault("runs", [])
    _sync_task_runtime_from_state(state)
    state["active_task_ids"] = _runnable_task_ids_for_state(state)
    state["task_index"] = {
        "tasks": [
            {
                "task_id": str(task.get("task_id") or "").strip(),
                "task_type": str(task.get("task_type") or "").strip(),
                "label": str(task.get("label") or "").strip(),
                "status": str((task_statuses.get(str(task.get("task_id") or "").strip()) or {}).get("status") or "").strip(),
                "design_outcome": deepcopy(
                    (task_statuses.get(str(task.get("task_id") or "").strip()) or {}).get("design_outcome")
                )
                if isinstance((task_statuses.get(str(task.get("task_id") or "").strip()) or {}).get("design_outcome"), dict)
                else None,
                "depends_on": task_dependencies._task_depends_on(task),
                "context_summary": task_dependencies._task_context_label(task.get("context") if isinstance(task.get("context"), dict) else {}),
            }
            for task in tasks
            if isinstance(task, dict)
        ]
    }


def _ensure_v2_request_metadata(state: Dict[str, Any]) -> Dict[str, Any]:
    request_text = str(state.get("request") or "").strip()
    run_dir = state.get("run_dir")
    run_dir_text = run_dir.strip() if isinstance(run_dir, str) and run_dir.strip() else ""
    intake_reparse_pending = (
        str(state.get("status") or "").strip().lower() == "initialized"
        and str(state.get("phase") or "").strip().lower() == "restart_intake_pending"
        and str(state.get("last_tool") or "").strip() == "restart_from_stage"
    )
    goal_context = {} if intake_reparse_pending else stage_control._goal_payload_context(run_dir_text) if run_dir_text else {}
    final_payload = goal_context.get("final_payload") if isinstance(goal_context.get("final_payload"), dict) else {}
    structured_goal = goal_context.get("structured_goal") if isinstance(goal_context.get("structured_goal"), dict) else {}
    raw_envelope = {}
    if not intake_reparse_pending:
        raw_envelope = (
            state.get("request_envelope")
            if isinstance(state.get("request_envelope"), dict)
            else goal_context.get("request_envelope")
            if isinstance(goal_context.get("request_envelope"), dict)
            else final_payload.get("request_envelope")
            if isinstance(final_payload.get("request_envelope"), dict)
            else {}
        )
    request_id = str(state.get("request_id") or "").strip() or task_dependencies._default_request_id(request_text, run_dir_text)
    if not raw_envelope and not structured_goal:
        # A reviewed question may precede construction of any task graph. Keep
        # it pending across save/load instead of inventing a default workflow.
        awaiting_initial_envelope = (
            str(final_payload.get("status") or "").strip().lower() == "need_clarification"
            and bool(clarification_rules._normalize_questions_input(final_payload.get("questions")))
        )
        deterministic_envelope = {} if awaiting_initial_envelope else task_dependencies._deterministic_artifact_analysis_envelope(
            request_text=request_text,
            request_id=request_id,
        )
        if deterministic_envelope:
            raw_envelope = deterministic_envelope
        else:
            state["request_id"] = request_id
            state.update(
                {
                    "request_envelope": {},
                    "request_mode": "",
                    "response_mode": "",
                    "workflow_name": "",
                    "workflow_stage_order": [],
                    "request_summary": "",
                    "request_classifications": [],
                    "final_outputs": [],
                    "task_graph": {"tasks": [], "dependencies": []},
                    "task_validation": {},
                    "blocked_task_ids": [],
                    "invalid_task_ids": [],
                    "clarification_queue": [],
                    "task_contexts": {},
                    "task_statuses": {},
                    "task_artifacts": {},
                    "active_task_ids": [],
                    "task_index": {"tasks": []},
                    "current_task_id": "",
                }
            )
            return {}
    request_envelope = request_contracts._build_request_envelope(
        request_text=request_text,
        request_id=request_id,
        structured_goal=structured_goal,
        raw_envelope=raw_envelope,
        apply_runtime_projections=False,
    )
    state["request_envelope"] = deepcopy(request_envelope)
    _sync_request_metadata_from_envelope(state, request_envelope)
    return request_envelope


def _clear_intake_request_metadata_cache(state: Dict[str, Any], run_dir: str = "") -> None:
    from . import tiling as tiling_tools
    for key in (
        "request_envelope",
        "task_graph",
        "task_contexts",
        "task_statuses",
        "task_artifacts",
        "task_index",
        "active_task_ids",
        "current_task_id",
        "invalid_task_ids",
    ):
        state.pop(key, None)
    run_dir_text = str(run_dir or "").strip()
    if not run_dir_text:
        return
    run_path = Path(run_dir_text)
    try:
        context = tiling_tools._load_goal_context_from_run_dir(run_dir_text)
        payload = context["payload"] if isinstance(context.get("payload"), dict) else {}
        final_payload = context["final_payload"] if isinstance(context.get("final_payload"), dict) else {}
        structured_goal = context["structured_goal"] if isinstance(context.get("structured_goal"), dict) else {}
        if isinstance(payload, dict):
            payload.pop("request_envelope", None)
        if isinstance(final_payload, dict):
            final_payload.pop("request_envelope", None)
        checkpoint_store._save_goal_payload(run_dir_text, payload, structured_goal, final_payload)
    except Exception:
        pass
    try:
        for _envelope_path in iter_run_path_candidates(run_path, "request_envelope.json"):
            _envelope_path.unlink(missing_ok=True)
    except Exception:
        pass


def _runnable_task_ids_for_state(state: Dict[str, Any]) -> List[str]:
    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    tasks = task_graph.get("tasks") if isinstance(task_graph.get("tasks"), list) else []
    if not tasks:
        return []
    dependencies = (
        task_graph.get("dependencies")
        if isinstance(task_graph.get("dependencies"), list)
        else []
    )
    task_statuses = state.get("task_statuses") if isinstance(state.get("task_statuses"), dict) else {}
    task_validation = state.get("task_validation") if isinstance(state.get("task_validation"), dict) else {}
    dependency_map: Dict[str, Set[str]] = {}
    for item in dependencies:
        if not isinstance(item, dict):
            continue
        upstream = str(item.get("upstream_task_id") or "").strip()
        downstream = str(item.get("downstream_task_id") or "").strip()
        if not upstream or not downstream:
            continue
        dependency_map.setdefault(downstream, set()).add(upstream)
    completed = {
        str(task_id)
        for task_id, payload in task_statuses.items()
        if isinstance(payload, dict) and str(payload.get("status") or "").strip().lower() == "completed"
    }
    current_task_id = str(state.get("current_task_id") or "").strip()
    current_task_type = task_dependencies._task_type_for_id(state, current_task_id)
    if current_task_id and current_task_type and task_dependencies._task_is_logically_complete(state, current_task_type):
        completed.add(current_task_id)
    blocked_or_invalid = {
        str(task_id)
        for task_id, payload in task_validation.items()
        if isinstance(payload, dict) and str(payload.get("status") or "").strip().lower() in {"blocked", "invalid"}
    }
    runnable: List[str] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        status = (
            str((task_statuses.get(task_id) or {}).get("status") or "").strip().lower()
            if isinstance(task_statuses.get(task_id), dict)
            else ""
        )
        if status == "completed":
            continue
        validation_entry = task_validation.get(task_id) if isinstance(task_validation.get(task_id), dict) else {}
        validation_status = str(validation_entry.get("status") or "").strip().lower()
        if validation_status in {"blocked", "invalid"}:
            continue
        deps = dependency_map.get(task_id, set())
        task_type = task_dependencies._normalize_task_type_value(task.get("task_type"))
        if task_type == "build_composite_report":
            satisfiable = completed | blocked_or_invalid
            if deps and not deps.issubset(satisfiable):
                continue
        elif deps and not deps.issubset(completed):
            continue
        runnable.append(task_id)
    return runnable


def _current_task_payload(state: Dict[str, Any]) -> Dict[str, Any]:
    current_task_id = str(state.get("current_task_id") or "").strip()
    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    tasks = task_graph.get("tasks") if isinstance(task_graph.get("tasks"), list) else []
    for task in tasks:
        if isinstance(task, dict) and str(task.get("task_id") or "").strip() == current_task_id:
            return task
    return tasks[0] if tasks and isinstance(tasks[0], dict) else {}


def _task_payload_by_id(state: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    target = str(task_id or "").strip()
    if not target:
        return {}
    for task in _task_graph_tasks(state):
        if str(task.get("task_id") or "").strip() == target:
            return task
    return {}


def _task_scoped_request_envelope(
    request_envelope: Dict[str, Any],
    task: Dict[str, Any],
) -> Dict[str, Any]:
    scoped = deepcopy(request_envelope) if isinstance(request_envelope, dict) else {}
    task_copy = deepcopy(task) if isinstance(task, dict) else {}
    context = goal_checks._task_context_from_request_envelope(request_envelope, task_copy)
    scoped["task_context"] = deepcopy(context)
    scoped["active_task_id"] = str(task_copy.get("task_id") or "").strip()
    scoped["active_task_type"] = task_dependencies._normalize_task_type_value(task_copy.get("task_type"))
    scoped["tasks"] = [deepcopy(task_copy)] if task_copy else []
    scoped["task_dependencies"] = []
    scoped["final_outputs"] = request_contracts._task_scoped_final_outputs(
        scoped.get("final_outputs"),
        task_copy,
    )
    for field in task_dependencies._REQUEST_CONTEXT_SCALAR_FIELDS + task_dependencies._REQUEST_CONTEXT_COLLECTION_FIELDS:
        if field in scoped:
            scoped.pop(field, None)
    for field, value in context.items():
        if task_dependencies._context_value_present(value):
            scoped[field] = deepcopy(value)
    if isinstance(context.get("structured_goal"), dict) and context.get("structured_goal"):
        scoped["structured_goal"] = deepcopy(context.get("structured_goal"))
    return scoped


def _task_scoped_child_preseed_envelope(
    state: Dict[str, Any],
    runtime_request_envelope: Dict[str, Any],
    runtime_task: Dict[str, Any],
) -> Dict[str, Any]:
    from . import exports as report_exports
    task_id = str(runtime_task.get("task_id") or "").strip()
    canonical_envelope = (
        state.get("canonical_request_envelope")
        if isinstance(state.get("canonical_request_envelope"), dict)
        else {}
    )
    def scope_child(envelope: Dict[str, Any], task: Dict[str, Any]) -> Dict[str, Any]:
        scoped = _task_scoped_request_envelope(envelope, task)
        for output in scoped.get("final_outputs") or []:
            paths = report_exports._requested_output_paths(str(state.get("run_dir") or ""), [output])
            if len(paths) == 1:
                # Relative user filenames are rooted at the parent request, not
                # reinterpreted relative to each isolated child working directory.
                output["path"] = str(paths[0].resolve())
        return scoped

    for canonical_task in canonical_envelope.get("tasks") or []:
        if not isinstance(canonical_task, dict):
            continue
        canonical_task_id = str(canonical_task.get("task_id") or "").strip()
        source_ids = {
            str(item or "").strip()
            for item in canonical_task.get("merged_from_task_ids") or []
            if str(item or "").strip()
        }
        if task_id and (canonical_task_id == task_id or task_id in source_ids):
            return scope_child(
                canonical_envelope,
                canonical_task,
            )
    return scope_child(
        runtime_request_envelope,
        runtime_task,
    )


def _request_envelope_has_complete_design_goals(
    request_envelope: Dict[str, Any],
) -> bool:
    """Return whether every declared design task carries an audited goal."""

    tasks = (
        request_envelope.get("tasks")
        if isinstance(request_envelope.get("tasks"), list)
        else []
    )
    design_tasks = [
        task
        for task in tasks
        if isinstance(task, dict)
        and task_dependencies._normalize_task_type_value(task.get("task_type")) == "design_new_asos"
    ]
    if not design_tasks:
        return False
    return all(
        isinstance(goal_checks._task_context_from_request_envelope(request_envelope, task).get("structured_goal"), dict)
        and bool(goal_checks._task_context_from_request_envelope(request_envelope, task).get("structured_goal"))
        for task in design_tasks
    )


def _child_design_evidence_scope(
    task_request_envelope: Dict[str, Any],
    runtime_task: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return the parent-audited task and context used as child evidence.

    Runtime tasks may contain identifiers, chemistry recommendations, and
    filtering defaults added for execution. The scoped child preseed has
    already selected the canonical parent-audited task, so child request text
    must be rendered from that same snapshot rather than converting runtime
    projections into apparent user evidence.
    """

    scoped_tasks = (
        task_request_envelope.get("tasks")
        if isinstance(task_request_envelope.get("tasks"), list)
        else []
    )
    scoped_task = next(
        (deepcopy(item) for item in scoped_tasks if isinstance(item, dict)),
        deepcopy(runtime_task) if isinstance(runtime_task, dict) else {},
    )
    scoped_context = goal_checks._task_context_from_request_envelope(
        task_request_envelope,
        scoped_task,
    )
    return scoped_task, scoped_context


def _scoped_obligation_evidence(state: Dict[str, Any], task: Dict[str, Any]) -> Dict[str, Any]:
    """Carry original user evidence only when one design owns the parent scope.

    Child request prose is generated from a compiled task, so its field names
    cannot establish user-authored quantitative obligations. Multiple independent
    design tasks still require their existing separate scope resolution.
    """
    envelope = state.get("canonical_request_envelope") or state.get("request_envelope") or {}
    designs = [item for item in envelope.get("tasks") or [] if isinstance(item, dict)
               and task_dependencies._normalize_task_type_value(item.get("task_type")) == "design_new_asos"]
    task_id = str(task.get("task_id") or "")
    if len(designs) != 1 or not task_id or str(designs[0].get("task_id") or "") != task_id:
        return {}
    inherited = state.get("request_obligation_evidence")
    if (isinstance(inherited, dict) and inherited.get("task_id") == task_id
            and inherited.get("provenance") == "single_design_parent_request"):
        return deepcopy(inherited)
    request = str(state.get("request") or "")
    if not request.strip():
        return {}
    return {
        "provenance": "single_design_parent_request", "task_id": task_id,
        "original_request": request, "qa_history": deepcopy(clarification_rules._clarification_qa_history(state)),
    }


def _obligation_audit_source(state: Dict[str, Any], request: str, history: List[Dict[str, Any]]):
    evidence = state.get("request_obligation_evidence")
    preseed = state.get("request_envelope_preseed") or {}
    tasks = preseed.get("tasks") or []
    if (isinstance(evidence, dict) and evidence.get("provenance") == "single_design_parent_request"
            and len(tasks) == 1 and isinstance(tasks[0], dict)
            and tasks[0].get("task_type") == "design_new_asos"
            and tasks[0].get("task_id") == evidence.get("task_id")
            and isinstance(evidence.get("original_request"), str)
            and evidence["original_request"].strip()
            and isinstance(evidence.get("qa_history"), list)):
        # Answers to later child questions extend the original user evidence.
        combined = deepcopy(evidence["qa_history"])
        for item in history:
            if item not in combined:
                combined.append(deepcopy(item))
        return evidence["original_request"], combined
    return request, history


def _task_scoped_response_metadata(
    *,
    parent_request_text: Any,
    request_envelope: Dict[str, Any],
    task_context: Dict[str, Any],
) -> Dict[str, Any]:
    envelope = deepcopy(request_envelope) if isinstance(request_envelope, dict) else {}
    tasks = envelope.get("tasks") if isinstance(envelope.get("tasks"), list) else []
    active_task = tasks[0] if tasks and isinstance(tasks[0], dict) else {}
    label = str(active_task.get("label") or "").strip()
    task_type = task_dependencies._normalize_task_type_value(active_task.get("task_type") or envelope.get("active_task_type"))
    context = task_context if isinstance(task_context, dict) else {}

    parent_text = str(parent_request_text or "").strip()
    single_task_scope = (
        str(envelope.get("request_mode") or "").strip().lower()
        != "composite"
    )
    text_parts: List[str] = []
    if single_task_scope and parent_text:
        text_parts.append(parent_text)
    if label and label not in text_parts:
        text_parts.append(label)
    for field in ("question", "prompt", "query", "instruction", "analysis_instruction", "target_context"):
        value = context.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        text = value.strip()
        if text.lower() in " ".join(text_parts).lower():
            continue
        text_parts.append(text)

    scoped_text = "\n".join(text_parts).strip()
    if not scoped_text:
        scoped_text = str(envelope.get("request_summary") or envelope.get("request_text") or parent_request_text or "").strip()
    scoped_summary = label or str(envelope.get("request_summary") or scoped_text).strip()
    if task_type:
        envelope["active_task_type"] = task_type
    envelope["request_text"] = scoped_text
    envelope["request_summary"] = scoped_summary
    return {
        "request_text": scoped_text,
        "parent_request_text": parent_text,
        "request_summary": scoped_summary,
        "request_envelope": envelope,
        "title": scoped_summary or "ASO Workbench Output",
    }


def _task_context_compatible(source_context: Dict[str, Any], target_context: Dict[str, Any]) -> bool:
    if not isinstance(source_context, dict) or not isinstance(target_context, dict):
        return True
    for field in ("gene_symbol", "gene_id", "species", "transcript_id"):
        source_value = str(source_context.get(field) or "").strip().lower()
        target_value = str(target_context.get(field) or "").strip().lower()
        if source_value and target_value and source_value != target_value:
            return False
    return True


def _collect_task_artifact_run_dirs(
    state: Dict[str, Any],
    *,
    task_ids: List[str],
    target_context: Optional[Dict[str, Any]] = None,
) -> List[str]:
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    collected: List[str] = []
    fallback: List[str] = []
    target = target_context if isinstance(target_context, dict) else {}
    for task_id in task_ids:
        payload = _task_payload_by_id(state, task_id)
        if not payload:
            continue
        artifact_entry = task_artifacts.get(task_id) if isinstance(task_artifacts.get(task_id), dict) else {}
        run_dir_candidates = [
            artifact_entry.get("child_run_dir"),
            artifact_entry.get("run_dir"),
            artifact_entry.get("response_json"),
            artifact_entry.get("json"),
        ]
        for candidate in run_dir_candidates:
            path_text = str(candidate or "").strip()
            if not path_text:
                continue
            candidate_path = Path(path_text).expanduser()
            if candidate_path.is_file():
                candidate_path = candidate_path.parent
            if not candidate_path.exists():
                continue
            resolved = str(candidate_path.resolve())
            if _task_context_compatible(
                payload.get("context") if isinstance(payload.get("context"), dict) else {},
                target,
            ):
                collected.append(resolved)
            else:
                fallback.append(resolved)
    ordered: List[str] = []
    seen: Set[str] = set()
    for candidate in [*collected, *fallback]:
        if candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)
    return ordered


def _build_scoped_design_request_text(
    parent_request: str,
    task: Dict[str, Any],
    request_envelope: Dict[str, Any],
    parent_qa_history: Optional[List[Dict[str, str]]] = None,
    completed_dependency_results: Optional[List[Dict[str, Any]]] = None,
    direct_artifact_context: Optional[Dict[str, Any]] = None,
) -> str:
    context = goal_checks._task_context_from_request_envelope(request_envelope, task)
    inherited_transcript = str(context.get("transcript_id") or "").strip()
    inherited_lock = context.get("transcript_lock") if isinstance(context.get("transcript_lock"), dict) else {}
    authored_id_text = "\n".join([
        str(parent_request or ""),
        *(str(item.get("answer") or "") for item in parent_qa_history or [] if isinstance(item, dict)),
    ])
    # A planner's task context can contain a versioned reference that the user
    # never supplied. Attest such an inherited version against the installed
    # annotation before it is presented to a child as a scoped input. An
    # explicitly authored identifier remains untouched and is validated by
    # the normal requested-version path.
    if (inherited_transcript
            and inherited_transcript.split(".", 1)[0] not in authored_id_text
            and inherited_lock.get("source") not in {"user_artifact", "clarification_answers"}):
        from ..transcript_chooser_agent import local_reference_gene_transcripts
        try:
            reference_transcripts = local_reference_gene_transcripts(
                context.get("species") or "",
                gene_id=context.get("gene_id") or "",
                gene_symbol=context.get("gene_symbol") or "",
            )
        except (OSError, ValueError):
            reference_transcripts = []
        stable_id = inherited_transcript.split(".", 1)[0]
        attested = next(
            (str(item.get("versioned_id") or "") for item in reference_transcripts
            if str(item.get("id") or "") == stable_id), "",
        )
        goal_context = context.get("structured_goal")
        if isinstance(goal_context, dict):
            goal_context = deepcopy(goal_context)
            goal_context.pop("transcript_lock", None)
            goal_transcript = str(goal_context.get("transcript_id") or "")
            if goal_transcript.split(".", 1)[0] == stable_id:
                if attested:
                    goal_context["transcript_id"] = attested
                else:
                    goal_context.pop("transcript_id", None)
            for field in ("design_programs", "evaluation_targets"):
                records = goal_context.get(field)
                if not isinstance(records, list):
                    continue
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    recorded = str(record.get("transcript_id") or "")
                    if recorded.split(".", 1)[0] != stable_id:
                        continue
                    if attested:
                        record["transcript_id"] = attested
                    else:
                        record.pop("transcript_id", None)
            goal_context["transcript_policy"] = "agent_choice"
            context["structured_goal"] = goal_context
        if attested:
            context["transcript_id"] = attested
            context["transcript_policy"] = "agent_choice"
            context.pop("transcript_lock", None)
            context["transcript_reference_provenance"] = {
                "source": "installed_annotation", "user_locked": False,
                "version_attested": True,
            }
        else:
            context.pop("transcript_id", None)
            context.pop("transcript_lock", None)
            context["transcript_policy"] = "agent_choice"
            context["transcript_reference_provenance"] = {
                "source": "unattested_planner_context", "user_locked": False,
                "version_attested": False,
            }
    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    task_scope_text = json.dumps({"task": task, "context": context}, ensure_ascii=False, sort_keys=True, default=str)
    task_transcripts = {
        match.group(0).upper().split(".", 1)[0]
        for match in re.finditer(r"\bENST\d+(?:\.\d+)?\b", task_scope_text, flags=re.IGNORECASE)
    }
    target_gene = str(
        context.get("gene_symbol")
        or structured_goal.get("gene_symbol")
        or task.get("gene_symbol")
        or ""
    ).strip().lower()
    target_species = normalize_species(
        context.get("species")
        or structured_goal.get("species")
        or task.get("species")
        or ""
    )
    sibling_genes: Set[str] = set()
    for sibling_task in request_envelope.get("tasks") or []:
        if not isinstance(sibling_task, dict):
            continue
        sibling_context = goal_checks._task_context_from_request_envelope(request_envelope, sibling_task)
        sibling_structured_goal = (
            sibling_context.get("structured_goal")
            if isinstance(sibling_context.get("structured_goal"), dict)
            else {}
        )
        gene = str(
            sibling_context.get("gene_symbol")
            or sibling_structured_goal.get("gene_symbol")
            or sibling_task.get("gene_symbol")
            or ""
        ).strip().lower()
        if gene and gene != target_gene:
            sibling_genes.add(gene)

    def _mentions_token(text: str, token: str) -> bool:
        token = str(token or "").strip().lower()
        if not token:
            return False
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text))

    def _history_entry_is_task_relevant(entry: Dict[str, str]) -> bool:
        raw_text = f"{entry.get('question') or ''}\n{entry.get('answer') or ''}"
        lowered = re.sub(r"[_\-/]+", " ", raw_text.lower())
        mentioned_transcripts = {
            match.group(0).upper().split(".", 1)[0]
            for match in re.finditer(r"\bENST\d+(?:\.\d+)?\b", raw_text, flags=re.IGNORECASE)
        }
        if mentioned_transcripts and not (mentioned_transcripts & task_transcripts):
            return False
        if sibling_genes and target_gene:
            mentions_target_gene = _mentions_token(lowered, target_gene)
            if not mentions_target_gene and any(_mentions_token(lowered, gene) for gene in sibling_genes):
                return False
        if target_species == "mouse":
            mentions_human = _mentions_token(lowered, "human")
            mentions_mouse = _mentions_token(lowered, "mouse") or _mentions_token(lowered, "murine")
            if mentions_human and not mentions_mouse:
                return False
        elif target_species == "human":
            mentions_mouse = _mentions_token(lowered, "mouse") or _mentions_token(lowered, "murine")
            mentions_human = _mentions_token(lowered, "human")
            if mentions_mouse and not mentions_human:
                return False
        return True

    filtered_parent_qa_history = [
        deepcopy(entry)
        for entry in (parent_qa_history or [])
        if isinstance(entry, dict) and _history_entry_is_task_relevant(entry)
    ]
    task_payload = {
        "task_id": str(task.get("task_id") or "").strip(),
        "task_type": task_dependencies._normalize_task_type_value(task.get("task_type")),
        "label": str(task.get("label") or "").strip(),
        "context": context,
        "inputs": deepcopy(task.get("inputs") if isinstance(task.get("inputs"), list) else []),
        "outputs": deepcopy(task.get("outputs") if isinstance(task.get("outputs"), list) else []),
    }
    prompt_sections = [
        "Create a scoped ASO design run for exactly one task from a larger user request.",
        "Ignore sibling tasks, unrelated genes, and unrelated species.",
        "Preserve the user's stated design intent, biology, chemistry, and target scope when present.",
        "",
        "Scoped design task:",
        json.dumps(task_payload, ensure_ascii=False, indent=2),
    ]
    parent_request_text = str(parent_request or "").strip()
    if re.search(r"\breference\b", parent_request_text, flags=re.IGNORECASE) and re.search(
        r"\bdownload(?:ed|ing)?\b", parent_request_text,
        flags=re.IGNORECASE,
    ):
        prompt_sections.extend(
            [
                "",
                "Inherited execution preference:",
                "If this scoped task is blocked by downloadable missing reference assets, download them to the default location.",
            ]
        )
    if structured_goal:
        prompt_sections.append(
            "Treat context.structured_goal in the scoped design task as authoritative "
            "if it is compatible with the request."
        )
    artifact_context = (
        deepcopy(direct_artifact_context)
        if isinstance(direct_artifact_context, dict)
        and direct_artifact_context.get("entries")
        else {}
    )
    if artifact_context:
        prompt_sections.extend(
            [
                "",
                "Indexed direct-artifact context (authoritative source-backed task input):",
                json.dumps(artifact_context, ensure_ascii=False, indent=2),
                "Use facts present in these indexed source artifacts when constructing canonical "
                "structured-goal fields, and preserve the artifact path as provenance. Do not ask "
                "for a fact already present in an artifact excerpt or index. Treat stated source "
                "limitations as reporting constraints unless they prevent execution after configured "
                "reference resolution; do not invent missing content.",
            ]
        )
    dependency_results = [
        deepcopy(item)
        for item in (completed_dependency_results or [])
        if isinstance(item, dict)
    ]
    if dependency_results:
        prompt_sections.extend(
            [
                "",
                "Completed upstream dependency results (authoritative source-backed execution inputs):",
                json.dumps(dependency_results, ensure_ascii=False, indent=2),
                "Use supported facts from these declared upstream results when constructing canonical "
                "structured-goal fields, and preserve their evidence references. Do not ask for a fact "
                "that is already supplied by a completed dependency. When supplied reference metadata "
                "is sufficient for the configured pipeline to resolve sequence or annotations, proceed "
                "with that resolution and retain any source limitations for the report. Do not copy "
                "presentation-only prose into the structured goal or invent fields or facts.",
            ]
        )
    inherited_history = clarification_rules._render_request_workbench_history(filtered_parent_qa_history)
    if inherited_history != "(none)":
        prompt_sections.extend(
            [
                "",
                "Parent-level clarification history (authoritative inherited inputs):",
                inherited_history,
                "Apply every relevant answer to this scoped task. Do not ask any of these questions again. "
                "The history above has already been filtered to entries compatible with this task's gene, species, transcripts, and target scope.",
            ]
        )
    prompt_sections.extend(
        [
            "",
            "Run only this one design request. Do not merge in any other tasks from the original message.",
        ]
    )
    return "\n".join(prompt_sections).strip()


def _apply_clarification_request_to_state(
    state: Dict[str, Any],
    clarification_request: Dict[str, Any],
) -> None:
    questions = clarification_rules._normalize_questions_input(clarification_request.get("questions"))
    clarification = state.get("clarification")
    if not isinstance(clarification, dict):
        clarification = {"isoform_scope_confirmed": False}
        state["clarification"] = clarification
    clarification["kind"] = str(clarification_request.get("kind") or "general").strip().lower() or "general"
    clarification["reason"] = str(clarification_request.get("reason") or "").strip()
    clarification["restart_stage"] = (
        str(clarification_request.get("restart_stage") or "resolution").strip().lower() or "resolution"
    )
    clarification["requested_at"] = run_state._timestamp()
    clarification["questions_count"] = len(questions)
    for field in ("context", "why_this_matters", "recommendation"):
        text = str(clarification_request.get(field) or "").strip()
        if text:
            clarification[field] = text
        else:
            clarification.pop(field, None)
    suggested_answers = clarification_rules._normalize_text_items(clarification_request.get("suggested_answers"))
    if suggested_answers:
        clarification["suggested_answers"] = suggested_answers
    else:
        clarification.pop("suggested_answers", None)


def _block_v2_task_for_clarification(
    *,
    state: Dict[str, Any],
    state_path: str,
    tool_name: str,
    run_dir: str,
    task_id: str,
    questions: List[str],
    reason: str,
    missing_fields: Optional[List[str]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
    clarification_kind: str = "general",
    restart_stage: str = "intake",
    context: str = "",
    why_this_matters: str = "",
    recommendation: str = "",
    suggested_answers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from . import exports as report_exports
    normalized_questions = clarification_rules._normalize_questions_input(questions)
    if not normalized_questions:
        return {"status": "fatal_error", "error": "no_questions_provided"}
    normalized_suggested_answers = clarification_rules._normalize_text_items(suggested_answers)
    task_validation = state.get("task_validation")
    if not isinstance(task_validation, dict):
        task_validation = {}
        state["task_validation"] = task_validation
    task_payload = _task_payload_by_id(state, task_id)
    issues = task_dependencies._normalize_text_list(missing_fields)
    validation_entry = task_validation.get(task_id)
    if not isinstance(validation_entry, dict):
        validation_entry = {
            "task_id": task_id,
            "task_type": str(task_payload.get("task_type") or "").strip(),
            "label": str(task_payload.get("label") or task_id).strip() or task_id,
        }
        task_validation[task_id] = validation_entry
    validation_entry["status"] = "blocked"
    validation_entry["issues"] = issues
    validation_entry["missing_fields"] = issues
    validation_entry["questions"] = normalized_questions
    validation_entry["reason"] = str(reason or "task_clarification_required").strip() or "task_clarification_required"
    if normalized_suggested_answers:
        validation_entry["suggested_answers"] = normalized_suggested_answers
    else:
        validation_entry.pop("suggested_answers", None)

    task_statuses = state.get("task_statuses")
    if not isinstance(task_statuses, dict):
        task_statuses = {}
        state["task_statuses"] = task_statuses
    status_entry = task_statuses.get(task_id)
    if not isinstance(status_entry, dict):
        status_entry = {}
        task_statuses[task_id] = status_entry
    status_entry["task_type"] = str(task_payload.get("task_type") or status_entry.get("task_type") or "").strip()
    status_entry["native"] = bool(task_payload.get("native", True))
    status_entry["status"] = "blocked"
    status_entry["updated_at"] = run_state._timestamp()

    if isinstance(artifacts, dict) and artifacts:
        report_exports._store_task_artifacts(state, task_id, artifacts)

    state["blocked_task_ids"] = [
        str(task_key)
        for task_key, payload in task_validation.items()
        if isinstance(payload, dict) and str(payload.get("status") or "").strip().lower() == "blocked"
    ]
    blocked_set = set(state["blocked_task_ids"])
    state["clarification_queue"] = [
        {
            "task_id": str(task_key),
            "label": str(payload.get("label") or payload.get("task_type") or task_key).strip(),
            "missing_fields": task_dependencies._normalize_text_list(payload.get("missing_fields") or payload.get("issues")),
            "questions": clarification_rules._normalize_questions_input(payload.get("questions")),
            "reason": str(payload.get("reason") or "task_clarification_required").strip(),
            "suggested_answers": clarification_rules._normalize_text_items(payload.get("suggested_answers")),
        }
        for task_key, payload in task_validation.items()
        if isinstance(payload, dict) and str(task_key) in blocked_set
    ]
    state["pending_questions"] = list(normalized_questions)
    _apply_clarification_request_to_state(
        state,
        {
            "kind": clarification_kind,
            "reason": reason,
            "restart_stage": restart_stage,
            "context": context,
            "why_this_matters": why_this_matters,
            "recommendation": recommendation,
            "suggested_answers": normalized_suggested_answers,
            "questions": normalized_questions,
        },
    )
    state["status"] = "needs_user_input"
    state["phase"] = "task_waiting_for_clarification"
    state["last_error"] = None
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, tool_name, "ok")
    run_state._event(state, "task_waiting_for_clarification", f"Clarification required for task {task_id}.")
    run_state._save_state(state_path, state, snapshot_reason=f"{tool_name}_clarification_required")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "task_id": task_id,
        "needs_user_input": True,
        "pending_questions": normalized_questions,
        "questions": normalized_questions,
        "reason": reason,
        "suggested_answers": normalized_suggested_answers,
        "artifacts": artifacts or {},
    }


def _block_task_for_child_clarification(
    *,
    state: Dict[str, Any],
    task_id: str,
    questions: List[str],
    reason: str,
    child_state_path: str = "",
    child_run_dir: str = "",
    clarification_kind: str = "general",
    restart_stage: str = "resolution",
    context: str = "",
    why_this_matters: str = "",
    recommendation: str = "",
    suggested_answers: Optional[List[str]] = None,
) -> None:
    from . import exports as report_exports
    normalized_questions = clarification_rules._normalize_questions_input(questions)
    task_statuses = state.get("task_statuses")
    if not isinstance(task_statuses, dict):
        task_statuses = {}
        state["task_statuses"] = task_statuses
    task_entry = task_statuses.get(task_id)
    if not isinstance(task_entry, dict):
        task_entry = {}
        task_statuses[task_id] = task_entry
    task_entry["status"] = "blocked"
    task_entry["updated_at"] = run_state._timestamp()

    task_validation = state.get("task_validation")
    if not isinstance(task_validation, dict):
        task_validation = {}
        state["task_validation"] = task_validation
    validation_entry = task_validation.get(task_id)
    if not isinstance(validation_entry, dict):
        validation_entry = {"task_id": task_id}
        task_validation[task_id] = validation_entry
    validation_entry["status"] = "blocked"
    validation_entry["issues"] = ["child_design_clarification_needed"]
    validation_entry["questions"] = list(normalized_questions)
    validation_entry["reason"] = reason or "Child design run requires clarification before it can resume."

    artifact_update: Dict[str, Any] = {
        "child_state_path": str(child_state_path or "").strip() or None,
        "child_run_dir": str(child_run_dir or "").strip() or None,
        "child_pending_questions": list(normalized_questions),
        "child_status": "needs_user_input",
    }
    report_exports._store_task_artifacts(state, task_id, artifact_update)

    blocked_task_ids = [
        str(task_key)
        for task_key, payload in task_validation.items()
        if isinstance(payload, dict) and str(payload.get("status") or "").strip().lower() == "blocked"
    ]
    state["blocked_task_ids"] = blocked_task_ids
    clarification_queue = [
        deepcopy(payload)
        for task_key, payload in task_validation.items()
        if isinstance(payload, dict)
        and str(task_key or "").strip() in set(blocked_task_ids)
    ]
    for payload in clarification_queue:
        payload.setdefault("missing_fields", payload.get("issues") or [])
    state["clarification_queue"] = clarification_queue
    state["pending_questions"] = list(normalized_questions)
    _apply_clarification_request_to_state(
        state,
        {
            "kind": clarification_kind,
            "reason": reason,
            "restart_stage": restart_stage,
            "context": context,
            "why_this_matters": why_this_matters,
            "recommendation": recommendation,
            "suggested_answers": suggested_answers or [],
            "questions": normalized_questions,
        },
    )
    state["status"] = "needs_user_input"
    state["phase"] = "task_waiting_for_clarification"
    state["last_error"] = None


def _load_task_payload_by_type(state: Dict[str, Any], task_type: str, *, task_ids: Optional[Set[str]] = None) -> Dict[str, Any]:
    normalized = str(task_type or "").strip().lower()
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    for task in _task_graph_tasks(state):
        if not isinstance(task, dict):
            continue
        if str(task.get("task_type") or "").strip().lower() != normalized:
            continue
        task_id = str(task.get("task_id") or "").strip()
        if not task_id or (task_ids is not None and task_id not in task_ids):
            continue
        artifact_entry = task_artifacts.get(task_id)
        if not isinstance(artifact_entry, dict):
            if normalized == "evaluate_existing_aso_set":
                payload = _fallback_evaluate_existing_task_payload(state, task)
                if payload:
                    return payload
            continue
        json_path = artifact_entry.get("json") or artifact_entry.get("response_json")
        if not isinstance(json_path, str) or not Path(json_path).exists():
            if normalized == "evaluate_existing_aso_set":
                payload = _fallback_evaluate_existing_task_payload(state, task)
                if payload:
                    return payload
            continue
        try:
            payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        except Exception:
            if normalized == "evaluate_existing_aso_set":
                payload = _fallback_evaluate_existing_task_payload(state, task)
                if payload:
                    return payload
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def _find_completed_context_payload(completed_context: Dict[str, Any], task_type: str) -> Dict[str, Any]:
    payload = completed_context.get(task_type)
    return payload if isinstance(payload, dict) else {}


def _load_task_artifact_payload(artifact_entry: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(artifact_entry, dict):
        return {}
    json_path = (
        artifact_entry.get("json")
        or artifact_entry.get("response_json")
        or artifact_entry.get("result_json")
    )
    if not isinstance(json_path, str) or not Path(json_path).exists():
        return {}
    try:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    except Exception:
        return {"path": json_path}
    return payload if isinstance(payload, dict) else {"path": json_path}


def _completed_dependency_results_for_task(
    state: Dict[str, Any],
    task: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return direct, completed upstream results in a stable execution wrapper."""

    task_id = str(task.get("task_id") or "").strip()
    dependency_ids = list(task_dependencies._task_depends_on(task))
    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    for edge in task_graph.get("dependencies") or []:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("downstream_task_id") or "").strip() != task_id:
            continue
        upstream_id = str(edge.get("upstream_task_id") or "").strip()
        if upstream_id and upstream_id not in dependency_ids:
            dependency_ids.append(upstream_id)

    task_statuses = state.get("task_statuses") if isinstance(state.get("task_statuses"), dict) else {}
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    results: List[Dict[str, Any]] = []
    for upstream_id in dependency_ids:
        status_entry = task_statuses.get(upstream_id)
        if not isinstance(status_entry, dict) or str(status_entry.get("status") or "").strip().lower() != "completed":
            continue
        upstream_task = _task_payload_by_id(state, upstream_id)
        artifact_entry = task_artifacts.get(upstream_id)
        if not isinstance(upstream_task, dict) or not isinstance(artifact_entry, dict):
            continue
        output_payload = _load_task_artifact_payload(artifact_entry)
        if not output_payload:
            continue
        output_artifacts = {
            str(key): value
            for key, value in artifact_entry.items()
            if isinstance(value, str) and value.strip()
        }
        results.append(
            {
                "upstream_task_id": upstream_id,
                "task_type": task_dependencies._normalize_task_type_value(upstream_task.get("task_type")),
                "label": str(upstream_task.get("label") or "").strip(),
                "status": "completed",
                "output_payload": deepcopy(output_payload),
                "output_artifacts": output_artifacts,
            }
        )
    return results


def _report_summary_line(markdown_text: str) -> str:
    for raw_line in str(markdown_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        return line
    return ""


def _design_program_key_from_structured_goal(
    structured_goal: Optional[Dict[str, Any]],
    task_context: Optional[Dict[str, Any]] = None,
) -> str:
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    context = task_context if isinstance(task_context, dict) else {}
    design_programs = goal.get("design_programs") if isinstance(goal.get("design_programs"), list) else []
    modalities = {
        str(program.get("modality") or "").strip().lower()
        for program in design_programs
        if isinstance(program, dict) and str(program.get("modality") or "").strip()
    }
    intent = str(goal.get("intent") or "").strip().lower()
    if not intent:
        intent = str((context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}).get("design_intent") or "").strip().lower()
    mechanism = str((context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}).get("mechanism") or "").strip().lower()
    if "gapmer" in modalities or intent == "knockdown":
        return "gapmer_knockdown"
    if "steric" in modalities or intent == "splice_modulation" or mechanism == "steric_blocking":
        return "splice_switching"
    return ""


def _child_design_task_completed(artifact_entry: Dict[str, Any]) -> bool:
    if not isinstance(artifact_entry, dict):
        return False
    child_run_dir = str(artifact_entry.get("child_run_dir") or "").strip()
    if child_run_dir:
        report_md = run_state._run_path(child_run_dir, "report.md")
        report_html = run_state._run_path(child_run_dir, "report.html")
        if report_md.exists() and report_html.exists():
            return True
    child_state_path = str(artifact_entry.get("child_state_path") or "").strip()
    if child_state_path and Path(child_state_path).exists():
        try:
            child_state = json.loads(Path(child_state_path).read_text(encoding="utf-8"))
        except Exception:
            child_state = {}
        if isinstance(child_state, dict) and str(child_state.get("status") or "").strip().lower() == "completed":
            return True
    return False


def _fallback_design_task_payload(task: Dict[str, Any], artifact_entry: Dict[str, Any]) -> Dict[str, Any]:
    from . import outcomes as workflow_outcomes, recommendations as panel_review
    if not _child_design_task_completed(artifact_entry):
        return {}
    child_run_dir = str(artifact_entry.get("child_run_dir") or "").strip()
    if not child_run_dir:
        return {}
    task_context = deepcopy(task.get("context") if isinstance(task.get("context"), dict) else {})
    child_goal_context = stage_control._goal_payload_context(child_run_dir)
    child_structured_goal = (
        child_goal_context.get("structured_goal")
        if isinstance(child_goal_context.get("structured_goal"), dict)
        else {}
    )
    child_request_envelope = (
        child_goal_context.get("request_envelope")
        if isinstance(child_goal_context.get("request_envelope"), dict)
        else {}
    )
    child_artifacts = run_state._discover_core_artifacts(child_run_dir)
    child_integrity = checkpoint_store._extract_pipeline_integrity(
        child_run_dir,
        child_artifacts,
        skip_router=not stage_control._resolve_run_splice_router(child_run_dir),
    )
    if child_integrity.get("ok") is not True:
        # Recovery must obey the same delivery gate as ordinary child execution.
        # Report files alone do not establish a completed design task.
        return {}
    report_md_path = run_state._run_path(child_run_dir, "report.md")
    report_excerpt = file_inventory._artifact_excerpt(report_md_path, max_chars=2400) if report_md_path.exists() else ""
    child_status = str(artifact_entry.get("child_status") or "").strip() or "run_complete"
    child_state_path = str(artifact_entry.get("child_state_path") or "").strip()
    if child_state_path and Path(child_state_path).exists():
        try:
            child_state = json.loads(Path(child_state_path).read_text(encoding="utf-8"))
        except Exception:
            child_state = {}
        if isinstance(child_state, dict):
            child_status = str(child_state.get("status") or child_status).strip()
    generated_artifacts = panel_review._emit_v2_generated_design_artifacts(child_run_dir)
    design_outcome = workflow_outcomes._classify_design_outcome(
        child_run_dir=child_run_dir,
        task_context=task_context,
        child_status=child_status,
        generated_artifacts=generated_artifacts,
    )
    return {
        "task_type": "design_new_asos",
        "task_id": str(task.get("task_id") or "").strip(),
        "task_label": str(task.get("label") or "").strip(),
        "task_context": task_context,
        "child_status": child_status,
        "child_run_dir": child_run_dir,
        "child_state_path": child_state_path or None,
        "child_structured_goal": deepcopy(child_structured_goal),
        "child_request_envelope": deepcopy(child_request_envelope),
        "child_artifacts": deepcopy(child_artifacts),
        "child_integrity": deepcopy(child_integrity),
        "generated_artifacts": deepcopy(generated_artifacts),
        "design_outcome": deepcopy(design_outcome),
        "report_excerpt": report_excerpt,
    }


def _fallback_evaluate_existing_task_payload(
    state: Dict[str, Any],
    task: Dict[str, Any],
) -> Dict[str, Any]:
    from . import evaluation as set_evaluation
    task_id = str(task.get("task_id") or "").strip()
    task_type = str(task.get("task_type") or "").strip().lower()
    if task_type != "evaluate_existing_aso_set" or not task_id:
        return {}
    task_statuses = state.get("task_statuses") if isinstance(state.get("task_statuses"), dict) else {}
    task_entry = task_statuses.get(task_id) if isinstance(task_statuses.get(task_id), dict) else {}
    if str(task_entry.get("status") or "").strip().lower() != "completed":
        return {}
    request_envelope = state.get("request_envelope") if isinstance(state.get("request_envelope"), dict) else {}
    run_dir = str(state.get("run_dir") or "").strip()
    if not request_envelope or not run_dir:
        return {}
    task_request_envelope = _task_scoped_request_envelope(request_envelope, task)
    try:
        payload = set_evaluation._evaluate_existing_asos_payload(
            state=state,
            request_envelope=task_request_envelope,
            run_dir=run_dir,
            task_id=task_id,
        )
    except Exception:
        return {}
    if not isinstance(payload, dict) or payload.get("error"):
        return {}
    return payload


def _collect_completed_task_outputs(
    state: Dict[str, Any],
    *,
    exclude_task_id: str = "",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    completed_context: Dict[str, Any] = {}
    completed_tasks: List[Dict[str, Any]] = []
    single_by_type: Dict[str, Dict[str, Any]] = {}
    type_counts: Dict[str, int] = {}
    excluded = str(exclude_task_id or "").strip()
    for task in _task_graph_tasks(state):
        other_task_id = str(task.get("task_id") or "").strip()
        other_task_type = str(task.get("task_type") or "").strip().lower()
        if not other_task_id or other_task_id == excluded:
            continue
        artifact_entry = task_artifacts.get(other_task_id)
        if not isinstance(artifact_entry, dict):
            continue
        payload = _load_task_artifact_payload(artifact_entry)
        if other_task_type == "design_new_asos":
            refreshed_design_payload = _fallback_design_task_payload(task, artifact_entry)
            if refreshed_design_payload:
                if not isinstance(payload, dict):
                    payload = {}
                payload.update(refreshed_design_payload)
        elif not payload and other_task_type == "evaluate_existing_aso_set":
            payload = _fallback_evaluate_existing_task_payload(state, task)
        if not isinstance(payload, dict) or not payload:
            continue
        task_record = {
            "task_id": other_task_id,
            "task_type": other_task_type,
            "label": str(task.get("label") or "").strip(),
            "context": deepcopy(task.get("context") if isinstance(task.get("context"), dict) else {}),
            "payload": deepcopy(payload),
        }
        completed_tasks.append(task_record)
        completed_context[other_task_id] = payload
        type_counts[other_task_type] = int(type_counts.get(other_task_type) or 0) + 1
        single_by_type[other_task_type] = payload
    for task_type, count in type_counts.items():
        if count == 1 and isinstance(single_by_type.get(task_type), dict):
            completed_context[task_type] = single_by_type[task_type]
    return completed_context, completed_tasks


def _task_payloads_by_type(completed_tasks: List[Dict[str, Any]], task_type: str) -> List[Dict[str, Any]]:
    normalized = str(task_type or "").strip().lower()
    payloads: List[Dict[str, Any]] = []
    for item in completed_tasks:
        if not isinstance(item, dict):
            continue
        if str(item.get("task_type") or "").strip().lower() != normalized:
            continue
        payload = item.get("payload")
        if isinstance(payload, dict):
            payload_copy = deepcopy(payload)
            payload_copy.setdefault("task_id", item.get("task_id"))
            payload_copy.setdefault("task_label", item.get("label"))
            payloads.append(payload_copy)
    return payloads


def _build_deterministic_question_response(
    request_text: str,
    request_summary: str,
    completed_tasks: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    # A question requires its own scoped assessment. Do not substitute a fixed
    # chemistry answer based on keywords or a particular pair of modalities.
    # The caller uses the normal evidence-bound workbench response path.
    return None


def _design_outcome_summary_counts(design_payloads: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {
        "completed_with_candidates": 0,
        "completed_no_candidates": 0,
        "completed_missing_required_evidence": 0,
        "skipped": 0,
        "failed": 0,
        "unknown": 0,
    }
    for payload in design_payloads:
        outcome = payload.get("design_outcome") if isinstance(payload.get("design_outcome"), dict) else {}
        status = str(outcome.get("outcome_status") or "unknown").strip()
        counts[status if status in counts else "unknown"] = int(counts.get(status if status in counts else "unknown") or 0) + 1
    return counts


def _design_outputs_are_partial(design_payloads: List[Dict[str, Any]]) -> bool:
    complete_statuses = {"completed_with_candidates", "completed_no_candidates"}
    for payload in design_payloads:
        outcome = payload.get("design_outcome") if isinstance(payload.get("design_outcome"), dict) else {}
        if str(outcome.get("outcome_status") or "").strip() not in complete_statuses:
            return True
    return False


def _build_deterministic_composite_response(
    request_envelope: Dict[str, Any],
    completed_context: Dict[str, Any],
    completed_tasks: Optional[List[Dict[str, Any]]] = None,
    blocked_tasks: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    completed_task_list = completed_tasks if isinstance(completed_tasks, list) else []
    from ..reference_report_projection import metric_evaluation_response
    reference_response = metric_evaluation_response(completed_task_list, blocked_tasks or [], request_envelope)
    if reference_response:
        return reference_response
    comparison_payloads = _task_payloads_by_type(completed_task_list, "compare_aso_sets")
    contracted = [payload for payload in comparison_payloads
                  if isinstance(payload.get("pooled_ranking_contract"), dict)]
    if len(contracted) == 1 and len(comparison_payloads) == 1 and not blocked_tasks:
        # The comparison table and narrative share one deterministic result.
        # Free-form synthesis must not reinterpret a user-specified rank rule.
        from ..pooled_report import render_pooled_report
        comparison = contracted[0]
        rows = comparison.get("pooled_ranked_observations") or []
        contract = comparison["pooled_ranking_contract"]
        markdown = render_pooled_report(rows, contract)
        return {
            "answer_summary": f"Ranked {sum(bool(row.get('eligible')) for row in rows)} of {len(rows)} pooled ASO observations.",
            "markdown": markdown,
            "assumptions": [],
            "limitations": ["Sequence-metric rank is not an efficacy prediction."],
            "evidence_refs": [str(item.get("artifact_path")) for item in comparison.get("sets") or []
                              if item.get("artifact_path")],
            "suggested_followups": [],
            "pooled_ranking_contract": deepcopy(contract),
            "pooled_ranked_observations": deepcopy(rows),
        }
    filter_trace_payloads = _task_payloads_by_type(completed_task_list, "trace_filter_decisions")
    evaluation_payload = _find_completed_context_payload(completed_context, "evaluate_existing_aso_set")
    design_payloads: List[Dict[str, Any]] = []
    seen_design_keys: Set[str] = set()
    for payload in _task_payloads_by_type(completed_task_list, "design_new_asos"):
        design_key = str(payload.get("child_run_dir") or payload.get("task_id") or "").strip()
        if not design_key or design_key in seen_design_keys:
            continue
        seen_design_keys.add(design_key)
        design_payloads.append(payload)
    # A completed comparison of distinct submitted physical sets already has a
    # source-backed per-molecule response. Do not wrap it in the older
    # supplied-versus-generated summary, whose counts can describe only one
    # upstream evaluation task and imply a generated set the user never asked for.
    if (not design_payloads and not filter_trace_payloads and not blocked_tasks
            and len(comparison_payloads) == 1
            and all(str(task.get("task_type") or "").strip().lower()
                    in {"evaluate_existing_aso_set", "compare_aso_sets"}
                    for task in completed_task_list if isinstance(task, dict))):
        assessment = comparison_payloads[0].get("comparison_assessment") or {}
        if (isinstance(assessment, dict) and isinstance(assessment.get("submitted_set_evidence"), list)
                and assessment["submitted_set_evidence"] and assessment.get("markdown")):
            return {key: deepcopy(assessment.get(key)) for key in (
                "answer_summary", "markdown", "assumptions", "limitations", "evidence_refs",
                "suggested_followups", "submitted_set_evidence")}
    other_completed_work = any(
        str(task.get("task_type") or "").strip().lower() != "design_new_asos"
        for task in completed_task_list
        if isinstance(task, dict)
    )
    if not comparison_payloads and not filter_trace_payloads:
        if not design_payloads:
            return None
        # A design-only summary drops completed analyses in a mixed request.
        # Keep the generic composition path responsible for every task result.
        if other_completed_work:
            return None
        markdown_lines: List[str] = ["## Designed Runs"]
        evidence_refs: List[str] = []
        outcome_summaries: List[Dict[str, Any]] = []
        for payload in design_payloads:
            label = str(payload.get("task_label") or payload.get("task_id") or "design task").strip()
            child_run_dir = str(payload.get("child_run_dir") or "").strip()
            task_context = payload.get("task_context") if isinstance(payload.get("task_context"), dict) else {}
            child_structured_goal = payload.get("child_structured_goal") if isinstance(payload.get("child_structured_goal"), dict) else {}
            gene = str(child_structured_goal.get("gene_symbol") or child_structured_goal.get("gene_id") or task_context.get("gene_symbol") or "").strip()
            species = str(child_structured_goal.get("species") or task_context.get("species") or "").strip()
            scope_bits = [bit for bit in (gene, species) if bit]
            scope_text = f" ({' / '.join(scope_bits)})" if scope_bits else ""
            outcome = payload.get("design_outcome") if isinstance(payload.get("design_outcome"), dict) else {}
            outcome_status = str(outcome.get("outcome_status") or "unknown").strip()
            candidate_count = int(outcome.get("candidate_count") or 0)
            unique_sequence_count = int(outcome.get("unique_sequence_count") or 0)
            missing_evidence = outcome.get("missing_required_evidence") if isinstance(outcome.get("missing_required_evidence"), list) else []
            no_candidate_reason = str(outcome.get("no_candidate_reason") or "").strip()
            failure_reason = str(outcome.get("failure_reason") or "").strip()
            line = (
                f"- {label}{scope_text}: {outcome_status}; "
                f"{candidate_count} candidate row(s), {unique_sequence_count} unique sequence(s)"
            )
            if missing_evidence:
                line += f"; missing evidence: {', '.join(str(item) for item in missing_evidence)}"
            if no_candidate_reason:
                line += f"; reason: {no_candidate_reason}"
            if failure_reason:
                line += f"; failure: {failure_reason}"
            if child_run_dir:
                line += f"; child run `{child_run_dir}`"
            markdown_lines.append(line + ".")
            outcome_summaries.append(
                {
                    "task_id": payload.get("task_id"),
                    "label": label,
                    "gene": gene,
                    "child_run_dir": child_run_dir,
                    "design_outcome": deepcopy(outcome),
                }
            )
            if child_run_dir and child_run_dir not in evidence_refs:
                evidence_refs.append(child_run_dir)
        blocked_entries = blocked_tasks if isinstance(blocked_tasks, list) else []
        if blocked_entries:
            markdown_lines.extend(["", "## Still Blocked"])
            for item in blocked_entries:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label") or item.get("task_id") or "task").strip()
                reason = str(item.get("reason") or "additional context required").strip()
                questions = item.get("questions") if isinstance(item.get("questions"), list) else []
                question_text = f" Question: {questions[0]}" if questions else ""
                markdown_lines.append(f"- {label}: {reason}.{question_text}")
        counts = _design_outcome_summary_counts(design_payloads)
        answer_parts = [
            f"{counts.get('completed_with_candidates', 0)} design run(s) produced candidates",
            f"{counts.get('completed_no_candidates', 0)} produced no candidates",
            f"{counts.get('completed_missing_required_evidence', 0)} are missing required evidence",
            f"{counts.get('skipped', 0)} were skipped",
            f"{counts.get('failed', 0)} failed",
        ]
        if blocked_entries:
            answer_parts.append(f"{len(blocked_entries)} task(s) remain blocked")
        answer_summary = "; ".join(answer_parts) + "."
        limitations: List[str] = []
        if blocked_entries:
            limitations.append("Some tasks remain blocked pending clarification.")
        if counts.get("completed_no_candidates"):
            limitations.append("Some completed child runs produced no ASO candidates.")
        if counts.get("completed_missing_required_evidence"):
            limitations.append("Some candidate-producing child runs are missing required evidence.")
        if counts.get("skipped"):
            limitations.append("Some child design runs were skipped before candidate generation.")
        if counts.get("failed"):
            limitations.append("Some child design runs failed before completing candidate generation.")
        return {
            "answer_summary": answer_summary,
            "markdown": "\n".join(markdown_lines).strip(),
            "assumptions": [
                "Each design_new_asos task executes as its own child design run and is summarized at the parent request level.",
            ],
            "limitations": limitations,
            "evidence_refs": evidence_refs[:12],
            "suggested_followups": [],
            "deterministic_summary": {
                "design_task_count": len(design_payloads),
                "design_outcome_counts": counts,
                "design_outcomes": outcome_summaries,
                "child_run_dirs": evidence_refs[:12],
            },
        }

    # Preserve every supported task's recorded result. Unsupported mixed task
    # types fall through to the existing evidence-bound workbench composer.
    supported = {"design_new_asos", "compare_aso_sets", "trace_filter_decisions", "evaluate_existing_aso_set"}
    if any(str(task.get("task_type") or "").strip().lower() not in supported
           for task in completed_task_list if isinstance(task, dict)):
        return None
    from ..composite_comparison_report import compose_comparison_report
    evaluation_payloads = _task_payloads_by_type(completed_task_list, "evaluate_existing_aso_set")
    if not evaluation_payloads and evaluation_payload:
        evaluation_payloads = [evaluation_payload]
    return compose_comparison_report(
        design_payloads, comparison_payloads, filter_trace_payloads,
        evaluation_payloads, blocked_tasks if isinstance(blocked_tasks, list) else [],
    )


def _artifact_table_schema(summary: Dict[str, Any]) -> Dict[str, Any]:
    fields = ("table_format", "delimiter", "columns", "row_container", "top_level_keys", "sheet_name")
    schema = {key: summary[key] for key in fields if key in summary}
    if summary.get("sheets"):
        schema["sheets"] = [_artifact_table_schema(sheet) for sheet in summary["sheets"]]
    return schema


def _build_sandbox_declared_inputs(
    state: Dict[str, Any],
    request_envelope: Dict[str, Any],
    *,
    include_artifact_previews: bool = True,
) -> Dict[str, Any]:
    from ..species_config import available_reference_files
    declared: Dict[str, Any] = {"artifact_refs": [], "task_artifacts": [],
        "completed_design_candidates": [],
        "reference_resources": available_reference_files(),
        "provided_asos": provided_inputs._normalize_provided_asos(request_envelope, include_file_rows=include_artifact_previews)}
    for ref in file_inventory._resolve_artifact_ref_paths(request_envelope):
        if input_paths._artifact_ref_is_local_path(ref):
            path = input_paths._artifact_ref_path(ref)
            declared["artifact_refs"].append({"path": str(path), "exists": path.exists()})
    if include_artifact_previews:
        artifact_context = file_inventory._build_artifact_context(request_envelope)
        artifact_index = artifact_context.get("artifact_index", {})
        if artifact_index.get("refs"):
            declared["artifact_index"] = artifact_index
        declared["artifact_contents"] = artifact_context.get("entries", [])
    else:
        # Supply column and sheet names for writing the reader. Record values
        # must come from executing it against the actual input.
        declared["input_tables"] = [
            {"path": table["path"], **_artifact_table_schema(table["table_summary"])}
            for ref in file_inventory._build_artifact_index(request_envelope)["refs"] for table in ref.get("tables", [])
        ]
    # Intake may identify supplied molecule tables separately from artifact
    # references. Show generated analysis the actual input path and columns;
    # output filenames in artifact_refs are not a substitute for source data.
    provided_files: List[Dict[str, Any]] = []
    for spec in provided_inputs._collect_provided_aso_file_specs(request_envelope):
        path = provided_inputs._provided_aso_file_path(spec)
        if path is None or any(item["path"] == str(path) for item in provided_files):
            continue
        index = file_inventory._build_artifact_index_for_path(path)
        table = (index.get("tables") or [{}])[0]
        provided_files.append({
            "path": str(path),
            "name": path.name,
            "table_summary": (table.get("table_summary") or {} if include_artifact_previews
                              else _artifact_table_schema(table.get("table_summary") or {})),
        })
    if provided_files:
        declared["provided_input_files"] = provided_files
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    for task in _task_graph_tasks(state):
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        artifact_entry = task_artifacts.get(task_id)
        if not isinstance(artifact_entry, dict):
            continue
        declared["task_artifacts"].append(
            {
                "task_id": task_id,
                "task_type": str(task.get("task_type") or "").strip(),
                "artifacts": deepcopy(artifact_entry),
            }
        )
        if str(task.get("task_type") or "") == "design_new_asos":
            source = Path(str(artifact_entry.get("generated_aso_set_json") or ""))
            panel = Path(str(artifact_entry.get("design_panel_csv") or ""))
            child = Path(str(artifact_entry.get("child_run_dir") or ""))
            if (artifact_entry.get("child_status") in {"run_complete", "completed"}
                    and child.is_dir() and source.is_file() and source.resolve().is_relative_to(child.resolve())):
                source_payload = run_state._read_json(source)
                rows = source_payload.get("rows") if isinstance(source_payload, dict) else None
                if isinstance(rows, list):
                    reference_path = child / "artifacts/intake/structured_goal.json"
                    reference_bytes = reference_path.read_bytes() if reference_path.is_file() else None
                    reference_goal = json.loads(reference_bytes) if reference_bytes is not None else {}
                    if not isinstance(reference_goal, dict):
                        raise ValueError(f"Recorded design contract must be a JSON object: {reference_path}")
                    native_report_path = child / "report.md"
                    native_report_text = native_report_path.read_text(encoding="utf-8", errors="replace") if native_report_path.is_file() else ""
                    evidence_fields = (
                        "synthesized_antisense_sequence", "target_binding_sequence", "sequence",
                        "length", "gc_fraction", "chrom", "start", "end", "strand",
                        "site_label", "selection_rank", "program_id", "source_modality",
                        "off_target_exact_count_unit", "Off_target_exact_count",
                        "Off_target_mismatch_budget", "off_target_count_status",
                        "off_target_screening_status_by_species",
                    )
                    declared["completed_design_candidates"].append({
                        "task_id": task_id,
                        "source_json_path": str(source),
                        "source_row_count": len(rows),
                        "source_field_names": list(rows[0]) if rows and isinstance(rows[0], dict) else [],
                        "rows": [
                            {field: row.get(field) for field in evidence_fields if field in row}
                            for row in rows[:100] if isinstance(row, dict)
                        ],
                        "rows_truncated": len(rows) > 100,
                        "source_csv_path": str(panel) if panel.is_file() and panel.resolve().is_relative_to(child.resolve()) else None,
                        "source_design_contract": {
                            "source_path": str(reference_path) if reference_bytes is not None else None,
                            "source_sha256": hashlib.sha256(reference_bytes).hexdigest() if reference_bytes is not None else None,
                            "structured_goal": deepcopy(reference_goal) if reference_bytes is not None else None,
                            "scope": "Recorded source-run requirements and configuration. Current analysis instructions may explicitly request different criteria; keep those separate.",
                        },
                        "reference_context": {
                            "gene_symbol": reference_goal.get("gene_symbol"),
                            "species": reference_goal.get("species"),
                            "transcript_id": reference_goal.get("transcript_id"),
                            "transcript_policy": reference_goal.get("transcript_policy"),
                        },
                        "native_report": {"path": str(native_report_path),
                            "text": native_report_text[:12000],
                            "truncated": len(native_report_text) > 12000},
                    })
    return declared


def _task_output_dir(run_dir: str, task_id: str, request_envelope: Optional[Dict[str, Any]] = None) -> Path:
    schema_version = str((request_envelope or {}).get("schema_version") or "").strip().lower()
    root_name = "v3_tasks" if schema_version == "v3" else "v2_tasks"
    path = run_state._write_run_path(run_dir, root_name, task_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_path_component(value: Any, default: str = "item") -> str:
    text = str(value or "").strip()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return safe or default


def _child_task_run_dir(run_dir: str, task_id: str, task: Optional[Dict[str, Any]] = None) -> str:
    root = Path(run_dir) / "child_runs"
    task_payload = task if isinstance(task, dict) else {}
    task_id_safe = _safe_path_component(task_id, "task")
    label_safe = _safe_path_component(task_payload.get("label") or "", "")
    if label_safe and label_safe.lower() != task_id_safe.lower():
        dir_name = f"{task_id_safe}_{label_safe[:24]}".rstrip("_")
    else:
        dir_name = task_id_safe
    path = root / dir_name
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _find_agentic_state_for_run_dir(run_dir: str) -> Optional[str]:
    run_dir_text = str(run_dir or "").strip()
    if not run_dir_text:
        return None
    candidates: List[Path] = []
    run_path = Path(run_dir_text).expanduser()
    try:
        if run_path.is_dir():
            candidates.extend(sorted(run_path.glob("agentic_*/run_state.json"), reverse=True))
            controller_dir = run_path / ARTIFACTS_DIRNAME / CONTROLLER_DIRNAME
            if controller_dir.exists():
                candidates.extend(sorted(controller_dir.glob("agentic_*/run_state.json"), reverse=True))
            nested_alias = run_state._run_path(run_path, "agentic_state", "run_state.json")
            if nested_alias.exists():
                candidates.append(nested_alias)
    except Exception:
        pass
    try:
        candidates.extend(sorted((runtime_services.managed_runs_root()).glob("agentic_*/run_state.json"), reverse=True))
    except Exception:
        pass
    seen: Set[str] = set()
    for state_path in candidates:
        resolved = str(state_path)
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            payload = run_state._read_json(state_path)
        except Exception:
            continue
        payload_run_dir = str(payload.get("run_dir") or "").strip() if isinstance(payload, dict) else ""
        if payload_run_dir == run_dir_text:
            return resolved
        try:
            state_path.resolve().relative_to(run_path.resolve())
            return resolved
        except Exception:
            continue
    return None


def _task_graph_tasks(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    tasks = task_graph.get("tasks") if isinstance(task_graph.get("tasks"), list) else []
    return [task for task in tasks if isinstance(task, dict)]


def _incomplete_task_ids(state: Dict[str, Any]) -> List[str]:
    incomplete: List[str] = []
    current_task_id = str(state.get("current_task_id") or "").strip()
    for task in _task_graph_tasks(state):
        task_id = str(task.get("task_id") or "").strip()
        if not task_id:
            continue
        task_type = str(task.get("task_type") or "").strip().lower()
        if task_id == current_task_id and task_dependencies._task_is_logically_complete(state, task_type):
            continue
        entry = (state.get("task_statuses") or {}).get(task_id) if isinstance(state.get("task_statuses"), dict) else {}
        status = str(entry.get("status") or "").strip().lower() if isinstance(entry, dict) else ""
        if status not in {"completed", "invalid"}:
            incomplete.append(task_id)
    return incomplete


def _should_finalize_current_task(state: Dict[str, Any], current_task_id: str) -> bool:
    remaining = [task_id for task_id in _incomplete_task_ids(state) if task_id != str(current_task_id or "").strip()]
    return not remaining


def _candidate_run_dirs_for_task(state: Dict[str, Any], request_envelope: Dict[str, Any]) -> List[str]:
    candidates: List[str] = []
    explicit_refs = file_inventory._resolve_artifact_ref_paths(request_envelope)
    task_context = request_envelope.get("task_context") if isinstance(request_envelope.get("task_context"), dict) else {}
    for ref in explicit_refs:
        path = Path(ref).expanduser()
        if not path.is_absolute():
            path = (runtime_services._repo_root() / path).resolve()
        if path.is_dir():
            candidates.append(str(path))
        elif path.parent.exists():
            candidates.append(str(path.parent))
    current_task_id = str(state.get("current_task_id") or request_envelope.get("active_task_id") or "").strip()
    dependency_task_ids: List[str] = []
    current_task = _task_payload_by_id(state, current_task_id) if current_task_id else {}
    if current_task:
        dependency_task_ids.extend(task_dependencies._task_depends_on(current_task))
    dependency_candidates = _collect_task_artifact_run_dirs(
        state,
        task_ids=list(dict.fromkeys(dependency_task_ids)),
        target_context=task_context,
    )
    if dependency_candidates:
        candidates.extend(dependency_candidates)
    elif not explicit_refs:
        upstream_design_ids = [
            str(task.get("task_id") or "").strip()
            for task in _task_graph_tasks(state)
            if str(task.get("task_type") or "").strip().lower() in {"design_new_asos", "analyze_artifact"}
            and str(task.get("task_id") or "").strip()
            and str(task.get("task_id") or "").strip() != current_task_id
        ]
        candidates.extend(
            _collect_task_artifact_run_dirs(
                state,
                task_ids=upstream_design_ids,
                target_context=task_context,
            )
        )
    run_dir = state.get("run_dir")
    if isinstance(run_dir, str) and run_dir.strip() and not explicit_refs and not candidates:
        candidates.append(run_dir.strip())
    deduped: List[str] = []
    seen: Set[str] = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            deduped.append(candidate)
    return deduped


def _prepare_v2_task_execution(
    *,
    state_path: str,
    tool_name: str,
    task_type: str,
) -> Dict[str, Any]:
    from . import controller as run_controller, references as reference_checks
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    if state.get('status') == 'failed' and (state.get('last_error') or {}).get('retryable') is False:
        return {'status': 'fatal_error', 'error': 'nonretryable_task_failure',
                'message': 'The failed task requires an explicit recovery; automatic full reevaluation is disabled.',
                'last_error': deepcopy(state.get('last_error')), 'state_path': state_path}
    reference_data_root = str(state.get("reference_data_root") or "").strip()
    if reference_data_root:
        try:
            state["reference_data_root"] = reference_checks._apply_reference_data_root_choice(reference_data_root)
        except Exception as exc:
            return {"status": "fatal_error", "error": f"reference_data_root_apply_failed: {exc}"}
    disallowed = clarification_rules._reject_disallowed_tool_call(
        state_path=state_path,
        state=state,
        tool_name=tool_name,
    )
    if isinstance(disallowed, dict):
        return disallowed
    run_state._mark_last_tool(state, tool_name, "started")
    task = task_dependencies._activate_task_by_type(state, task_type)
    if not task:
        run_state._mark_last_tool(state, tool_name, "fatal_error")
        run_state._save_state(state_path, state, snapshot_reason=f"{tool_name}_missing_task")
        return {"status": "fatal_error", "error": f"task_not_available:{task_type}"}
    run_dir = state.get("run_dir")
    if not isinstance(run_dir, str) or not run_dir.strip():
        runtime = runtime_services._goal_runtime_module()
        make_run_dir = getattr(runtime, "_make_run_dir", None)
        if not callable(make_run_dir):
            return {"status": "fatal_error", "error": "runtime_make_run_dir_missing"}
        run_dir = str(make_run_dir(None))
        state["run_dir"] = run_dir
        state_path = run_controller._relocate_agentic_state_into_run_dir(state, state_path, run_dir)
    else:
        state_path = run_controller._relocate_agentic_state_into_run_dir(state, state_path, str(run_dir).strip())
    request_envelope = (
        state.get("request_envelope")
        if isinstance(state.get("request_envelope"), dict)
        else {}
    )
    task_id = str(task.get("task_id") or state.get("current_task_id") or "").strip()
    task_request_envelope = _task_scoped_child_preseed_envelope(
        state,
        request_envelope,
        task,
    )
    if task_type in {"answer_question", "analyze_artifact", "sandbox_analysis"}:
        missing = file_inventory._missing_analysis_inputs(task_request_envelope)
        if missing:
            return _block_v2_task_for_clarification(
                state=state, state_path=state_path, tool_name=tool_name, run_dir=str(run_dir),
                task_id=task_id, questions=[file_inventory._missing_artifact_refs_question(missing)],
                reason=INPUT_REASON,
                missing_fields=["artifact_refs_unavailable"], clarification_kind="artifact_input",
            )
    return {
        "status": "ok",
        "state": state,
        "run_dir": str(run_dir).strip(),
        "task": task,
        "task_id": task_id,
        "request_envelope": request_envelope,
        "task_request_envelope": task_request_envelope,
        "task_context": deepcopy(task_request_envelope.get("task_context") if isinstance(task_request_envelope.get("task_context"), dict) else {}),
        "state_path": str(run_state._state_path_to_obj(state_path)),
    }


def _native_evaluation_task_markdown(payload: Dict[str, Any]) -> str:
    """Render a self-contained summary of computed task evidence, without efficacy claims."""
    rows = payload.get("provided_asos") if isinstance(payload.get("provided_asos"), list) else []
    lines = ["# ASO evaluation", "",
             str(payload.get("request_summary") or "Computed candidate evaluation.").strip(), "",
             "These are computational mapping and screening observations, not measured activity.", ""]
    targets = payload.get("evaluation_targets") if isinstance(payload.get("evaluation_targets"), list) else []
    if targets:
        lines.extend(["## Requested targets", ""])
        for target in targets:
            if not isinstance(target, dict):
                continue
            identity = target.get("exon_identity_resolution") if isinstance(target.get("exon_identity_resolution"), dict) else {}
            label = str(target.get("label") or target.get("transcript_id") or "Target")
            location = ""
            if all(identity.get(key) is not None for key in ("chrom", "start", "end")):
                location = f"; annotated interval {identity['chrom']}:{identity['start']}-{identity['end']} ({identity.get('coordinate_system') or 'coordinate convention unspecified'})"
            lines.append(f"- {label}: transcript {target.get('transcript_id') or 'unresolved'}, exon {target.get('exon_label') or 'unresolved'}{location}.")
        lines.append("")
    lines.extend(["## Candidate evidence", "",
                  "| Candidate | Antisense 5′→3′ | Recorded mapping hits | Recorded screening gene count | Count status |",
                  "|---|---|---:|---:|---|"])
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            continue
        name = str(row.get("aso_id") or row.get("name") or f"candidate_{index}").replace("|", "\\|")
        sequence = str(row.get("sequence") or "unavailable").replace("|", "\\|")
        hits = row.get("mapping_hits") if isinstance(row.get("mapping_hits"), list) else []
        count = row.get("off_target_gene_count")
        count_display = str(count) if isinstance(count, int) else "not established"
        status = str(row.get("off_target_count_status") or "not established").replace("|", "\\|")
        lines.append(f"| {name} | {sequence} | {len(hits)} | {count_display} | {status} |")
    if not rows:
        lines.append("| No candidates evaluated | — | — | — | — |")
    scoring = payload.get("provided_aso_scoring") if isinstance(payload.get("provided_aso_scoring"), dict) else {}
    scope = scoring.get("off_target_count_scope")
    if isinstance(scope, dict) and scope:
        lines.extend(["", "## Screening scope", ""])
        if scope.get("metric"):
            lines.append(f"- Declared screening metric (nominal; actual exclusion status determines whether the count includes the target): {scope['metric']}")
        for key in ("count_unit", "assembly", "excluded_gene_id", "exclusion_applied", "genomic_search", "junction_search", "limitations"):
            value = scope.get(key)
            if key in scope and value not in ("", [], {}):
                lines.append(f"- {key.replace('_', ' ')}: {value}")
        if scope.get("exclusion_applied") is False:
            lines.append("- Target exclusion was not applied; the raw screening count can include the intended target. It is not an other-gene count.")
    limitations = payload.get("limitations")
    if isinstance(limitations, list) and limitations:
        lines.extend(["", "## Limitations", ""])
        lines.extend(f"- {item}" for item in limitations if str(item).strip())
    return "\n".join(lines).strip() + "\n"


def _complete_v2_task(
    *,
    state_path: str,
    state: Dict[str, Any],
    tool_name: str,
    run_dir: str,
    task_id: str,
    status: str,
    phase: str,
    message: str,
    artifacts: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from . import exports as report_exports
    state["status"] = status
    state["phase"] = phase
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    report_exports._store_task_artifacts(state, task_id, artifacts)
    task_statuses = state.get("task_statuses")
    if not isinstance(task_statuses, dict):
        task_statuses = {}
        state["task_statuses"] = task_statuses
    status_entry = task_statuses.get(task_id)
    if not isinstance(status_entry, dict):
        status_entry = {}
        task_statuses[task_id] = status_entry
    if isinstance(extra, dict) and isinstance(extra.get("design_outcome"), dict):
        status_entry["design_outcome"] = deepcopy(extra["design_outcome"])
    status_entry["status"] = "completed"
    status_entry["updated_at"] = run_state._timestamp()
    request_envelope = state.get("request_envelope") if isinstance(state.get("request_envelope"), dict) else {}
    task_payload = _task_payload_by_id(state, task_id)
    output_dir = _task_output_dir(run_dir, task_id, request_envelope=request_envelope)
    task_status_path = output_dir / "task_status.json"
    task_status_payload = {
        "task_id": task_id,
        "task_type": str(task_payload.get("task_type") or "").strip(),
        "label": str(task_payload.get("label") or "").strip(),
        "status": status,
        "phase": phase,
        "message": message,
        "artifacts": artifacts,
    }
    if isinstance(extra, dict) and isinstance(extra.get("design_outcome"), dict):
        task_status_payload["design_outcome"] = deepcopy(extra["design_outcome"])
    task_status_path.write_text(
        json.dumps(task_status_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    task_entry = task_artifacts.get(task_id) if isinstance(task_artifacts.get(task_id), dict) else {}
    if isinstance(task_entry, dict):
        task_entry["task_status_json"] = str(task_status_path)
    run_state._mark_last_tool(state, tool_name, "ok")
    run_state._event(state, phase, message)
    run_state._save_state(state_path, state, snapshot_reason=phase)
    response: Dict[str, Any] = {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "task_id": task_id,
        "task_status": status,
        "artifacts": artifacts,
    }
    if isinstance(extra, dict):
        response.update(extra)
    return response
