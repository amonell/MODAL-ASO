"""Derive the next available actions from the current run state."""

from typing import Any, Dict, List, Optional

from . import controller_policy, jobs as design_jobs, state as run_state, task_graph as task_dependencies
from .controller_policy import _is_execution_tool_name
from aso_agents.planning_inputs import planning_inputs


def _stage_attempt_count(state: Dict[str, Any], stage_name: str) -> int:
    attempts = state.get("stage_attempts")
    if not isinstance(attempts, dict):
        return 0
    try:
        return int(attempts.get(stage_name) or 0)
    except Exception:
        return 0


def _stage_can_retry(state: Dict[str, Any], stage_name: str) -> bool:
    attempts = _stage_attempt_count(state, stage_name)
    return attempts <= run_state._max_stage_retries(state)


def _deterministic_tool_failure_count(
    state: Dict[str, Any],
    tool_name: str,
    failure_kind: str,
) -> int:
    history = state.get("runner_history")
    if not isinstance(history, list):
        return 0
    return sum(
        1
        for entry in history
        if isinstance(entry, dict)
        and str(entry.get("event") or "").strip().lower() == "failed"
        and str(entry.get("tool") or "").strip() == tool_name
        and str(entry.get("status") or "").strip().lower() == failure_kind.lower()
    )


def _derive_next_actions(state: Dict[str, Any]) -> Dict[str, Any]:
    from . import tasks as task_results
    with planning_inputs():
        task_results._ensure_v2_request_metadata(state)
        return _actions_for_current_request(state)


def _actions_for_current_request(state: Dict[str, Any]) -> Dict[str, Any]:
    """Propose actions from the request that the caller just refreshed."""
    from . import (
        checkpoints as checkpoint_store, clarifications as clarification_rules,
        goal_validation as goal_checks, stage as stage_control, tasks as task_results,
        tiling as tiling_tools,
    )
    status = str(state.get("status") or "").strip().lower()
    phase = str(state.get("phase") or "").strip().lower()
    run_dir_raw = state.get("run_dir")
    run_dir = run_dir_raw.strip() if isinstance(run_dir_raw, str) and run_dir_raw.strip() else None
    last_error = state.get("last_error") if isinstance(state.get("last_error"), dict) else {}
    error_kind = str(last_error.get("kind") or "").strip()
    metadata_retry_tool, metadata_retry_stage = (
        stage_control._retry_target_from_error_metadata(last_error)
    )
    workflow_name = str(state.get("workflow_name") or "design_new_asos").strip() or "design_new_asos"
    request_mode = task_dependencies._normalize_request_mode(state.get("request_mode"))
    response_mode = task_dependencies._normalize_response_mode(state.get("response_mode"))
    current_task = task_results._current_task_payload(state)
    current_task_id = str(current_task.get("task_id") or state.get("current_task_id") or "").strip()
    runnable_task_ids = task_results._runnable_task_ids_for_state(state)
    state["active_task_ids"] = list(runnable_task_ids)
    clarification_queue = state.get("clarification_queue") if isinstance(state.get("clarification_queue"), list) else []
    task_statuses = state.get("task_statuses") if isinstance(state.get("task_statuses"), dict) else {}
    blocked_design_task_ids = {
        str(item.get("task_id") or "").strip()
        for item in clarification_queue
        if isinstance(item, dict)
        and task_dependencies._task_type_for_id(state, str(item.get("task_id") or "").strip()) == "design_new_asos"
        and str(
            (
                task_statuses.get(str(item.get("task_id") or "").strip())
                if isinstance(task_statuses.get(str(item.get("task_id") or "").strip()), dict)
                else {}
            ).get("status")
            or ""
        ).strip().lower()
        != "completed"
    }
    composite_report_completed = response_mode == "composite" and task_dependencies._task_completed_by_type(state, "build_composite_report")

    tracked_stages = list(clarification_rules._workflow_stage_order_for_state(state)) + ["pipeline", "routing"]
    max_retries = run_state._max_stage_retries(state)
    retryable = {stage: _stage_can_retry(state, stage) for stage in tracked_stages}
    stage_attempts = {stage: _stage_attempt_count(state, stage) for stage in tracked_stages}
    last_tool = str(state.get("last_tool") or "").strip()
    allowed_next_tools = controller_policy._allowed_tools_after_last_tool(last_tool if last_tool else None)
    clarification = state.get("clarification") if isinstance(state.get("clarification"), dict) else {}
    clarification_pending_apply = bool(clarification.get("pending_apply"))
    clarification_answers_ready = status == "clarification_answers_ready" or clarification_pending_apply
    clarification_request = clarification_rules._clarification_request_from_state(state)
    pending_questions = state.get("pending_questions") if isinstance(state.get("pending_questions"), list) else []
    if composite_report_completed and pending_questions:
        pending_questions = []
        state["pending_questions"] = []
        clarification_request = None
    if clarification_answers_ready and pending_questions:
        pending_questions = []
        state["pending_questions"] = []
    if not clarification_answers_ready and not pending_questions and not clarification_request:
        child_clarification_request = clarification_rules._child_task_clarification_request_from_state(state, preferred_task_id=current_task_id)
        if isinstance(child_clarification_request, dict):
            pending_questions = clarification_rules._normalize_questions_input(child_clarification_request.get("questions"))
            if pending_questions:
                state["pending_questions"] = list(pending_questions)
                task_results._apply_clarification_request_to_state(state, child_clarification_request)
                clarification_request = child_clarification_request
    if (
        not clarification_answers_ready
        and not pending_questions
        and clarification_queue
        and (not runnable_task_ids or blocked_design_task_ids)
        and not composite_report_completed
    ):
        pending_questions = goal_checks._clarification_questions_for_request_issues([], state.get("request_envelope") if isinstance(state.get("request_envelope"), dict) else {})
        state["pending_questions"] = list(pending_questions)
    pending_clarification_request = None if clarification_answers_ready else clarification_rules._pending_clarification_request_from_state(state, pending_questions)
    pending_restart_stage = task_dependencies._normalize_restart_stage(state.get("pending_clarification_restart_stage"))
    pending_restart_summary = str(state.get("pending_clarification_issue_summary") or "").strip()
    restart_after_clarification = bool(
        phase.startswith("restart_")
        and pending_restart_stage
        and last_tool == "apply_clarification_to_goal"
    )
    intake_reparse_pending = bool(
        status == "initialized"
        and phase == "restart_intake_pending"
        and pending_restart_stage in {"", "intake"}
    )
    if restart_after_clarification or intake_reparse_pending:
        # The current envelope predates the accepted answer. Its blocked overlay is stale
        # until intake consumes clarification_qa_history and rebuilds the task graph.
        pending_questions = []
        state["pending_questions"] = []
        clarification_request = None
        pending_clarification_request = None
    final_payload_ctx: Dict[str, Any] = {}
    structured_goal_ctx: Dict[str, Any] = {}
    steric_splice_jobs: List[Dict[str, Any]] = []
    steric_uniqueness_jobs: List[Dict[str, Any]] = []
    steric_uniqueness_pending = False
    if run_dir:
        try:
            goal_context = stage_control._goal_payload_context(run_dir)
        except Exception:
            goal_context = {}
        final_payload_ctx = (
            goal_context.get("final_payload")
            if isinstance(goal_context.get("final_payload"), dict)
            else {}
        )
        structured_goal_ctx = (
            goal_context.get("structured_goal")
            if isinstance(goal_context.get("structured_goal"), dict)
            else {}
        )
        steric_splice_jobs = design_jobs._steric_jobs_requiring_splice_eval(final_payload_ctx, structured_goal_ctx)
        steric_uniqueness_jobs = design_jobs._steric_jobs_requiring_uniqueness(final_payload_ctx, structured_goal_ctx)
        steric_uniqueness_pending = bool(steric_uniqueness_jobs) and not design_jobs._design_results_cover_for_jobs(
            final_payload_ctx,
            "steric",
            "uniqueness_scored_path",
            steric_uniqueness_jobs,
        )

    if not clarification_request and not pending_questions:
        allowed_next_tools = [tool for tool in allowed_next_tools if tool != "request_clarification"]

    terminal_status = "in_progress"
    stop_reason = ""
    next_actions: List[Dict[str, Any]] = []

    def _add_action(tool: str, reason: str, arguments: Optional[Dict[str, Any]] = None) -> None:
        item: Dict[str, Any] = {"tool": tool, "reason": reason}
        if isinstance(arguments, dict) and arguments:
            item["arguments"] = arguments
        next_actions.append(item)

    v2_task_tool_map = {
        "design_new_asos": "tool_execute_design_task",
        "answer_question": "tool_answer_question",
        "analyze_artifact": "tool_analyze_artifact",
        "evaluate_existing_aso_set": "tool_evaluate_existing_aso_set",
        "compare_aso_sets": "tool_compare_aso_sets",
        "trace_filter_decisions": "tool_trace_filter_decisions",
        "sandbox_analysis": "tool_run_sandbox_analysis",
        "build_composite_report": "tool_build_composite_report",
    }

    def _queue_next_runnable_v2_task(reason_prefix: str) -> bool:
        for task_id in runnable_task_ids:
            task_type = task_dependencies._task_type_for_id(state, task_id)
            tool = v2_task_tool_map.get(task_type)
            if not tool:
                continue
            label = task_type
            for task in task_results._task_graph_tasks(state):
                if str(task.get("task_id") or "").strip() == task_id:
                    label = str(task.get("label") or task_type).strip() or task_type
                    break
            _add_action(tool, f"{reason_prefix}: {label}.")
            return True
        return False

    def _queue_gapmer_branch(build_reason: str, run_reason: str) -> None:
        markers = stage_control._artifact_markers_for_run(run_dir) if run_dir else {}
        if not markers.get("has_gapmer_regions"):
            _add_action("tool_build_gapmer_regions", build_reason)
        else:
            _add_action("tool_run_gapmer_tiling", run_reason)

    # Producer-owned terminal failures take precedence over stale clarification
    # metadata and the normal post-tool evaluator. Explicit restart clears them.
    if status == 'failed' and last_error.get('retryable') is False:
        state['active_task_ids'] = []
        return {
            'terminal_status': 'fatal', 'stop_reason': error_kind or 'nonretryable_tool_failure',
            'next_actions': [], 'allowed_next_tools': ['inspect_run_outputs'],
            'retry_budget': {'max_stage_retries': max_retries, 'attempts': stage_attempts, 'can_retry': retryable},
            'clarification_request': None, 'pending_questions': [], 'error_kind': error_kind,
            'planner_version': '2', 'workflow_name': workflow_name, 'request_mode': request_mode,
            'response_mode': response_mode, 'current_task_id': current_task_id, 'runnable_task_ids': [],
        }

    evaluation_pending = (
        bool(last_tool)
        and _is_execution_tool_name(last_tool)
        and not pending_questions
        and status not in {"needs_user_input", "awaiting_user_input", "completed", "out_of_scope"}
    )
    if evaluation_pending:
        summary_parts: List[str] = []
        if error_kind:
            summary_parts.append(f"Observed error kind: {error_kind}.")
        if isinstance(last_error, dict):
            detail = str(last_error.get("hint") or last_error.get("error") or "").strip()
            if detail:
                summary_parts.append(detail)
        _add_action(
            "evaluate_step_output",
            f"Evaluate output of {last_tool} before choosing the next branch.",
            arguments={"issue_summary": " ".join(summary_parts).strip()},
        )
        return {
            "terminal_status": "in_progress",
            "stop_reason": "",
            "next_actions": next_actions,
            "retry_budget": {
                "max_stage_retries": max_retries,
                "attempts": stage_attempts,
                "can_retry": retryable,
            },
            "allowed_next_tools": ["evaluate_step_output"],
            "clarification_request": clarification_request,
            "pending_questions": pending_questions,
            "error_kind": error_kind,
            "planner_version": "2",
            "workflow_name": workflow_name,
            "request_mode": request_mode,
            "response_mode": response_mode,
            "current_task_id": current_task_id,
            "runnable_task_ids": runnable_task_ids,
        }

    if clarification_answers_ready:
        allowed_next_tools = ["apply_clarification_to_goal"]
        _add_action("apply_clarification_to_goal", "Apply captured clarification answers before restart.")
    elif restart_after_clarification:
        allowed_next_tools = ["restart_from_stage"]
        _add_action(
            "restart_from_stage",
            f"Restart from {pending_restart_stage} after applying clarification ({pending_restart_summary or 'no summary'}).",
            arguments={
                "stage": pending_restart_stage,
                "issue_summary": pending_restart_summary
                or "Clarification answers were applied and require recomputation from checkpoint.",
            },
        )
    elif intake_reparse_pending:
        allowed_next_tools = ["tool_parse_goal_request"]
        _add_action(
            "tool_parse_goal_request",
            "Re-run intake with the accepted clarification history before revalidating blocked tasks.",
            arguments={
                "force_rerun": True,
                "issue_summary": pending_restart_summary
                or "Clarification answers require rebuilding the request envelope.",
            },
        )
    elif status == "out_of_scope":
        terminal_status = "out_of_scope"
        stop_reason = "intake_out_of_scope"
        allowed_next_tools = []
        clarification_request = None
        pending_questions = []
        state["pending_questions"] = []
    elif pending_questions:
        terminal_status = "needs_user_input"
        stop_reason = "pending_clarification_questions"
        if pending_clarification_request:
            clarification_request = pending_clarification_request
    elif status in {"needs_user_input", "awaiting_user_input"}:
        terminal_status = "needs_user_input"
        stop_reason = "needs_user_input"
        if pending_clarification_request:
            clarification_request = pending_clarification_request
    elif status == "completed":
        integrity = state.get("integrity") if isinstance(state.get("integrity"), dict) else None
        if integrity is not None and integrity.get("ok") is False:
            terminal_status = "fatal"
            stop_reason = "integrity_check_failed"
        elif integrity is not None and integrity.get("ok") is True:
            terminal_status = "run_complete"
            stop_reason = "integrity_ok"
        else:
            _add_action("finalize_run_state", "Finalize run state and integrity classification.")
    elif status == "initialized":
        _add_action("tool_parse_goal_request", "Run atomic goal parsing to create structured goal artifacts.")
    elif status == "intake_partial":
        if pending_questions:
            terminal_status = "needs_user_input"
            stop_reason = "pending_clarification_questions"
            if pending_clarification_request:
                clarification_request = pending_clarification_request
        elif clarification_request:
            _add_action("request_clarification", "Intake reported partial status; request clarification from user.")
        else:
            _add_action(
                "tool_parse_goal_request",
                "Intake is partial but no clarification payload is queued; rerun intake to recover clarification context.",
                arguments={
                    "force_rerun": True,
                    "issue_summary": "Intake returned partial status with no pending clarification questions.",
                },
            )
    elif status in {"goal_parsed_ready", "intake_ready"}:
        if clarification_request:
            _add_action("request_clarification", "Human confirmation required before schema validation.")
        elif request_mode == "composite" and task_results._task_graph_tasks(state):
            if not _queue_next_runnable_v2_task("Composite request parsed; execute the next task"):
                terminal_status = "fatal"
                stop_reason = "composite_request_no_runnable_task"
        else:
            _add_action("tool_validate_goal_schema", "Goal parse ready; validate structured goal schema.")
    elif status == "request_parsed_ready":
        if not _queue_next_runnable_v2_task("Request classified; execute the next V2 task"):
            terminal_status = "fatal"
            stop_reason = "request_parsed_no_runnable_task"
    elif status == "goal_schema_ready":
        if clarification_request:
            _add_action("request_clarification", "Human confirmation required before resolution.")
        else:
            _add_action("tool_resolve_isoforms_and_sites", "Schema validated; resolve transcript/isoform objectives.")
    elif status == "resolution_ready":
        if clarification_request:
            _add_action("request_clarification", "Human confirmation required before preflight.")
        else:
            _add_action("tool_reference_preflight", "Resolution ready; verify reference requirements.")
    elif status == "reference_download_requested":
        _add_action("tool_download_reference_assets", "Reference asset download was approved; download missing species assets.")
    elif status == "reference_assets_downloaded":
        _add_action(
            "tool_reference_preflight",
            "Reference assets were downloaded; rerun preflight validation.",
            arguments={
                "force_rerun": True,
                "issue_summary": "Reference assets were downloaded and need validation before continuing.",
            },
        )
    elif status == "reference_preflight_skipped":
        _add_action("tool_build_report_payload", "Reference preflight was skipped; build a partial report payload.")
    elif status == "preflight_ready":
        _add_action("tool_materialize_region_constraints", "Preflight passed; materialize reusable region constraints before region assembly.")
    elif status == "region_constraints_ready":
        if run_dir and stage_control._resolve_intent_steric(run_dir):
            _add_action("tool_derive_exploratory_steric_regions", "Region constraints ready; derive default exploratory steric targeting when applicable before region assembly.")
        elif run_dir and stage_control._resolve_intent_knockdown(run_dir):
            _add_action("tool_build_gapmer_regions", "Steric branch not required; prepare gapmer region filters.")
        else:
            _add_action("tool_build_report_payload", "No design branch requires execution; build report payload.")
    elif status == "steric_targeting_ready":
        if run_dir and stage_control._resolve_intent_steric(run_dir):
            _add_action("tool_build_steric_regions", "Steric targeting plan is ready; build steric target regions.")
        elif run_dir and stage_control._resolve_intent_knockdown(run_dir):
            _add_action("tool_build_gapmer_regions", "Steric targeting step is complete; continue with gapmer region filters.")
        else:
            _add_action("tool_build_report_payload", "No design branch requires execution; build report payload.")
    elif status in {"steric_regions_ready", "region_assembly_ready"}:
        if run_dir and stage_control._resolve_intent_knockdown(run_dir):
            _add_action("tool_build_gapmer_regions", "Knockdown branch detected; prepare gapmer region filters.")
        elif run_dir and stage_control._resolve_intent_steric(run_dir):
            _add_action("tool_emit_tiling_config", "Steric regions ready; emit tiling configuration.")
        else:
            _add_action("tool_build_report_payload", "No downstream design branch remains; build report payload.")
    elif status == "gapmer_regions_ready":
        markers = stage_control._artifact_markers_for_run(run_dir) if run_dir else {}
        if markers.get("has_routing") or markers.get("has_steric_scoring"):
            _add_action("tool_run_gapmer_tiling", "Gapmer regions prepared after steric work; run atomic gapmer tiling.")
        elif run_dir and stage_control._resolve_intent_steric(run_dir):
            _add_action("tool_emit_tiling_config", "Gapmer region filters prepared; emit tiling configuration.")
        else:
            _add_action("tool_run_gapmer_tiling", "Gapmer regions prepared; run atomic gapmer tiling.")
    elif status == "tiling_config_ready":
        _add_action("tool_run_steric_tiling", "Region assembly complete; run steric tiling tool.")
    elif status == "steric_tiling_ready":
        _add_action("tool_collect_steric_results", "Steric tiling complete; collect normalized tiling outputs.")
    elif status == "steric_collect_ready":
        _add_action("tool_filter_steric_tiles", "Collected tiles; apply initial steric filtering.")
    elif status == "steric_filter_ready":
        _add_action("tool_annotate_offtarget_expression", "Filtered tiles ready; annotate off-target expression.")
    elif status == "steric_expression_ready":
        if steric_splice_jobs:
            _add_action("tool_run_splice_eval", "Splice-mod steric jobs are present; run splice transformer scoring before any auxiliary uniqueness export.")
        elif steric_uniqueness_pending:
            _add_action("tool_score_steric_uniqueness", "Binding-only steric jobs remain; score steric uniqueness.")
        elif run_dir and stage_control._resolve_intent_knockdown(run_dir):
            _queue_gapmer_branch(
                "Steric expression complete; prepare gapmer fallback region filters.",
                "Steric expression complete; continue knockdown branch.",
            )
        else:
            _add_action("tool_build_report_payload", "Steric expression path complete; build report payload.")
    elif status == "steric_scoring_ready":
        if run_dir and stage_control._resolve_run_splice_eval(run_dir):
            _add_action("tool_run_splice_eval", "Splice evaluation requested; run splice transformer scoring.")
        elif run_dir and stage_control._resolve_run_splice_router(run_dir):
            _add_action("tool_build_routing_plan", "Routing requested; build atomic routing plan.")
        elif run_dir and stage_control._resolve_intent_knockdown(run_dir):
            _queue_gapmer_branch(
                "Knockdown intent detected; prepare gapmer region filters.",
                "Knockdown intent detected; run atomic gapmer tiling.",
            )
        else:
            _add_action("tool_build_report_payload", "Steric path complete; build report payload.")
    elif status == "splice_eval_ready":
        if run_dir and (stage_control._resolve_run_splice_router(run_dir) or stage_control._routing_required_after_splice_eval(run_dir)):
            _add_action("tool_build_routing_plan", "Routing required after splice evaluation.")
        elif steric_uniqueness_pending:
            _add_action("tool_score_steric_uniqueness", "Binding-only steric jobs remain; score auxiliary uniqueness outputs.")
        elif run_dir and stage_control._resolve_intent_knockdown(run_dir):
            _queue_gapmer_branch(
                "Splice evaluation complete; prepare gapmer fallback region filters.",
                "Continue knockdown branch with atomic gapmer tiling.",
            )
        else:
            _add_action("tool_build_report_payload", "Splice evaluation complete; build report payload.")
    elif status == "routing_plan_ready":
        _add_action("tool_execute_route_goal", "Routing plan prepared; execute next route goal.")
    elif status == "routing_exec_ready":
        routing_state = state.get("routing") if isinstance(state.get("routing"), dict) else {}
        total_steps = int(routing_state.get("total_steps") or 0)
        next_goal_index = int(routing_state.get("next_goal_index") or 0)
        if total_steps > 0 and next_goal_index < total_steps:
            _add_action("tool_execute_route_goal", "Routing execution in progress; execute next goal.")
        else:
            _add_action("tool_summarize_routes", "All route goals processed; summarize routing outputs.")
    elif status == "routing_summary_ready":
        _add_action("tool_summarize_routes", "Summarize routing outputs before downstream branches.")
    elif status == "routing_ready":
        if steric_uniqueness_pending:
            _add_action("tool_score_steric_uniqueness", "Routing complete for splice-mod jobs; score remaining binding-only steric jobs.")
        elif run_dir and stage_control._resolve_intent_knockdown(run_dir):
            _queue_gapmer_branch(
                "Routing found no viable primary steric route; prepare fallback gapmer regions.",
                "Routing found no viable primary steric route; run fallback gapmer tiling.",
            )
        else:
            _add_action("tool_build_report_payload", "Routing complete; build report payload.")
    elif status == "gapmer_tiling_ready":
        _add_action("tool_score_gapmer_uniqueness", "Gapmer tiling complete; score gapmer uniqueness.")
    elif status == "gapmer_uniqueness_ready":
        _add_action("tool_apply_gapmer_constraints", "Gapmer uniqueness ready; apply final gapmer constraints.")
    elif status == "gapmer_scoring_ready":
        _add_action("tool_build_report_payload", "Gapmer scoring complete; build report payload.")
    elif status == "shortlist_size_ready":
        _add_action("tool_build_report_payload", "Shortlist size received; select from existing computed candidates and build the report.")
    elif status == "report_payload_ready":
        _add_action("tool_write_markdown_report", "Report payload ready; generate markdown report.")
    elif status == "report_markdown_ready":
        _add_action("tool_write_aux_exports", "Markdown ready; generate HTML/Excel/auxiliary exports.")
    elif status == "report_exports_ready":
        _add_action("tool_persist_run_outputs", "Auxiliary exports ready; persist run outputs.")
    elif status == "report_ready":
        if not _queue_next_runnable_v2_task("Current task is complete; continue the composite workflow"):
            _add_action("finalize_run_state", "Report generated; finalize terminal state.")
    elif status in {
        "question_answer_ready",
        "artifact_analysis_ready",
        "provided_aso_eval_ready",
        "comparison_ready",
        "filter_trace_ready",
        "sandbox_analysis_ready",
    }:
        if not _queue_next_runnable_v2_task("Current V2 task is complete; continue to the next runnable task"):
            _add_action("finalize_run_state", "All V2 tasks are complete; finalize terminal state.")
    elif status == "failed" or phase.endswith("_failed"):
        if last_error.get("retryable") is False:
            terminal_status = "fatal"
            stop_reason = error_kind or "nonretryable_tool_failure"
        elif error_kind == "integrity_check_failed" and runnable_task_ids:
            recovery_tools = [
                v2_task_tool_map.get(task_dependencies._task_type_for_id(state, task_id))
                for task_id in runnable_task_ids
            ]
            allowed_next_tools = list(
                dict.fromkeys(
                    [*allowed_next_tools, *[tool for tool in recovery_tools if tool]]
                )
            )
            if not _queue_next_runnable_v2_task(
                "Finalization was premature; resume the remaining runnable task"
            ):
                _add_action("inspect_run_outputs", "Inspect artifacts after premature finalization.")
        elif error_kind == "gene_preflight_unavailable":
            if retryable.get("intake", False) or run_state._external_service_can_retry(state, last_error, "intake"):
                _add_action(
                    "tool_parse_goal_request",
                    "Retry intake because design-gene preflight was temporarily unavailable.",
                    arguments={
                        "force_rerun": True,
                        "issue_summary": "Retrying intake after a temporary design-gene preflight service failure.",
                    },
                )
            else:
                terminal_status = "fatal"
                stop_reason = "gene_preflight_retry_exhausted"
        elif error_kind == "deterministic_tool_interrupted":
            interrupted_tool = str(last_error.get("tool") or "").strip()
            retry_stage = task_dependencies._normalize_restart_stage(stage_control._restart_stage_for_tool(interrupted_tool))
            if interrupted_tool == "tool_execute_design_task":
                retry_stage = f"task:{current_task_id}" if current_task_id else "pipeline"
            can_resume_tool = bool(interrupted_tool) and (
                interrupted_tool in set(v2_task_tool_map.values())
                or bool(stage_control._restart_stage_for_tool(interrupted_tool))
                or interrupted_tool in {"evaluate_step_output", "finalize_run_state", "inspect_run_outputs"}
            )
            if can_resume_tool and (
                not retry_stage
                or _stage_can_retry(state, retry_stage)
                or run_state._external_service_can_retry(state, last_error, retry_stage)
            ):
                allowed_next_tools = list(dict.fromkeys([*allowed_next_tools, interrupted_tool, "inspect_run_outputs"]))
                _add_action(interrupted_tool, f"Resume interrupted deterministic tool {interrupted_tool}.")
            else:
                terminal_status = "fatal"
                stop_reason = "deterministic_tool_interrupted_unrecoverable"
        elif error_kind == "deterministic_tool_exception":
            failed_tool = str(last_error.get("tool") or "").strip()
            retry_stage = task_dependencies._normalize_restart_stage(stage_control._restart_stage_for_tool(failed_tool))
            failure_count = _deterministic_tool_failure_count(state, failed_tool, error_kind)
            retry_allowed = bool(failed_tool) and failure_count <= max_retries
            if retry_allowed and retry_stage:
                allowed_next_tools = list(
                    dict.fromkeys([*allowed_next_tools, "restart_from_stage"])
                )
                _add_action(
                    "restart_from_stage",
                    f"Restart {retry_stage} after an unexpected deterministic tool exception.",
                    arguments={
                        "stage": retry_stage,
                        "issue_summary": (
                            f"Retrying {failed_tool} after an unexpected deterministic tool exception."
                        ),
                    },
                )
            elif retry_allowed and failed_tool == "tool_execute_design_task" and current_task_id in runnable_task_ids:
                allowed_next_tools = list(
                    dict.fromkeys([*allowed_next_tools, "tool_execute_design_task"])
                )
                _add_action(
                    "tool_execute_design_task",
                    "Retry the current scoped design task after an unexpected deterministic exception.",
                )
            else:
                terminal_status = "fatal"
                stop_reason = "deterministic_tool_exception_retry_exhausted"
        elif error_kind == "tool_execute_design_task_failed":
            task_retry_stage = f"task:{current_task_id}" if current_task_id else "pipeline"
            if current_task_id in runnable_task_ids and (
                _stage_can_retry(state, task_retry_stage)
                or run_state._external_service_can_retry(state, last_error, task_retry_stage)
            ):
                allowed_next_tools = list(dict.fromkeys([*allowed_next_tools, "tool_execute_design_task"]))
                _add_action(
                    "tool_execute_design_task",
                    "Retry the current scoped design task after its child run failed.",
                )
            else:
                terminal_status = "fatal"
                stop_reason = "design_task_retry_exhausted"
        elif error_kind == "tool_steric_tiling_failed":
            if retryable.get("steric_tiling", False):
                _add_action("tool_run_steric_tiling", "Retry steric tiling tool after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "steric_tiling_retry_exhausted"
        elif error_kind in {"tool_collect_steric_results_failed", "tool_filter_steric_tiles_failed", "tool_offtarget_expression_failed", "tool_steric_uniqueness_failed"}:
            if retryable.get("steric_scoring", False):
                retry_tool = stage_control._retry_tool_for_error_kind(error_kind) or "tool_collect_steric_results"
                _add_action(retry_tool, "Retry steric scoring atomic tool after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "steric_scoring_retry_exhausted"
        elif error_kind == "tool_splice_eval_failed":
            splice_eval_required = bool(run_dir and stage_control._resolve_run_splice_eval(run_dir))
            if not splice_eval_required:
                _add_action(
                    "tool_build_report_payload",
                    "Splice evaluation is not required for this run; continue with report assembly.",
                )
            elif retryable.get("splice_eval", False):
                _add_action("tool_run_splice_eval", "Retry splice evaluation tool after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "splice_eval_retry_exhausted"
        elif error_kind in {"tool_routing_plan_failed", "tool_routing_execute_failed", "tool_routing_summary_failed"}:
            if retryable.get("routing", False):
                retry_tool = stage_control._retry_tool_for_error_kind(error_kind) or "tool_build_routing_plan"
                _add_action(retry_tool, "Retry atomic routing tool after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "routing_retry_exhausted"
        elif error_kind in {
            "tool_parse_goal_failed",
            "tool_validate_goal_failed",
            "tool_resolve_isoforms_failed",
            "tool_reference_preflight_failed",
            "tool_reference_download_failed",
            "tool_steric_targeting_failed",
            "tool_steric_regions_failed",
            "tool_gapmer_regions_failed",
            "tool_emit_tiling_config_failed",
            "tool_gapmer_tiling_failed",
            "tool_gapmer_uniqueness_failed",
            "tool_gapmer_constraints_failed",
            "tool_report_payload_failed",
            "tool_markdown_report_failed",
            "tool_aux_exports_failed",
            "tool_persist_outputs_failed",
        }:
            retry_tool = stage_control._retry_tool_for_error_kind(error_kind)
            retry_stage = task_dependencies._normalize_restart_stage(stage_control._restart_stage_for_tool(retry_tool))
            if retry_tool and retry_stage and (
                retryable.get(retry_stage, False)
                or run_state._external_service_can_retry(state, last_error, retry_stage)
            ):
                _add_action(
                    retry_tool,
                    f"Retry atomic tool after {error_kind}.",
                    arguments={
                        "force_rerun": True,
                        "issue_summary": f"Retrying {retry_tool} after {error_kind}.",
                    },
                )
            else:
                terminal_status = "fatal"
                stop_reason = f"{retry_stage or 'atomic'}_retry_exhausted"
        elif error_kind == "intake_subprocess_failed":
            if retryable.get("intake", False):
                _add_action("tool_parse_goal_request", "Retry intake parsing after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "intake_retry_exhausted"
        elif error_kind == "resolution_subprocess_failed":
            if retryable.get("resolution", False):
                _add_action("tool_resolve_isoforms_and_sites", "Retry resolution after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "resolution_retry_exhausted"
        elif error_kind == "preflight_failed":
            terminal_status = "fatal"
            stop_reason = "preflight_failed"
        elif error_kind == "region_assembly_subprocess_failed":
            if retryable.get("region_assembly", False):
                _add_action("tool_build_steric_regions", "Retry steric region assembly after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "region_assembly_retry_exhausted"
        elif error_kind == "steric_tiling_subprocess_failed":
            if retryable.get("steric_tiling", False):
                _add_action("tool_run_steric_tiling", "Retry steric tiling after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "steric_tiling_retry_exhausted"
        elif error_kind == "steric_scoring_subprocess_failed":
            if retryable.get("steric_scoring", False):
                _add_action("tool_collect_steric_results", "Retry steric scoring chain after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "steric_scoring_retry_exhausted"
        elif error_kind == "splice_eval_subprocess_failed":
            splice_eval_required = bool(run_dir and stage_control._resolve_run_splice_eval(run_dir))
            if not splice_eval_required:
                _add_action(
                    "tool_build_report_payload",
                    "Splice evaluation is not required for this run; continue with report stage.",
                )
            elif retryable.get("splice_eval", False):
                _add_action("tool_run_splice_eval", "Retry splice evaluation after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "splice_eval_retry_exhausted"
        elif error_kind == "routing_subprocess_failed":
            if retryable.get("routing", False):
                _add_action("tool_build_routing_plan", "Retry strategy routing after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "routing_retry_exhausted"
        elif error_kind == "gapmer_tiling_subprocess_failed":
            if retryable.get("gapmer_tiling", False):
                _add_action("tool_run_gapmer_tiling", "Retry gapmer tiling after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "gapmer_tiling_retry_exhausted"
        elif error_kind == "gapmer_scoring_subprocess_failed":
            if retryable.get("gapmer_scoring", False):
                _add_action("tool_score_gapmer_uniqueness", "Retry gapmer scoring after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "gapmer_scoring_retry_exhausted"
        elif error_kind == "report_subprocess_failed":
            if retryable.get("report", False):
                _add_action("tool_build_report_payload", "Retry report stage after retryable failure.")
            else:
                terminal_status = "fatal"
                stop_reason = "report_retry_exhausted"
        elif error_kind == "pipeline_subprocess_failed":
            terminal_status = "fatal"
            stop_reason = "pipeline_retry_exhausted"
        elif error_kind == "missing_reference_data":
            terminal_status = "fatal"
            stop_reason = "missing_reference_data"
        elif error_kind == "integrity_check_failed":
            if run_dir and stage_control._routing_required_after_splice_eval(run_dir):
                _add_action("tool_build_routing_plan", "Integrity failure indicates missing routing after splice evaluation.")
            elif run_dir and (
                not run_state._run_path(run_dir, "report.md").exists()
                or not run_state._run_path(run_dir, "report.html").exists()
            ):
                if not run_state._run_path(run_dir, "report.md").exists():
                    _add_action("tool_write_markdown_report", "Integrity failed due to missing markdown report.")
                elif not run_state._run_path(run_dir, "report.html").exists():
                    _add_action("tool_write_aux_exports", "Integrity failed due to missing HTML report/export artifacts.")
                else:
                    _add_action("tool_build_report_payload", "Integrity failed due to partial report artifacts; rebuild report path.")
            else:
                terminal_status = "fatal"
                stop_reason = "integrity_check_failed"
        elif metadata_retry_tool and _stage_can_retry(
            state, metadata_retry_stage
        ):
            _add_action(
                metadata_retry_tool,
                "Retry the failed atomic stage using producer-owned retry metadata.",
                arguments={
                    "force_rerun": True,
                    "issue_summary": str(
                        last_error.get("message")
                        or error_kind
                        or "Atomic stage retry requested."
                    ).strip(),
                },
            )
        else:
            terminal_status = "fatal"
            stop_reason = (
                f"{metadata_retry_stage}_retry_exhausted"
                if metadata_retry_tool
                else error_kind or "failed_unknown"
            )
    else:
        if run_dir:
            report_path = run_state._run_path(run_dir, "report.md")
            report_html_path = run_state._run_path(run_dir, "report.html")
            if report_path.exists() and report_html_path.exists():
                _add_action("finalize_run_state", "Report exists; classify final run status.")
            elif report_path.exists() or report_html_path.exists():
                if not report_path.exists():
                    _add_action("tool_write_markdown_report", "Report artifacts are partial; regenerate markdown report.")
                else:
                    _add_action("tool_write_aux_exports", "Report artifacts are partial; regenerate HTML/auxiliary exports.")
            elif (run_state._run_path(run_dir, "goal_intake.json")).exists():
                goal_payload = checkpoint_store._load_goal_intake_payload(run_dir)
                final_payload = goal_payload.get("final_payload") if isinstance(goal_payload.get("final_payload"), dict) else {}
                structured_goal = final_payload.get("structured_goal") if isinstance(final_payload.get("structured_goal"), dict) else {}
                markers = stage_control._artifact_markers_for_run(run_dir)
                if str(final_payload.get("status") or "").strip().lower() == "ready":
                    if clarification_request:
                        _add_action("request_clarification", "Human confirmation required before continuation.")
                    elif not bool(final_payload.get("isoform_resolution_locked")):
                        _add_action("tool_resolve_isoforms_and_sites", "Resume from run_dir: resolve transcript/isoform objectives.")
                    elif run_dir and stage_control._resolve_intent_steric(run_dir) and not markers.get("has_steric_rows"):
                        _add_action("tool_derive_exploratory_steric_regions", "Resume from run_dir: derive exploratory steric targeting before building regions.")
                    elif run_dir and stage_control._resolve_intent_knockdown(run_dir) and not markers.get("has_gapmer_regions"):
                        _add_action("tool_build_gapmer_regions", "Resume from run_dir: build gapmer regions.")
                    elif run_dir and stage_control._resolve_intent_steric(run_dir) and not markers.get("has_tiling_config"):
                        _add_action("tool_emit_tiling_config", "Resume from run_dir: emit tiling config.")
                    elif run_dir and stage_control._resolve_intent_steric(run_dir) and not markers.get("has_tiling_results"):
                        _add_action("tool_run_steric_tiling", "Resume from run_dir: run steric tiling.")
                    elif run_dir and stage_control._resolve_intent_steric(run_dir) and not markers.get("has_steric_collect"):
                        _add_action("tool_collect_steric_results", "Resume from run_dir: collect tiling outputs.")
                    elif run_dir and stage_control._resolve_intent_steric(run_dir) and not markers.get("has_steric_initial_filtering"):
                        _add_action("tool_filter_steric_tiles", "Resume from run_dir: apply initial steric filtering.")
                    elif run_dir and stage_control._resolve_intent_steric(run_dir) and not markers.get("has_steric_expression"):
                        _add_action("tool_annotate_offtarget_expression", "Resume from run_dir: annotate off-target expression.")
                    elif run_dir and steric_splice_jobs and not markers.get("has_splice_eval"):
                        _add_action("tool_run_splice_eval", "Resume from run_dir: run splice evaluation.")
                    elif run_dir and steric_uniqueness_pending:
                        _add_action("tool_score_steric_uniqueness", "Resume from run_dir: score pending binding-only steric uniqueness outputs.")
                    elif run_dir and stage_control._resolve_run_splice_router(run_dir) and not markers.get("has_routing"):
                        _add_action("tool_build_routing_plan", "Resume from run_dir: build atomic routing plan.")
                    elif run_dir and stage_control._resolve_intent_knockdown(run_dir) and not markers.get("has_gapmer_tiling"):
                        _add_action("tool_run_gapmer_tiling", "Resume from run_dir: run atomic gapmer tiling.")
                    elif run_dir and stage_control._resolve_intent_knockdown(run_dir):
                        gapmer_results = (
                            final_payload.get("gapmer_tiling_results")
                            if isinstance(final_payload.get("gapmer_tiling_results"), dict)
                            else {}
                        )
                        if not (gapmer_results.get("scored_tiles_path") or gapmer_results.get("uniqueness_csv")):
                            _add_action("tool_score_gapmer_uniqueness", "Resume from run_dir: score gapmer uniqueness.")
                        elif tiling_tools._merge_parameter_constraints(structured_goal) and not gapmer_results.get("constraint_filtering"):
                            _add_action("tool_apply_gapmer_constraints", "Resume from run_dir: apply gapmer constraints.")
                        elif not markers.get("has_report_payload"):
                            _add_action("tool_build_report_payload", "Resume from run_dir: build report payload.")
                        elif not markers.get("has_report_markdown"):
                            _add_action("tool_write_markdown_report", "Resume from run_dir: write markdown report.")
                        elif not markers.get("has_report_html"):
                            _add_action("tool_write_aux_exports", "Resume from run_dir: write HTML/auxiliary exports.")
                        else:
                            _add_action("tool_persist_run_outputs", "Resume from run_dir: persist outputs.")
                    elif not markers.get("has_report_payload"):
                        _add_action("tool_build_report_payload", "Resume from run_dir: build report payload.")
                    elif not markers.get("has_report_markdown"):
                        _add_action("tool_write_markdown_report", "Resume from run_dir: write markdown report.")
                    elif not markers.get("has_report_html"):
                        _add_action("tool_write_aux_exports", "Resume from run_dir: write HTML/auxiliary exports.")
                    else:
                        _add_action("tool_persist_run_outputs", "Resume from run_dir: persist outputs.")
                else:
                    terminal_status = "needs_user_input"
                    stop_reason = "intake_not_ready"
            else:
                _add_action("tool_parse_goal_request", "Resume from run_dir: intake artifacts missing.")
        else:
            _add_action("tool_parse_goal_request", "No run_dir present; start intake.")

    routing_pending = clarification_rules._routing_execution_pending(state)
    routing_terminalize_pending = status in {"routing_plan_ready", "routing_exec_ready", "routing_summary_ready"}

    if terminal_status == "in_progress" and routing_terminalize_pending:
        if status == "routing_plan_ready":
            allowed_next_tools = ["tool_execute_route_goal"]
        elif routing_pending:
            allowed_next_tools = ["tool_execute_route_goal"]
        else:
            allowed_next_tools = ["tool_summarize_routes"]

    forward_action_available = any(
        item.get("tool") not in {"restart_from_stage", "inspect_run_outputs"}
        for item in next_actions
    )
    if (
        terminal_status == "in_progress"
        and forward_action_available
        and not error_kind
        and not pending_restart_stage
    ):
        # A healthy, executable next step is progress. Advertising a voluntary
        # restart here lets a controller repeatedly invalidate the same outputs
        # without ever running the next native tool.
        allowed_next_tools = [
            tool for tool in allowed_next_tools if tool != "restart_from_stage"
        ]
    if terminal_status == "in_progress" and run_dir and not routing_pending and status not in {"routing_plan_ready", "routing_exec_ready", "routing_summary_ready"}:
        if "restart_from_stage" in allowed_next_tools:
            _add_action("restart_from_stage", "Restart after a recorded error or when no forward action is available.")
        _add_action("inspect_run_outputs", "Inspect current outputs and integrity before branching.")

    if next_actions:
        deduped: List[Dict[str, Any]] = []
        seen_tools: set[str] = set()
        for item in next_actions:
            tool_name = str(item.get("tool") or "").strip()
            if not tool_name or tool_name in seen_tools:
                continue
            seen_tools.add(tool_name)
            deduped.append(item)
        next_actions = deduped

    if terminal_status == "in_progress":
        filtered = [item for item in next_actions if item.get("tool") in allowed_next_tools]
        if filtered:
            next_actions = filtered
        else:
            fallback = [item for item in next_actions if item.get("tool") == "inspect_run_outputs"]
            if fallback and "inspect_run_outputs" in allowed_next_tools:
                next_actions = fallback
            elif not next_actions and run_dir and "inspect_run_outputs" in allowed_next_tools:
                _add_action("inspect_run_outputs", "Evaluate current outputs to choose next branch.")
            else:
                next_actions = []

    if terminal_status == "in_progress" and clarification_request:
        if "request_clarification" in allowed_next_tools and not any(item.get("tool") == "request_clarification" for item in next_actions):
            next_actions.insert(0, {"tool": "request_clarification", "reason": "Human clarification required by policy."})

    if terminal_status == "in_progress" and not next_actions:
        terminal_status = "fatal"
        stop_reason = "planner_no_next_action"

    if terminal_status in {"run_complete", "fatal", "out_of_scope"}:
        clarification_request = None

    reported_runnable_task_ids = list(runnable_task_ids)
    if terminal_status in {"needs_user_input", "out_of_scope"}:
        # The runner records any reply before the controller resumes.
        allowed_next_tools = []
        next_actions = []
        reported_runnable_task_ids = []
        state["active_task_ids"] = []
    else:
        state["active_task_ids"] = list(reported_runnable_task_ids)

    return {
        "terminal_status": terminal_status,
        "stop_reason": stop_reason,
        "next_actions": next_actions,
        "retry_budget": {
            "max_stage_retries": max_retries,
            "attempts": stage_attempts,
            "can_retry": retryable,
        },
        "allowed_next_tools": allowed_next_tools,
        "clarification_request": clarification_request,
        "pending_questions": pending_questions,
        "error_kind": error_kind,
        "planner_version": "2",
        "workflow_name": workflow_name,
        "request_mode": request_mode,
        "response_mode": response_mode,
        "current_task_id": current_task_id,
        "runnable_task_ids": reported_runnable_task_ids,
    }
