"""Prepare the task envelope from a plain-language request."""

from copy import deepcopy
from typing import Any, Dict, List

from . import (
    checkpoints as checkpoint_store, clarifications as clarification_rules,
    contracts as request_contracts, controller as run_controller, goal_validation as goal_checks,
    planning_agents, repair as goal_repair, runtime as runtime_services, stage as stage_control,
    state as run_state,
)
from .checkpoints import _consume_force_rerun, _invalidate_downstream_outputs
from .clarifications import (
    _apply_request_text_binding_interval_constraints_to_envelope,
    _build_request_workbench_followup_prompt, _clarification_qa_history, _effective_intake_request_text,
    _finish_intake_out_of_scope, _intake_should_ask_aso_restatement, _intake_should_close_out_of_scope,
    _normalize_questions_input, _pause_intake_for_aso_restatement, _render_request_workbench_history,
    _update_goal_intake_clarification_from_payload,
)
from .contracts import _finalize_request_envelope_contract
from .design_goals import (
    _merge_preseeded_exon_targets, _merge_preseeded_isoform_objectives,
    _merge_preseeded_structured_goal_overlay,
)
from .goal_validation import (
    _clarification_questions_for_request_issues, _merge_validation_questions_into_intake,
    _single_design_structured_goal_from_request_envelope, _validation_has_blocked_design_tasks,
)
from .model_calls import _request_parse_contract_errors
from .orthologs import _preflight_request_design_genes
from .repair import _goal_audit_repair_feedback
from .state import _state_path_to_obj
from .task_graph import (
    _default_request_id, _request_text_cache_key, _request_text_is_analysis_only_artifact_request,
)
from .tasks import (
    _obligation_audit_source, _request_envelope_has_complete_design_goals,
    _sync_request_metadata_from_envelope,
)
from .tiling import _request_text_from_payload
from agents import function_tool
from aso_agents.async_utils import run_async_from_sync
from aso_agents.structured_outputs import _synthesized_design_goal_schema


@function_tool
def tool_parse_goal_request(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic goal tool: parse free-text request into initial structured goal artifacts."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    run_state._mark_last_tool(state, "tool_parse_goal_request", "started")
    run_state._save_state(state_path, state, snapshot_reason="tool_parse_goal_started")
    prior_intake_error = (
        deepcopy(state.get("last_error"))
        if isinstance(state.get("last_error"), dict)
        and str(state["last_error"].get("stage") or "").strip() == "intake"
        and str(state["last_error"].get("failed_tool") or "").strip()
        == "tool_parse_goal_request"
        else {}
    )
    force_stage = _consume_force_rerun(state, "intake", bool(force_rerun))
    run_dir = state.get("run_dir")
    canonical_request_envelope = (
        deepcopy(state.get("canonical_request_envelope"))
        if isinstance(state.get("canonical_request_envelope"), dict)
        else {}
    )
    if force_stage:
        canonical_request_envelope = {}

    if force_stage and isinstance(run_dir, str) and run_dir.strip():
        invalidation = _invalidate_downstream_outputs(
            state,
            run_dir=run_dir.strip(),
            restart_stage="intake",
            issue_summary=(issue_summary or "Goal parsing rerun requested; downstream outputs invalidated.").strip(),
            reason="stage_rerun_intake",
        )
        run_state._event(
            state,
            "invalidation",
            f"Invalidated {len(invalidation.get('removed_paths') or [])} downstream artifacts before goal parsing rerun.",
        )
        state["artifacts"] = run_state._discover_core_artifacts(run_dir.strip())
        run_dir = state.get("run_dir")

    if isinstance(run_dir, str) and run_dir.strip() and not force_stage:
        goal_intake_path = run_state._run_path(run_dir.strip(), "goal_intake.json")
        cached_goal_request_mismatch = False
        if goal_intake_path.exists():
            state_request_text = str(state.get("request") or "").strip()
            cached_request_text_for_match = ""
            request_txt_path = run_state._run_path(run_dir.strip(), "request.txt")
            try:
                if request_txt_path.exists():
                    cached_request_text_for_match = request_txt_path.read_text(encoding="utf-8", errors="replace")
                else:
                    cached_probe = run_state._read_json(goal_intake_path)
                    cached_request_text_for_match = str(cached_probe.get("request") or "").strip() if isinstance(cached_probe, dict) else ""
            except Exception:
                cached_request_text_for_match = ""
            cached_goal_request_mismatch = bool(
                state_request_text
                and cached_request_text_for_match
                and _request_text_cache_key(state_request_text) != _request_text_cache_key(cached_request_text_for_match)
            )
        if goal_intake_path.exists() and not cached_goal_request_mismatch:
            try:
                cached_payload = run_state._read_json(goal_intake_path)
            except Exception:
                cached_payload = {}
            cached_final_payload = (
                cached_payload.get("final_payload")
                if isinstance(cached_payload.get("final_payload"), dict)
                else {}
            )
            cached_status = str(cached_final_payload.get("status") or "unknown").strip().lower()
            cached_ready = cached_status == "ready"
            cached_questions = _normalize_questions_input(cached_final_payload.get("questions")) if not cached_ready else []
            cached_structured_goal = (
                cached_final_payload.get("structured_goal")
                if isinstance(cached_final_payload.get("structured_goal"), dict)
                else {}
            )
            cached_request_text = _request_text_from_payload(cached_payload, run_dir.strip()) or str(state.get("request") or "").strip()
            cached_without_envelope = (
                cached_status == "need_clarification"
                and not cached_structured_goal
                and not cached_payload.get("request_envelope")
                and not cached_final_payload.get("request_envelope")
            )
            cached_request_envelope = {} if cached_without_envelope else request_contracts._build_request_envelope(
                request_text=cached_request_text,
                request_id=_default_request_id(cached_request_text, run_dir.strip()),
                structured_goal=cached_structured_goal,
                raw_envelope=(
                    cached_payload.get("request_envelope")
                    if isinstance(cached_payload.get("request_envelope"), dict)
                    else cached_final_payload.get("request_envelope")
                    if isinstance(cached_final_payload.get("request_envelope"), dict)
                    else {}
                ),
            )
            cached_qa_history = _clarification_qa_history(state)
            if _intake_should_close_out_of_scope(cached_request_text, cached_qa_history):
                return _finish_intake_out_of_scope(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_parse_goal_request",
                )
            # Use the same scope checks on resume as on first intake. A
            # reviewed question can be a complete request in its own right.
            if _intake_should_ask_aso_restatement(cached_request_text, cached_qa_history):
                return _pause_intake_for_aso_restatement(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_parse_goal_request",
                )
            _apply_request_text_binding_interval_constraints_to_envelope(
                cached_request_envelope,
                cached_request_text,
                cached_qa_history,
            )
            cached_payload["request_envelope"] = deepcopy(cached_request_envelope)
            cached_final_payload["request_envelope"] = deepcopy(cached_request_envelope)
            cached_design_ready = bool(cached_ready and isinstance(cached_structured_goal, dict) and cached_structured_goal)
            checkpoint_store._save_goal_payload(
                run_dir.strip(),
                cached_payload if isinstance(cached_payload, dict) else {},
                cached_structured_goal if isinstance(cached_structured_goal, dict) else {},
                cached_final_payload if isinstance(cached_final_payload, dict) else {},
            )
            state["request_envelope"] = deepcopy(cached_request_envelope)
            if not cached_without_envelope:
                _sync_request_metadata_from_envelope(state, cached_request_envelope)
            state["status"] = "goal_parsed_ready" if cached_design_ready else "request_parsed_ready" if cached_ready else "intake_partial"
            state["phase"] = state["status"]
            state["pending_questions"] = cached_questions
            if not cached_ready and cached_questions:
                clarification = state.get("clarification")
                if not isinstance(clarification, dict):
                    clarification = {"isoform_scope_confirmed": False}
                state["clarification"] = _update_goal_intake_clarification_from_payload(
                    clarification,
                    cached_final_payload,
                    cached_questions,
                )
            state["last_error"] = None
            state["artifacts"] = run_state._discover_core_artifacts(run_dir.strip())
            run_state._mark_last_tool(state, "tool_parse_goal_request", "ok")
            run_state._event(
                state,
                state["phase"],
                f"Goal parsing artifacts already exist; using cached status={cached_status}.",
            )
            run_state._save_state(state_path, state, snapshot_reason="tool_parse_goal_idempotent")
            return {
                "status": "ok",
                "state_path": str(_state_path_to_obj(state_path)),
                "run_dir": run_dir.strip(),
                "idempotent": True,
                "intake_status": cached_status,
                "intake_ready": cached_ready,
                "intake_partial": not cached_ready,
            }
        if cached_goal_request_mismatch:
            run_state._event(
                state,
                "intake",
                "Ignored cached goal_intake.json because it belongs to a different request.",
                level="warning",
            )
            if _request_text_is_analysis_only_artifact_request(str(state.get("request") or "")):
                state["run_dir"] = None
                run_dir = None
                run_state._event(
                    state,
                    "intake",
                    "Detached active run_dir so the referenced run remains an input artifact.",
                    level="warning",
                )

    request_text = str(state.get("request") or "").strip()
    if not request_text:
        run_state._mark_last_tool(state, "tool_parse_goal_request", "fatal_error")
        run_state._save_state(state_path, state, snapshot_reason="tool_parse_goal_missing_request")
        return {"status": "fatal_error", "error": "missing_request_text"}

    qa_history = _clarification_qa_history(state)
    if _intake_should_close_out_of_scope(request_text, qa_history):
        return _finish_intake_out_of_scope(
            state=state,
            state_path=state_path,
            tool_name="tool_parse_goal_request",
        )
    if _intake_should_ask_aso_restatement(request_text, qa_history):
        return _pause_intake_for_aso_restatement(
            state=state,
            state_path=state_path,
            tool_name="tool_parse_goal_request",
        )
    effective_request = _effective_intake_request_text(request_text, qa_history)
    if effective_request and effective_request != request_text:
        state["request"] = effective_request
        request_text = effective_request
    prior_candidate_envelope = (
        prior_intake_error.get("candidate_request_envelope")
        if isinstance(
            prior_intake_error.get("candidate_request_envelope"), dict
        )
        else None
    )
    prior_validation_feedback = _goal_audit_repair_feedback(
        prior_intake_error.get("rejected_patches")
    )
    resume_audit_candidate = bool(
        force_stage
        and prior_candidate_envelope
        and not prior_validation_feedback
    )
    request_parse_out = (
        {
            "status": "ready",
            "questions": [],
            "reason": None,
            "request_envelope": deepcopy(prior_candidate_envelope),
        }
        if resume_audit_candidate
        else clarification_rules._request_parse_output_from_envelope_preseed(
            state,
            qa_history,
        )
    )
    reused_envelope_preseed = bool(request_parse_out)
    if resume_audit_candidate:
        run_state._event(
            state,
            "intake",
            "Resumed contract audit from the preserved workbench envelope.",
        )
    elif reused_envelope_preseed:
        run_state._event(
            state,
            "intake",
            "Reused the parent-validated scoped request envelope for child intake.",
        )
    else:
        workbench_prompt = (
            _build_request_workbench_followup_prompt(
                request_text,
                qa_history,
                prior_candidate_envelope
                or (
                    state.get("request_envelope")
                    if isinstance(state.get("request_envelope"), dict)
                    else None
                ),
                prior_validation_feedback,
            )
            if qa_history or prior_candidate_envelope or prior_validation_feedback
            else request_text
        )
        try:
            request_parse_out = run_async_from_sync(
                lambda: planning_agents._run_verified_request_workbench_agent_once(
                    workbench_prompt, request_evidence=(request_text + "\n\nClarification history:\n"
                        + _render_request_workbench_history(qa_history) if qa_history else request_text),
                )
            )
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_parse_goal_request",
                stage_name="intake",
                phase="tool_parse_goal_failed",
                error_kind="tool_parse_goal_failed",
                error_message=f"request_workbench_step_failed: {exc}",
            )

    if not isinstance(request_parse_out, dict):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_parse_goal_request",
            stage_name="intake",
            phase="tool_parse_goal_failed",
            error_kind="tool_parse_goal_failed",
            error_message="request_workbench_step_invalid_payload",
        )
    request_model_error = str(request_parse_out.get("error") or "").strip()
    if request_model_error:
        request_model_reason = str(request_parse_out.get("reason") or "").strip()
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_parse_goal_request",
            stage_name="intake",
            phase="tool_parse_goal_failed",
            error_kind="request_workbench_model_failed",
            error_message=(
                f"{request_model_error}: {request_model_reason}"
                if request_model_reason
                else request_model_error
            ),
            details={"model_reason": request_model_reason}
            if request_model_reason
            else None,
        )

    request_contract_errors = _request_parse_contract_errors(
        request_parse_out,
        reused_envelope_preseed=reused_envelope_preseed,
    )
    if request_contract_errors:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_parse_goal_request",
            stage_name="intake",
            phase="tool_parse_goal_failed",
            error_kind="request_workbench_invalid_output",
            error_message="request_workbench_output_failed_validation",
            details={"validation_errors": request_contract_errors},
        )

    request_status = str(request_parse_out.get("status") or "").strip().lower()
    if request_status == "out_of_scope":
        return _finish_intake_out_of_scope(
            state=state,
            state_path=state_path,
            tool_name="tool_parse_goal_request",
        )
    request_envelope = (
        request_parse_out.get("request_envelope")
        if isinstance(request_parse_out.get("request_envelope"), dict)
        else {}
    )
    request_questions = _normalize_questions_input(request_parse_out.get("questions")) if request_status != "ready" else []
    final_payload: Dict[str, Any] = {"status": "ready"}
    if request_envelope:
        request_envelope = request_contracts._build_request_envelope(
            request_text=request_text,
            request_id=_default_request_id(request_text, str(run_dir or "")),
            structured_goal=None,
            raw_envelope=request_envelope,
            finalize_design_contract=False,
        )
        final_payload["request_envelope"] = deepcopy(request_envelope)
    if request_status != "ready":
        final_payload["status"] = "need_clarification"
        final_payload["questions"] = request_questions
        if isinstance(request_parse_out.get("clarification_requirements"), list):
            final_payload["clarification_requirements"] = deepcopy(
                request_parse_out["clarification_requirements"]
            )
        if str(request_parse_out.get("reason") or "").strip():
            final_payload["reason"] = str(request_parse_out.get("reason") or "").strip()
        structured_goal = {}
    else:
        structured_goal = {}
        design_task_count = 0
        task_contract_goal: Dict[str, Any] = {}
        if request_envelope:
            repaired_request = goal_repair._repair_request_envelope_if_needed(
                request_text=request_text,
                run_dir=str(run_dir or ""),
                structured_goal=structured_goal,
                request_envelope=request_envelope,
                qa_history=qa_history,
                semantic_audit=True,
                required_goal_fields=_synthesized_design_goal_schema()["required"],
            )
            if repaired_request.get("status") == "model_failure":
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_parse_goal_request",
                    stage_name="intake",
                    phase="tool_parse_goal_failed",
                    error_kind="goal_contract_audit_failed",
                    error_message=str(
                        repaired_request.get("reason")
                        or "goal_contract_audit_failed"
                    ).strip(),
                    details={
                        "candidate_request_envelope": deepcopy(
                            request_envelope
                        ),
                        **{
                            key: deepcopy(value)
                            for key, value in repaired_request.items()
                            if key not in {"status", "reason"}
                        },
                    },
                )
            if repaired_request.get("status") != "ready":
                final_payload["status"] = "need_clarification"
                final_payload["questions"] = _normalize_questions_input(repaired_request.get("questions"))
                if str(repaired_request.get("reason") or "").strip():
                    final_payload["reason"] = str(repaired_request.get("reason") or "").strip()
            else:
                request_envelope = (
                    repaired_request.get("request_envelope")
                    if isinstance(repaired_request.get("request_envelope"), dict)
                    else request_envelope
                )
                canonical_request_envelope = deepcopy(request_envelope)
                final_payload["request_envelope"] = deepcopy(request_envelope)
        if str(final_payload.get("status") or "ready").strip().lower() != "ready":
            request_status = "need_clarification"
            structured_goal = {}
        else:
            design_tasks = [
                task
                for task in (request_envelope.get("tasks") or [])
                if isinstance(task, dict) and str(task.get("task_type") or "").strip().lower() == "design_new_asos"
            ]
            design_task_count = len(design_tasks)
            if request_envelope and design_task_count == 1:
                task_contract_goal = _single_design_structured_goal_from_request_envelope(request_envelope)
        if str(final_payload.get("status") or "ready").strip().lower() != "ready":
            request_status = "need_clarification"
            structured_goal = {}
        elif task_contract_goal:
            structured_goal = task_contract_goal
            runtime = runtime_services._goal_runtime_module()
            normalize_intake_output = getattr(runtime, "_normalize_intake_output", None)
            if callable(normalize_intake_output):
                normalized_goal_payload = normalize_intake_output(
                    {"status": "ready", "structured_goal": structured_goal},
                    request_text=request_text,
                )
                normalized_goal = (
                    normalized_goal_payload.get("structured_goal")
                    if isinstance(normalized_goal_payload, dict)
                    and isinstance(normalized_goal_payload.get("structured_goal"), dict)
                    else {}
                )
                if normalized_goal:
                    structured_goal = _single_design_structured_goal_from_request_envelope(
                        request_contracts._build_request_envelope(
                            request_text=request_text,
                            request_id=_default_request_id(request_text, str(run_dir or "")),
                            structured_goal=normalized_goal,
                            raw_envelope=request_envelope,
                        )
                    ) or normalized_goal
            # A complete design task in the request envelope takes this fast
            # path and never calls run_goal_intake_step. Reconcile quoted user
            # obligations here as well; otherwise a valid task contract can
            # silently lose a physical site, count, or accessibility rule.
            audit_obligations = getattr(runtime, "_audit_request_obligations", None)
            if callable(audit_obligations):
                obligation_request, obligation_history = _obligation_audit_source(state, request_text, qa_history)
                audited = run_async_from_sync(
                    lambda: audit_obligations(
                        {"status": "ready", "structured_goal": deepcopy(structured_goal),
                         "request_envelope": deepcopy(request_envelope)},
                        obligation_request, obligation_history,
                    )
                )
                if not isinstance(audited, dict) or audited.get("status") not in {"ready", "need_clarification"}:
                    return checkpoint_store._tool_failure(
                        state=state, state_path=state_path,
                        tool_name="tool_parse_goal_request", stage_name="intake",
                        phase="tool_parse_goal_failed", error_kind="request_obligation_audit_failed",
                        error_message=(str(audited.get("reason") or "request_obligation_audit_invalid_status")
                                       if isinstance(audited, dict) else "request_obligation_audit_invalid_status"),
                        details={"request_obligation_audit_result": deepcopy(audited),
                                 "candidate_request_envelope": deepcopy(request_envelope)},
                    )
                if isinstance(audited.get("request_obligation_audit"), dict):
                    final_payload["request_obligation_audit"] = deepcopy(
                        audited["request_obligation_audit"]
                    )
                if audited.get("status") == "ready":
                    audited_goal = audited.get("structured_goal")
                    audited_envelope = audited.get("request_envelope")
                    if isinstance(audited_goal, dict) and audited_goal:
                        structured_goal = audited_goal
                    if isinstance(audited_envelope, dict) and audited_envelope:
                        request_envelope = audited_envelope
                    # Child preseeds read this canonical copy, not the runtime
                    # envelope. Keep the independently audited constraints.
                    canonical_request_envelope = deepcopy(request_envelope)
                else:
                    final_payload["status"] = "need_clarification"
                    final_payload["questions"] = _normalize_questions_input(audited.get("questions"))
                    for key in ("reason", "clarification_requirements"):
                        if key in audited:
                            final_payload[key] = deepcopy(audited[key])
            final_payload["structured_goal"] = structured_goal
        elif request_envelope and design_task_count == 1:
            runtime = runtime_services._goal_runtime_module()
            run_intake_step = getattr(runtime, "run_goal_intake_step", None)
            if not callable(run_intake_step):
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_parse_goal_request",
                    stage_name="intake",
                    phase="tool_parse_goal_failed",
                    error_kind="tool_parse_goal_failed",
                    error_message="runtime_run_goal_intake_step_missing",
                    fatal=True,
                )
            try:
                intake_out = run_async_from_sync(
                    lambda: run_intake_step(request_text, qa_history)
                )
            except Exception as exc:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_parse_goal_request",
                    stage_name="intake",
                    phase="tool_parse_goal_failed",
                    error_kind="tool_parse_goal_failed",
                    error_message=f"goal_intake_step_failed: {exc}",
                )
            if not isinstance(intake_out, dict):
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_parse_goal_request",
                    stage_name="intake",
                    phase="tool_parse_goal_failed",
                    error_kind="tool_parse_goal_failed",
                    error_message="goal_intake_step_invalid_payload",
                )
            if intake_out.get("status") == "model_failure":
                return checkpoint_store._tool_failure(
                    state=state, state_path=state_path,
                    tool_name="tool_parse_goal_request", stage_name="intake",
                    phase="tool_parse_goal_failed", error_kind="request_obligation_audit_failed",
                    error_message=str(intake_out.get("reason") or "request_obligation_audit_failed"),
                    details={"request_obligation_audit_result": deepcopy(intake_out),
                             "candidate_request_envelope": deepcopy(request_envelope)},
                )
            final_payload.update(dict(intake_out))
            structured_goal = (
                final_payload.get("structured_goal")
                if isinstance(final_payload.get("structured_goal"), dict)
                else {}
            )
            if isinstance(structured_goal, dict) and structured_goal:
                restored_scope = _merge_preseeded_structured_goal_overlay(
                    structured_goal,
                    state.get("design_objective_preseed"),
                )
                restored_objectives = _merge_preseeded_isoform_objectives(
                    structured_goal,
                    state.get("design_objective_preseed"),
                )
                restored_exon_targets = _merge_preseeded_exon_targets(
                    structured_goal,
                    state.get("design_objective_preseed"),
                )
                normalize_intake_output = getattr(runtime, "_normalize_intake_output", None)
                if callable(normalize_intake_output):
                    normalized_goal_payload = normalize_intake_output(
                        {"status": "ready", "structured_goal": structured_goal},
                        request_text=request_text,
                    )
                    normalized_goal = (
                        normalized_goal_payload.get("structured_goal")
                        if isinstance(normalized_goal_payload, dict)
                        and isinstance(normalized_goal_payload.get("structured_goal"), dict)
                        else {}
                    )
                    if normalized_goal:
                        structured_goal = normalized_goal
                        final_payload["structured_goal"] = structured_goal
                        restored_scope += _merge_preseeded_structured_goal_overlay(
                            structured_goal,
                            state.get("design_objective_preseed"),
                        )
                        restored_objectives += _merge_preseeded_isoform_objectives(
                            structured_goal,
                            state.get("design_objective_preseed"),
                        )
                        restored_exon_targets += _merge_preseeded_exon_targets(
                            structured_goal,
                            state.get("design_objective_preseed"),
                        )
                if restored_scope or restored_objectives or restored_exon_targets:
                    final_payload["structured_goal"] = structured_goal
                    restored_parts: List[str] = []
                    if restored_scope:
                        restored_parts.append(f"{restored_scope} scoped-goal field(s)")
                    if restored_objectives:
                        restored_parts.append(f"{restored_objectives} isoform objective(s)")
                    if restored_exon_targets:
                        restored_parts.append(f"{restored_exon_targets} exon-target field(s)")
                    run_state._event(
                        state,
                        "intake",
                        f"Restored {' and '.join(restored_parts)} from the scoped design task after goal parsing.",
                    )
                apply_parameter_constraints = getattr(runtime, "apply_parameter_constraints_to_goal", None)
                if callable(apply_parameter_constraints):
                    try:
                        structured_goal = apply_parameter_constraints(structured_goal, request_text)
                        final_payload["structured_goal"] = structured_goal
                    except Exception as exc:
                        run_state._event(
                            state,
                            "intake",
                            f"Parameter constraint normalization from request text failed: {exc}",
                            level="warning",
                        )
            if request_envelope:
                request_envelope = request_contracts._build_request_envelope(
                    request_text=request_text,
                    request_id=_default_request_id(request_text, str(run_dir or "")),
                    structured_goal=structured_goal,
                    raw_envelope=request_envelope,
                )
                repaired_request = goal_repair._repair_request_envelope_if_needed(
                    request_text=request_text,
                    run_dir=str(run_dir or ""),
                    structured_goal=structured_goal,
                    request_envelope=request_envelope,
                    qa_history=qa_history,
                    semantic_audit=True,
                    required_goal_fields=_synthesized_design_goal_schema()["required"],
                )
                if repaired_request.get("status") == "model_failure":
                    return checkpoint_store._tool_failure(
                        state=state,
                        state_path=state_path,
                        tool_name="tool_parse_goal_request",
                        stage_name="intake",
                        phase="tool_parse_goal_failed",
                        error_kind="goal_contract_audit_failed",
                        error_message=str(
                            repaired_request.get("reason")
                            or "goal_contract_audit_failed"
                        ).strip(),
                        details={
                            "candidate_request_envelope": deepcopy(
                                request_envelope
                            ),
                            **{
                                key: deepcopy(value)
                                for key, value in repaired_request.items()
                                if key not in {"status", "reason"}
                            },
                        },
                    )
                if repaired_request.get("status") != "ready":
                    final_payload["status"] = "need_clarification"
                    final_payload["questions"] = _normalize_questions_input(repaired_request.get("questions"))
                    if str(repaired_request.get("reason") or "").strip():
                        final_payload["reason"] = str(repaired_request.get("reason") or "").strip()
                else:
                    request_envelope = (
                        repaired_request.get("request_envelope")
                        if isinstance(repaired_request.get("request_envelope"), dict)
                        else request_envelope
                    )
                    if not canonical_request_envelope:
                        canonical_request_envelope = deepcopy(request_envelope)
                final_payload["request_envelope"] = deepcopy(request_envelope)
        else:
            structured_goal = {}
    run_dir_now = run_dir.strip() if isinstance(run_dir, str) and run_dir.strip() else ""
    if not run_dir_now:
        runtime = runtime_services._goal_runtime_module()
        make_run_dir = getattr(runtime, "_make_run_dir", None)
        if not callable(make_run_dir):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_parse_goal_request",
                stage_name="intake",
                phase="tool_parse_goal_failed",
                error_kind="tool_parse_goal_failed",
                error_message="runtime_make_run_dir_missing",
                fatal=True,
            )
        try:
            run_dir_now = str(make_run_dir(structured_goal if isinstance(structured_goal, dict) and structured_goal else None))
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_parse_goal_request",
                stage_name="intake",
                phase="tool_parse_goal_failed",
                error_kind="tool_parse_goal_failed",
                error_message=f"make_run_dir_failed: {exc}",
            )
        state["run_dir"] = run_dir_now
        state_path = run_controller._relocate_agentic_state_into_run_dir(state, state_path, run_dir_now)
    else:
        state_path = run_controller._relocate_agentic_state_into_run_dir(state, state_path, run_dir_now)
    payload_seed = {"request": request_text, "qa_history": qa_history}
    pending_without_envelope = (
        final_payload.get("status") == "need_clarification"
        and not request_envelope
        and not structured_goal
    )
    request_envelope = {} if pending_without_envelope else request_contracts._build_request_envelope(
        request_text=request_text,
        request_id=_default_request_id(request_text, run_dir_now),
        structured_goal=structured_goal if isinstance(structured_goal, dict) else {},
        raw_envelope=(
            final_payload.get("request_envelope")
            if isinstance(final_payload.get("request_envelope"), dict)
            else {}
        ),
    )
    payload_seed["request_envelope"] = deepcopy(request_envelope)
    final_payload["request_envelope"] = deepcopy(request_envelope)
    run_dir_now, payload_seed, structured_goal, final_payload, _renamed, state_path = checkpoint_store._maybe_rename_run_dir_with_gene(
        state=state,
        payload=payload_seed,
        structured_goal=structured_goal if isinstance(structured_goal, dict) else {},
        final_payload=final_payload if isinstance(final_payload, dict) else {},
        reason="goal_parse",
        state_path=state_path,
    )
    request_envelope = {} if pending_without_envelope else request_contracts._build_request_envelope(
        request_text=request_text,
        request_id=_default_request_id(request_text, run_dir_now),
        structured_goal=structured_goal if isinstance(structured_goal, dict) else {},
        raw_envelope=(
            final_payload.get("request_envelope")
            if isinstance(final_payload.get("request_envelope"), dict)
            else request_envelope
        ),
    )
    flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
    if (
        str(final_payload.get("status") or "ready").strip().lower() == "ready"
        and not bool(flags.get("skip_ensembl_check", False))
        and any(
            isinstance(task, dict)
            and str(task.get("task_type") or "").strip().lower() == "design_new_asos"
            for task in (request_envelope.get("tasks") or [])
        )
    ):
        gene_preflight = _preflight_request_design_genes(request_envelope)
        request_envelope = (
            gene_preflight.get("request_envelope")
            if isinstance(gene_preflight.get("request_envelope"), dict)
            else request_envelope
        )
        request_envelope = _finalize_request_envelope_contract(request_envelope)
        if gene_preflight.get("status") == "unavailable":
            state["request_envelope"] = deepcopy(request_envelope)
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_parse_goal_request",
                stage_name="intake",
                phase="tool_parse_goal_failed",
                error_kind="gene_preflight_unavailable",
                error_message="parent_design_gene_preflight_unavailable",
                details={
                    "service_errors": gene_preflight.get("service_errors") or [],
                    "retryable_external_service": True,
                    "external_service": "ensembl",
                },
            )
        if gene_preflight.get("status") == "blocked":
            final_payload["status"] = "need_clarification"
            final_payload["questions"] = _clarification_questions_for_request_issues([], request_envelope)
            final_payload["reason"] = "At least one design task has an unresolved gene identifier."
            final_payload["gene_preflight"] = {
                "status": "blocked",
                "blocked_task_ids": [
                    str(item.get("task_id") or "").strip()
                    for item in (gene_preflight.get("blocked_tasks") or [])
                    if isinstance(item, dict) and str(item.get("task_id") or "").strip()
                ],
            }
        else:
            final_payload["gene_preflight"] = {"status": "complete"}
    payload_seed["request_envelope"] = deepcopy(request_envelope)
    final_payload["request_envelope"] = deepcopy(request_envelope)

    intake_status = str(final_payload.get("status") or "").strip().lower()
    intake_questions = _normalize_questions_input(final_payload.get("questions")) if intake_status != "ready" else []
    validation = goal_checks._request_validation_summary(request_envelope)
    blocked_queue = validation.get("clarification_queue") if isinstance(validation.get("clarification_queue"), list) else []
    blocked_questions = (
        _clarification_questions_for_request_issues([], request_envelope)
        if blocked_queue or validation.get("orphan_blocked_tasks")
        else []
    )
    if intake_status != "ready" and blocked_queue:
        intake_questions = _merge_validation_questions_into_intake(intake_questions, validation)
        final_payload["questions"] = intake_questions
    has_runnable_tasks = bool(validation.get("runnable_task_ids"))
    must_pause_for_design = bool(
        validation.get("orphan_blocked_tasks")
        or _validation_has_blocked_design_tasks(validation)
    )
    if intake_status == "ready" and blocked_questions and (must_pause_for_design or not has_runnable_tasks):
        intake_status = "need_clarification"
        final_payload["status"] = "need_clarification"
        final_payload["questions"] = blocked_questions
        intake_questions = blocked_questions
    elif intake_status == "ready" and blocked_queue:
        final_payload["blocked_tasks"] = deepcopy(blocked_queue)
    payload_seed["request_envelope"] = deepcopy(request_envelope)
    final_payload["request_envelope"] = deepcopy(request_envelope)
    runtime = runtime_services._goal_runtime_module()
    persist_outputs = getattr(runtime, "_persist_outputs", None)
    if callable(persist_outputs):
        try:
            persist_outputs(run_dir_now, request_text, final_payload, qa_history)
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_parse_goal_request",
                stage_name="intake",
                phase="tool_parse_goal_failed",
                error_kind="tool_parse_goal_failed",
                error_message=f"persist_intake_outputs_failed: {exc}",
                details={"run_dir": run_dir_now},
            )
    checkpoint_store._save_goal_payload(run_dir_now, payload_seed, structured_goal, final_payload)
    state["request_envelope"] = deepcopy(request_envelope)
    if intake_status == "ready" and canonical_request_envelope:
        state["canonical_request_envelope"] = deepcopy(
            canonical_request_envelope
        )
    if not pending_without_envelope:
        _sync_request_metadata_from_envelope(state, request_envelope)
    design_goals_ready = _request_envelope_has_complete_design_goals(
        request_envelope
    )
    if intake_status == "ready" and (
        (isinstance(structured_goal, dict) and bool(structured_goal))
        or design_goals_ready
    ):
        state["status"] = "goal_parsed_ready"
        state["phase"] = "goal_parsed_ready"
    elif intake_status == "ready":
        state["status"] = "request_parsed_ready"
        state["phase"] = "request_parsed_ready"
    else:
        state["status"] = "intake_partial"
        state["phase"] = "intake_partial"
    state["last_error"] = None
    state["pending_questions"] = intake_questions if state["status"] == "intake_partial" else []
    if state["status"] == "intake_partial" and intake_questions:
        clarification = state.get("clarification")
        if not isinstance(clarification, dict):
            clarification = {"isoform_scope_confirmed": False}
        state["clarification"] = _update_goal_intake_clarification_from_payload(
            clarification,
            final_payload,
            intake_questions,
        )
    state["artifacts"] = run_state._discover_core_artifacts(run_dir_now)
    if str(state.get("status") or "").strip().lower() == "intake_partial":
        run_state._mark_last_tool(state, "tool_parse_goal_request", "ok")
        run_state._event(state, "intake_partial", "Goal parsing completed with pending clarification questions.")
        run_state._save_state(state_path, state, snapshot_reason="tool_parse_goal_partial")
        return {
            "status": "ok",
            "state_path": str(_state_path_to_obj(state_path)),
            "run_dir": state.get("run_dir"),
            "intake_partial": True,
            "intake_status": intake_status or "need_clarification",
            "pending_questions": intake_questions,
        }
    if str(state.get("status") or "").strip().lower() == "request_parsed_ready":
        run_state._mark_last_tool(state, "tool_parse_goal_request", "ok")
        run_state._event(state, "request_parsed_ready", "Request workbench intake classified a non-design workflow.")
        run_state._save_state(state_path, state, snapshot_reason="tool_parse_request_ready")
        return {
            "status": "ok",
            "state_path": str(_state_path_to_obj(state_path)),
            "run_dir": state.get("run_dir"),
            "request_ready": True,
            "request_mode": request_envelope.get("request_mode"),
            "workflow_name": request_envelope.get("workflow_name"),
        }
    run_state._save_state(state_path, state, snapshot_reason="tool_parse_goal_pre_promote")
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_parse_goal_request",
        status="goal_parsed_ready",
        phase="goal_parsed_ready",
        message="Goal request parsed into initial structured artifacts.",
        snapshot_reason="tool_parse_goal_complete",
    )
