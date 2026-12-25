"""Execute analysis, comparison and response tasks from the active plan."""

import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from . import (
    artifact_paths as input_paths, artifacts as file_inventory, checkpoints as checkpoint_store,
    clarifications as clarification_rules, comparisons as set_comparison, contracts as request_contracts,
    controller as run_controller, design_goals as goal_preparation, evaluation as set_evaluation,
    exports as report_exports, goal_validation as goal_checks, model_calls, outcomes as workflow_outcomes,
    provided_inputs, recommendations as panel_review, references as reference_checks,
    stage as stage_control, state as run_state, task_graph as task_dependencies, tasks as task_results,
    workbench as workbench_agents,
)
from agents import function_tool
from aso_agents.async_utils import run_async_from_sync
from aso_agents.evaluation_evidence import bind_assessment_measurements
from aso_agents.excel_values import excel_cell_value as _v2_excel_cell_value
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.reporting_contracts import report_field_definitions
from aso_agents.sequence_orientation import molecule_key


def _run_workbench_response_sync(payload: Dict[str, Any], *, artifact_dir=None) -> Dict[str, Any]:
    return run_async_from_sync(lambda: workbench_agents._run_workbench_response_agent_once(payload, artifact_dir=artifact_dir))


def _run_sandbox_analysis_sync(payload: Dict[str, Any]) -> Dict[str, Any]:
    return run_async_from_sync(lambda: workbench_agents._run_sandbox_analysis_agent_once(payload))


def _run_analysis_contract_review_sync(payload: Dict[str, Any]) -> Dict[str, Any]:
    from ..request_artifact_evidence import collect_request_artifacts
    # Read only paths named in the request and actual required exports. The
    # bounded previews retain their truncation and source metadata.
    paths_text = str(payload.get("request_text") or "") + "\n" + "\n".join(
        json.dumps(path) for path in payload.get("output_paths") or [])
    evidence = collect_request_artifacts(input_paths, paths_text)
    reviewed_payload = {**payload, "file_previews": evidence}
    return run_async_from_sync(lambda: workbench_agents._run_analysis_contract_review_agent_once(reviewed_payload))


@function_tool
def tool_execute_design_task(state_path: str) -> Dict[str, Any]:
    """Atomic V3 task: execute one scoped design_new_asos task as a child agentic run."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_execute_design_task",
        task_type="design_new_asos",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task = prepared["task"]
    task_id = prepared["task_id"]
    task_request_envelope = prepared["task_request_envelope"]
    task_context = prepared["task_context"]
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    existing_artifacts = task_artifacts.get(task_id) if isinstance(task_artifacts.get(task_id), dict) else {}
    child_state_path = str(existing_artifacts.get("child_state_path") or "").strip()
    child_run_dir = str(existing_artifacts.get("child_run_dir") or "").strip()
    resume_answers = (
        deepcopy(existing_artifacts.get("child_resume_answers"))
        if isinstance(existing_artifacts.get("child_resume_answers"), list)
        else None
    )
    resume_summary = str(existing_artifacts.get("child_resume_summary") or "").strip()
    reference_data_root = (
        str(existing_artifacts.get("child_reference_data_root") or "").strip()
        or str(state.get("reference_data_root") or "").strip()
    )
    if reference_data_root:
        reference_data_root = reference_checks._apply_reference_data_root_choice(reference_data_root)
        state["reference_data_root"] = reference_data_root
    evidence_task, task_context = task_results._child_design_evidence_scope(
        task_request_envelope,
        task,
    )
    task_structured_goal = task_context.get("structured_goal") if isinstance(task_context, dict) else {}
    design_objective_preseed = goal_preparation._prepare_design_objective_preseed(
        task_structured_goal,
        task_context,
    )
    completed_dependency_results = task_results._completed_dependency_results_for_task(
        state,
        task,
    )
    direct_artifact_refs = goal_checks._task_context_artifact_refs(task_context)
    direct_artifact_context = (
        file_inventory._build_artifact_context({"artifact_refs": direct_artifact_refs})
        if direct_artifact_refs
        else {}
    )
    scoped_request = task_results._build_scoped_design_request_text(
        str(state.get("request") or ""),
        evidence_task,
        task_request_envelope,
        clarification_rules._clarification_qa_history(state),
        completed_dependency_results=completed_dependency_results,
        direct_artifact_context=direct_artifact_context,
    )
    flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
    try:
        from aso_agents.agentic_runner import run_agentic_pipeline
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_execute_design_task",
            stage_name="intake",
            phase="tool_execute_design_task_failed",
            error_kind="tool_execute_design_task_failed",
            error_message=f"child_runner_import_failed: {exc}",
            fatal=True,
        )

    if not child_run_dir:
        child_run_dir = task_results._child_task_run_dir(run_dir, task_id, task)

    if not child_state_path and child_run_dir:
        child_state_path = str(task_results._find_agentic_state_for_run_dir(child_run_dir) or "").strip()

    if not child_state_path:
        init_result = run_controller.initialize_run_state(
            request=scoped_request,
            skip_router=bool(flags.get("skip_router", False)),
            skip_shortlist=bool(flags.get("skip_shortlist", False)),
            skip_ensembl_check=bool(flags.get("skip_ensembl_check", False)),
            router_max_steps=int(flags.get("router_max_steps") or 25),
            router_log_tool_calls=bool(flags.get("router_log_tool_calls", False)),
            router_debug_dir=str(flags.get("router_debug_dir") or "").strip(),
            router_print_summary=bool(flags.get("router_print_summary", False)),
            run_dir_override=child_run_dir,
            design_objective_preseed=design_objective_preseed,
            request_envelope_preseed=task_request_envelope,
        )
        if str(init_result.get("status") or "").strip().lower() != "ok":
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_execute_design_task",
                stage_name="intake",
                phase="tool_execute_design_task_failed",
                error_kind="tool_execute_design_task_failed",
                error_message=f"child_initialize_failed:{init_result}",
                fatal=True,
            )
        child_state_path = str(init_result.get("state_path") or "").strip()
        obligation_evidence = task_results._scoped_obligation_evidence(state, evidence_task)
        if obligation_evidence and child_state_path:
            child_state = run_state._load_state(child_state_path)
            child_state["request_obligation_evidence"] = obligation_evidence
            run_state._save_state(child_state_path, child_state, snapshot_reason="parent_request_obligation_evidence")

    if child_state_path or child_run_dir:
        artifact_entry = task_artifacts.setdefault(task_id, {})
        if isinstance(artifact_entry, dict):
            if child_state_path:
                artifact_entry["child_state_path"] = child_state_path
            if child_run_dir:
                artifact_entry["child_run_dir"] = child_run_dir
            if reference_data_root:
                artifact_entry["child_reference_data_root"] = reference_data_root
            artifact_entry["child_status"] = "in_progress"
            artifact_entry.setdefault("child_pending_questions", [])
        state["task_artifacts"] = task_artifacts
        run_state._save_state(state_path, state, snapshot_reason="tool_execute_design_task_child_attached")

    child_result: Dict[str, Any] = {}
    child_status = ""
    inherited_resolution_records: List[Dict[str, Any]] = []
    for inherited_resolution_attempt in range(3):
        child_result = run_state._run_agentic_pipeline_to_terminal(
            run_agentic_pipeline=run_agentic_pipeline,
            user_request=scoped_request,
            existing_state_path=child_state_path or None,
            clarification_answers=resume_answers,
            clarification_answer_summary=resume_summary,
            flags=flags,
            max_steps=max(160, int(flags.get("router_max_steps") or 25) * 6),
        )
        child_status = str(child_result.get("status") or "").strip().lower()
        child_state_path = str(child_result.get("state_path") or child_state_path or "").strip()
        child_run_dir = str(child_result.get("run_dir") or child_run_dir or "").strip()
        resume_answers = None
        resume_summary = ""
        if child_status != "needs_user_input":
            break
        if inherited_resolution_attempt >= 2:
            break

        planning = child_result.get("planning") if isinstance(child_result.get("planning"), dict) else {}
        clarification_request = (
            planning.get("clarification_request")
            if isinstance(planning.get("clarification_request"), dict)
            else {}
        )
        child_questions = clarification_rules._normalize_questions_input(child_result.get("pending_questions"))
        inherited_answers = workbench_agents._resolve_child_clarification_from_inherited_context(
            parent_request=str(state.get("request") or ""),
            parent_qa_history=clarification_rules._clarification_qa_history(state),
            task=task,
            task_context=task_context,
            child_questions=child_questions,
            child_reason=str(clarification_request.get("reason") or "").strip(),
            child_context=str(clarification_request.get("context") or "").strip(),
            direct_artifact_context=direct_artifact_context,
            completed_dependency_results=completed_dependency_results,
        )
        if not inherited_answers:
            break
        resume_answers = inherited_answers
        resume_summary = "Child clarification was answered from parent-level inherited request context."
        inherited_resolution_records.append(
            {
                "attempt": inherited_resolution_attempt + 1,
                "answers_recorded": len(inherited_answers),
                "questions": child_questions,
            }
        )
        artifact_entry = task_artifacts.setdefault(task_id, {})
        if isinstance(artifact_entry, dict):
            artifact_entry["child_resume_answers"] = deepcopy(inherited_answers)
            artifact_entry["child_resume_summary"] = resume_summary
            artifact_entry["child_status"] = "resume_requested"
            artifact_entry["child_pending_questions"] = []
            if child_state_path:
                artifact_entry["child_state_path"] = child_state_path
            if child_run_dir:
                artifact_entry["child_run_dir"] = child_run_dir
        state["task_artifacts"] = task_artifacts
        run_state._event(
            state,
            "child_clarification_auto_resolved",
            f"Resolved {len(inherited_answers)} child clarification question(s) for task {task_id} from inherited parent context.",
        )
        run_state._save_state(state_path, state, snapshot_reason="tool_execute_design_task_child_clarification_auto_resolved")

    if child_status == "needs_user_input":
        questions = clarification_rules._normalize_questions_input(child_result.get("pending_questions"))
        reason = "Child design run requires clarification before it can proceed."
        planning = child_result.get("planning") if isinstance(child_result.get("planning"), dict) else {}
        clarification_request = (
            planning.get("clarification_request")
            if isinstance(planning.get("clarification_request"), dict)
            else {}
        )
        if str(clarification_request.get("reason") or "").strip():
            reason = str(clarification_request.get("reason") or "").strip()
        task_results._block_task_for_child_clarification(
            state=state,
            task_id=task_id,
            questions=questions,
            reason=reason,
            child_state_path=child_state_path,
            child_run_dir=child_run_dir,
            clarification_kind=str(clarification_request.get("kind") or "general").strip().lower() or "general",
            restart_stage=str(clarification_request.get("restart_stage") or "resolution").strip().lower() or "resolution",
            context=str(clarification_request.get("context") or "").strip(),
            why_this_matters=str(clarification_request.get("why_this_matters") or "").strip(),
            recommendation=str(clarification_request.get("recommendation") or "").strip(),
            suggested_answers=(
                clarification_request.get("suggested_answers")
                if isinstance(clarification_request.get("suggested_answers"), list)
                else None
            ),
        )
        run_state._mark_last_tool(state, "tool_execute_design_task", "ok")
        run_state._event(state, "task_waiting_for_clarification", f"Scoped design task {task_id} is waiting for clarification.")
        run_state._save_state(state_path, state, snapshot_reason="tool_execute_design_task_blocked")
        return {
            "status": "ok",
            "state_path": str(run_state._state_path_to_obj(state_path)),
            "run_dir": run_dir,
            "task_id": task_id,
            "task_status": "blocked",
            "child_state_path": child_state_path or None,
            "child_run_dir": child_run_dir or None,
            "pending_questions": questions,
            "inherited_resolution_attempts": inherited_resolution_records,
        }

    if child_status != "run_complete":
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_execute_design_task",
            stage_name=f"task:{task_id}",
            phase="tool_execute_design_task_failed",
            error_kind="tool_execute_design_task_failed",
            error_message=f"child_design_run_failed:{child_status or 'unknown'}",
            details={"child_result": child_result},
        )

    child_goal_context = stage_control._goal_payload_context(child_run_dir) if child_run_dir else {}
    child_structured_goal = child_goal_context.get("structured_goal") if isinstance(child_goal_context.get("structured_goal"), dict) else {}
    child_request_envelope = child_goal_context.get("request_envelope") if isinstance(child_goal_context.get("request_envelope"), dict) else {}
    generated_artifacts = panel_review._emit_v2_generated_design_artifacts(child_run_dir) if child_run_dir else {}
    child_artifact_summary = run_state._discover_core_artifacts(child_run_dir) if child_run_dir else {}
    child_integrity = child_result.get("integrity") if isinstance(child_result.get("integrity"), dict) else {}
    report_md_path = run_state._run_path(child_run_dir, "report.md") if child_run_dir else None
    report_excerpt = file_inventory._artifact_excerpt(report_md_path, max_chars=2400) if isinstance(report_md_path, Path) and report_md_path.exists() else ""
    design_outcome = workflow_outcomes._classify_design_outcome(
        child_run_dir=child_run_dir or "",
        task_context=task_context,
        child_status=child_status,
        generated_artifacts=generated_artifacts,
    )

    result_payload = {
        "task_type": "design_new_asos",
        "task_id": task_id,
        "task_label": str(task.get("label") or "").strip() or "design_new_asos",
        "task_context": deepcopy(task_context),
        "child_request": scoped_request,
        "child_status": child_status,
        "child_run_dir": child_run_dir or None,
        "child_state_path": child_state_path or None,
        "child_controller_steps": child_result.get("controller_steps"),
        "inherited_child_clarification_resolutions": deepcopy(inherited_resolution_records),
        "child_structured_goal": deepcopy(child_structured_goal),
        "child_request_envelope": deepcopy(child_request_envelope),
        "child_artifacts": deepcopy(child_artifact_summary),
        "child_integrity": deepcopy(child_integrity),
        "generated_artifacts": deepcopy(generated_artifacts),
        "design_outcome": deepcopy(design_outcome),
        "report_excerpt": report_excerpt,
    }
    markdown_lines = [
        "## Design Task",
        f"- Task: {result_payload['task_label']}.",
        f"- Child run: `{child_run_dir}`." if child_run_dir else "- Child run completed.",
    ]
    child_gene = str(child_structured_goal.get("gene_symbol") or child_structured_goal.get("gene_id") or task_context.get("gene_symbol") or "").strip()
    child_species = str(child_structured_goal.get("species") or task_context.get("species") or "").strip()
    if child_gene or child_species:
        scope_bits = [bit for bit in (child_gene, child_species) if bit]
        markdown_lines.append(f"- Scoped goal: {' / '.join(scope_bits)}.")
    report_md = str(run_state._run_path(child_run_dir, "report.md")) if child_run_dir else ""
    if report_md:
        markdown_lines.append(f"- Report: `{report_md}`.")
    markdown_lines.append(
        f"- Design outcome: {design_outcome.get('outcome_status')} "
        f"({design_outcome.get('candidate_count', 0)} candidate rows; "
        f"{design_outcome.get('unique_sequence_count', 0)} unique sequences)."
    )
    missing_evidence = design_outcome.get("missing_required_evidence")
    if isinstance(missing_evidence, list) and missing_evidence:
        markdown_lines.append(f"- Missing required evidence: {', '.join(str(item) for item in missing_evidence)}.")
    no_candidate_reason = str(design_outcome.get("no_candidate_reason") or "").strip()
    if no_candidate_reason:
        markdown_lines.append(f"- No-candidate reason: {no_candidate_reason}")
    if report_excerpt:
        markdown_lines.extend(["", "### Report Excerpt", report_excerpt])
    result_artifacts = report_exports._write_v2_task_result_files(
        run_dir=run_dir,
        task_id=task_id,
        basename="design_task_result",
        payload=result_payload,
        markdown_text="\n".join(markdown_lines).strip(),
        request_envelope=task_request_envelope,
        task_context=task_context,
    )
    result_artifacts.update(
        {
            "child_run_dir": child_run_dir,
            "child_state_path": child_state_path,
            "child_status": child_status,
            **generated_artifacts,
        }
    )
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name="tool_execute_design_task",
        run_dir=run_dir,
        task_id=task_id,
        status="report_ready",
        phase="report_ready",
        message="Scoped design task completed via child run.",
        artifacts=result_artifacts,
        extra={
            "child_run_dir": child_run_dir,
            "child_state_path": child_state_path,
            "design_outcome": deepcopy(design_outcome),
        },
    )


@function_tool
def tool_answer_question(state_path: str) -> Dict[str, Any]:
    """Atomic V2 task: answer a question-only ASO request without entering design execution."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_answer_question",
        task_type="answer_question",
    )
    if prepared.get("status") != "ok" or prepared.get("needs_user_input"):
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task_id = prepared["task_id"]
    request_envelope = prepared["task_request_envelope"]
    task_context = prepared["task_context"]
    response_meta = task_results._task_scoped_response_metadata(
        parent_request_text=state.get("request"),
        request_envelope=request_envelope,
        task_context=task_context,
    )
    response_request_envelope = response_meta["request_envelope"]
    request_text = str(response_meta.get("request_text") or "")
    retrieval_config = model_calls._normalize_answer_web_retrieval_config(
        task_context,
        request_envelope=response_request_envelope,
        request_text=request_text,
    )
    retrieval_context = model_calls._run_answer_web_retrieval(
        request_text=request_text,
        config=retrieval_config,
    ) if retrieval_config.get("needed") else {"used": False}
    retrieval_artifacts: Dict[str, Any] = {}
    if retrieval_context.get("used"):
        retrieval_artifacts = report_exports._write_v2_task_result_files(
            run_dir=run_dir,
            task_id=task_id,
            basename="answer_question_retrieval",
            payload=retrieval_context,
            request_envelope=response_request_envelope,
            task_context=task_context,
        )
    if retrieval_context.get("used") and retrieval_context.get("required") and not retrieval_context.get("success"):
        return task_results._block_v2_task_for_clarification(
            state=state,
            state_path=state_path,
            tool_name="tool_answer_question",
            run_dir=run_dir,
            task_id=task_id,
            questions=[
                "Web retrieval was required for this answer but did not return usable source evidence. Please provide an official source URL, example notation, or source document to use."
            ],
            reason="Required web retrieval did not return usable source-backed evidence.",
            missing_fields=["required_web_source_evidence"],
            artifacts=retrieval_artifacts,
            clarification_kind="answer_question_web_retrieval",
            restart_stage="intake",
            context=str(retrieval_config.get("reason") or "").strip(),
        )
    explicit_block = goal_checks._explicit_blocked_tasks_by_id(request_envelope, {task_id}).get(task_id)
    if retrieval_context.get("used") and explicit_block:
        explicit_questions = clarification_rules._normalize_questions_input(explicit_block.get("questions"))
        missing_fields = task_dependencies._normalize_text_list(explicit_block.get("missing_fields") or explicit_block.get("issues"))
        if not explicit_questions and missing_fields:
            explicit_questions = [f"Please provide the missing answer-specific choice(s): {', '.join(missing_fields)}."]
        if explicit_questions:
            return task_results._block_v2_task_for_clarification(
                state=state,
                state_path=state_path,
                tool_name="tool_answer_question",
                run_dir=run_dir,
                task_id=task_id,
                questions=explicit_questions,
                reason=str(explicit_block.get("reason") or "Clarification is required before finalizing the answer.").strip(),
                missing_fields=missing_fields,
                artifacts=retrieval_artifacts,
                clarification_kind="answer_question",
                restart_stage="intake",
                context="External source retrieval completed; remaining questions require user-specific choices.",
            )
    if file_inventory._analysis_local_inputs(response_request_envelope):
        return _execute_sandbox_analysis(
            prepared, tool_name="tool_answer_question", response_basename="answer_question",
            retrieval_context=retrieval_context, retrieval_artifacts=retrieval_artifacts,
        )
    artifact_context = file_inventory._build_artifact_context(response_request_envelope)
    completed_context, completed_tasks = task_results._collect_completed_task_outputs(state, exclude_task_id=task_id)
    response = task_results._build_deterministic_question_response(
        request_text=request_text,
        request_summary=str(response_meta.get("request_summary") or ""),
        completed_tasks=completed_tasks,
    )
    if not isinstance(response, dict):
        response_payload = {
            "task_type": "answer_question",
            "installed_report_definitions": report_field_definitions(),
            "request_text": request_text,
            "clarification_history": clarification_rules._clarification_qa_history(state, active_only=True),
            "request_summary": response_meta.get("request_summary"),
            "artifact_context": artifact_context,
            "request_envelope": response_request_envelope,
            "task_context": task_context,
            "completed_task_context": completed_context,
            "completed_tasks": completed_tasks,
        }
        if retrieval_context.get("used"):
            response_payload["retrieval_context"] = retrieval_context
        response = _run_workbench_response_sync(response_payload)
    if retrieval_context.get("used"):
        response["retrieval"] = retrieval_context
    markdown_text = str(response.get("markdown") or response.get("answer_summary") or "").strip()
    if not markdown_text:
        markdown_text = str(response.get("answer_summary") or "No answer generated.").strip()
    if task_results._should_finalize_current_task(state, task_id):
        final_artifacts = report_exports._write_v2_response_outputs(
            run_dir=run_dir,
            markdown_text=markdown_text,
            response_payload=response,
            response_basename="answer_question",
            title=str(response_meta.get("title") or "ASO Answer"),
        )
        if retrieval_artifacts:
            final_artifacts.update({f"retrieval_{key}": value for key, value in retrieval_artifacts.items()})
        return task_results._complete_v2_task(
            state_path=state_path,
            state=state,
            tool_name="tool_answer_question",
            run_dir=run_dir,
            task_id=task_id,
            status="report_ready",
            phase="report_ready",
            message="Question-only request answered.",
            artifacts=final_artifacts,
        )
    artifacts = report_exports._write_v2_task_result_files(
        run_dir=run_dir,
        task_id=task_id,
        basename="answer_question",
        payload=response,
        markdown_text=markdown_text,
        request_envelope=response_request_envelope,
        task_context=task_context,
    )
    if retrieval_artifacts:
        artifacts.update({f"retrieval_{key}": value for key, value in retrieval_artifacts.items()})
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name="tool_answer_question",
        run_dir=run_dir,
        task_id=task_id,
        status="question_answer_ready",
        phase="question_answer_ready",
        message="Question-only task completed.",
        artifacts=artifacts,
    )


@function_tool
def tool_analyze_artifact(state_path: str) -> Dict[str, Any]:
    """Atomic V2 task: analyze referenced run/artifact outputs and produce an explanation."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_analyze_artifact",
        task_type="analyze_artifact",
    )
    if prepared.get("status") != "ok" or prepared.get("needs_user_input"):
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task_id = prepared["task_id"]
    request_envelope = prepared["task_request_envelope"]
    task_context = prepared["task_context"]
    response_meta = task_results._task_scoped_response_metadata(
        parent_request_text=state.get("request"),
        request_envelope=request_envelope,
        task_context=task_context,
    )
    response_request_envelope = response_meta["request_envelope"]
    if report_exports._requested_output_paths(run_dir, response_request_envelope.get("final_outputs")):
        return _execute_sandbox_analysis(prepared, tool_name="tool_analyze_artifact")
    operation = task_context.get("artifact_operation")
    local_inputs = file_inventory._analysis_local_inputs(response_request_envelope)
    if operation == "read_records" and local_inputs:
        return _execute_sandbox_analysis(
            prepared, tool_name="tool_analyze_artifact", response_basename="artifact_analysis",
        )
    artifact_context = file_inventory._build_artifact_context(response_request_envelope)
    if not artifact_context.get("entries") and not local_inputs:
        return checkpoint_store._tool_failure(
            state=state, state_path=state_path, tool_name="tool_analyze_artifact",
            stage_name="pipeline", phase="tool_analyze_artifact_failed",
            error_kind="tool_analyze_artifact_failed", error_message="artifact_refs_missing",
            details={"run_dir": run_dir},
        )
    artifact_index = artifact_context.get("artifact_index") or {}
    response = None
    # Historical envelopes did not record an operation and retain their native overview routing.
    if operation in (None, "rank_candidates"):
        response = file_inventory._build_generated_aso_artifact_analysis_response(
            artifact_context=artifact_context, response_meta=response_meta,
            request_envelope=response_request_envelope, explicit=operation == "rank_candidates",
        )
    if response is None and operation in (None, "annotation_overview"):
        response = file_inventory._build_snapgene_artifact_analysis_response(
            artifact_context=artifact_context, response_meta=response_meta,
            request_envelope=response_request_envelope,
        )
    if response is None and operation in (None, "inventory"):
        response = file_inventory._build_artifact_index_analysis_response(
            artifact_context=artifact_context, response_meta=response_meta,
            request_envelope=response_request_envelope, explicit=operation == "inventory",
        )
    if response is None and local_inputs:
        return _execute_sandbox_analysis(
            prepared, tool_name="tool_analyze_artifact", response_basename="artifact_analysis",
        )
    if response is None:
        response = _run_workbench_response_sync(
            {
                "task_type": "analyze_artifact",
                "request_text": response_meta.get("request_text"),
                "clarification_history": clarification_rules._clarification_qa_history(state, active_only=True),
                "parent_request_text": response_meta.get("parent_request_text"),
                "request_summary": response_meta.get("request_summary"),
                "artifact_context": artifact_context,
                "artifact_index": artifact_index,
                "request_envelope": response_request_envelope,
            }
        )
    if isinstance(response, dict) and artifact_index:
        response.setdefault("artifact_index", artifact_index)
    markdown_text = str(response.get("markdown") or response.get("answer_summary") or "").strip()
    artifact_index_artifact: Dict[str, str] = {}
    if artifact_index:
        index_path = (
            run_state._write_run_path(run_dir, "artifact_index.json")
            if task_results._should_finalize_current_task(state, task_id)
            else task_results._task_output_dir(run_dir, task_id, request_envelope=request_envelope) / "artifact_index.json"
        )
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(artifact_index, ensure_ascii=False, indent=2), encoding="utf-8")
        artifact_index_artifact["artifact_index_json"] = str(index_path)
    if task_results._should_finalize_current_task(state, task_id):
        final_artifacts = report_exports._write_v2_response_outputs(
            run_dir=run_dir,
            markdown_text=markdown_text,
            response_payload=response,
            response_basename="artifact_analysis",
            title=str(response_meta.get("title") or "ASO Artifact Analysis"),
        )
        final_artifacts.update(artifact_index_artifact)
        return task_results._complete_v2_task(
            state_path=state_path,
            state=state,
            tool_name="tool_analyze_artifact",
            run_dir=run_dir,
            task_id=task_id,
            status="report_ready",
            phase="report_ready",
            message="Artifact-analysis request answered.",
            artifacts=final_artifacts,
        )
    artifacts = report_exports._write_v2_task_result_files(
        run_dir=run_dir,
        task_id=task_id,
        basename="artifact_analysis",
        payload=response,
        markdown_text=markdown_text,
        request_envelope=response_request_envelope,
        task_context=task_context,
    )
    artifacts.update(artifact_index_artifact)
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name="tool_analyze_artifact",
        run_dir=run_dir,
        task_id=task_id,
        status="artifact_analysis_ready",
        phase="artifact_analysis_ready",
        message="Artifact-analysis task completed.",
        artifacts=artifacts,
    )


@function_tool
def tool_evaluate_existing_aso_set(state_path: str) -> Dict[str, Any]:
    """Atomic V2 task: normalize and evaluate user-provided ASOs in the available target context."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_evaluate_existing_aso_set",
        task_type="evaluate_existing_aso_set",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task_id = prepared["task_id"]
    request_envelope = prepared["task_request_envelope"]
    task_context = prepared["task_context"]
    response_meta = task_results._task_scoped_response_metadata(
        parent_request_text=state.get("request"),
        request_envelope=request_envelope,
        task_context=task_context,
    )
    response_request_envelope = response_meta["request_envelope"]
    run_state._save_state(state_path, state, snapshot_reason="tool_evaluate_existing_aso_set_started")
    payload = set_evaluation._evaluate_existing_asos_payload(
        state=state,
        request_envelope=request_envelope,
        run_dir=run_dir,
        task_id=task_id,
    )
    if payload.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_evaluate_existing_aso_set",
            stage_name="pipeline",
            phase="tool_evaluate_existing_aso_set_failed",
            error_kind="tool_evaluate_existing_aso_set_failed",
            error_message=str(payload.get("error")),
            details={"run_dir": run_dir},
        )
    ambiguous = [row for row in payload.get("provided_asos", [])
                 if (row.get("orientation_interpretation") or {}).get("requires_confirmation")]
    if ambiguous:
        items = [{"key":molecule_key(row), "name":row.get("name"),
                  "sequence":row.get("sequence"), "reverse_complement_sequence":row.get("reverse_complement_sequence")}
                 for row in ambiguous]
        state["pending_sequence_role_confirmation"] = {"task_id":task_id, "items":items}
        preview = task_results._task_output_dir(run_dir, task_id) / "orientation_search_preview.json"
        preview.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        descriptions = "; ".join(f"{item['name']}: supplied 5'-{item['sequence']}-3', reverse complement 5'-{item['reverse_complement_sequence']}-3'" for item in items)
        return task_results._block_v2_task_for_clarification(
            state=state, state_path=state_path, tool_name="tool_evaluate_existing_aso_set",
            run_dir=run_dir, task_id=task_id, clarification_kind="provided_sequence_role",
            restart_stage="pipeline", missing_fields=["provided_sequence_role"],
            reason="Only a same-strand exact match was found for one or more supplied strings.",
            questions=["Both orientations were scanned. For the following entries, is the supplied string the actual ASO molecule written 5' to 3', or a target-site string whose reverse complement you intend as the ASO? Please identify the role for each, or say if it is unknown. " + descriptions],
            context="An exact same-strand match does not establish binding of the original molecule. We will retain both search hypotheses and evaluate the original unless you confirm the target-site interpretation.",
            artifacts={"orientation_search_preview":str(preview)})
    if task_results._should_finalize_current_task(state, task_id):
        response_evaluation_summary = set_comparison._compact_existing_aso_evaluation_for_response(payload)
        from ..response_artifacts import write_json
        report_history = task_results._task_output_dir(run_dir, task_id) / 'response_history'
        write_json(report_history / 'computed_evaluation.json', payload)
        try:
            response = _run_workbench_response_sync(
                {
                    "task_type": "evaluate_existing_aso_set",
                    "request_text": response_meta.get("request_text"),
                    "request_summary": response_meta.get("request_summary"),
                    "evaluation_summary": response_evaluation_summary,
                    "request_envelope": response_request_envelope,
                }, artifact_dir=report_history,
            )
            response = bind_assessment_measurements(response, response_evaluation_summary)
            from ..response_delivery import normalize_structured_assessment_markdown
            response = normalize_structured_assessment_markdown(response)
            markdown_text = str(response.get("markdown") or response.get("answer_summary") or "").strip()
            final_payload = dict(response)
            final_payload["evaluation_summary"] = payload
            final_payload["response_evaluation_summary"] = response_evaluation_summary
            orientation_markdown = provided_inputs._provided_aso_orientation_markdown(payload)
            reference_metrics_markdown = provided_inputs._provided_aso_reference_metrics_markdown(payload)
            if orientation_markdown or reference_metrics_markdown:
                markdown_text = "\n\n".join(part for part in (
                    orientation_markdown, reference_metrics_markdown, markdown_text,
                ) if part).strip()
                final_payload["markdown"] = markdown_text
            final_artifacts = report_exports._write_v2_response_outputs(
                run_dir=run_dir,
                markdown_text=markdown_text,
                response_payload=final_payload,
                response_basename="existing_aso_evaluation",
                title=str(response_meta.get("title") or "ASO Evaluation"),
                requested_outputs=response_request_envelope.get("final_outputs"),
            )
            final_artifacts["response_history"] = str(report_history)
            if (payload.get("reference_catalog") or {}).get("snapshot_path"):
                final_artifacts["reference_catalog_json"] = payload["reference_catalog"]["snapshot_path"]
            return task_results._complete_v2_task(
                state_path=state_path,
                state=state,
                tool_name="tool_evaluate_existing_aso_set",
                run_dir=run_dir,
                task_id=task_id,
                status="report_ready",
                phase="report_ready",
                message="Existing-ASO evaluation completed.",
                artifacts=final_artifacts,
            )
        except ProviderInterruption:
            raise
        except Exception as exc:
            details = {'run_dir': run_dir, 'task_id': task_id, 'response_history': str(report_history),
                       'computed_evaluation_json': str(report_history / 'computed_evaluation.json')}
            state.setdefault('task_statuses', {}).setdefault(task_id, {}).update(
                {'status': 'failed', 'updated_at': run_state._timestamp(), 'response_history': str(report_history)})
            report_exports._store_task_artifacts(state, task_id, details)
            write_json(report_history / 'terminal_failure.json', {
                'exception_type': type(exc).__name__, 'message': str(exc),
                'retryable': False, 'reason': 'Native bounded report repair exhausted or could not complete.',
                **details})
            return checkpoint_store._tool_failure(
                state=state, state_path=state_path, tool_name='tool_evaluate_existing_aso_set',
                stage_name='pipeline', phase='evaluation_response_failed',
                error_kind='evaluation_response_failed', error_message=str(exc),
                details=details, fatal=True)
    artifacts = report_exports._write_v2_task_result_files(
        run_dir=run_dir,
        task_id=task_id,
        basename="provided_aso_evaluation",
        payload=payload,
        markdown_text=task_results._native_evaluation_task_markdown(payload),
        request_envelope=request_envelope,
        task_context=task_context,
    )
    if (payload.get("reference_catalog") or {}).get("snapshot_path"):
        artifacts["reference_catalog_json"] = payload["reference_catalog"]["snapshot_path"]
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name="tool_evaluate_existing_aso_set",
        run_dir=run_dir,
        task_id=task_id,
        status="provided_aso_eval_ready",
        phase="provided_aso_eval_ready",
        message="Provided ASOs normalized and evaluated.",
        artifacts=artifacts,
    )


@function_tool
def tool_compare_aso_sets(state_path: str) -> Dict[str, Any]:
    """Atomic V2 task: compare provided ASOs against generated or artifact-derived candidate sets."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_compare_aso_sets",
        task_type="compare_aso_sets",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task_id = prepared["task_id"]
    task = prepared["task"]
    request_envelope = prepared["task_request_envelope"]
    task_context = prepared["task_context"]
    response_meta = task_results._task_scoped_response_metadata(
        parent_request_text=state.get("request"),
        request_envelope=request_envelope,
        task_context=task_context,
    )
    response_request_envelope = response_meta["request_envelope"]
    # A workbench request can explicitly select bounded analysis while retaining
    # its semantic task label. Honor that execution capability instead of forcing
    # an exact-overlap-only implementation on arbitrary requested table metrics.
    if task.get("native") is False or request_envelope.get("workflow_name") == "sandbox_analysis":
        return _execute_sandbox_analysis(prepared, tool_name="tool_compare_aso_sets")
    declared_dependencies = set(task_dependencies._task_depends_on(task))
    parent_envelope = state.get('request_envelope') or {}
    parent_tasks = [item for item in parent_envelope.get('tasks') or [] if isinstance(item, dict)]
    parent_ids = {item.get('task_id') for item in parent_tasks}
    declared_dependencies.update(edge['upstream_task_id'] for edge in
        request_contracts._normalize_request_dependencies(parent_envelope.get('task_dependencies'), parent_ids, parent_tasks)
        if edge['downstream_task_id'] == task_id)
    evaluated_payload = task_results._load_task_payload_by_type(
        state, "evaluate_existing_aso_set", task_ids=declared_dependencies) or {}
    compare_sets = set_comparison._collect_aso_compare_sets(
        state=state,
        task=task,
        task_context=task_context,
        request_envelope=request_envelope,
        evaluated_payload=evaluated_payload if isinstance(evaluated_payload, dict) else {},
    )
    provided_rows = [row for item in compare_sets if item.get("source_type") == "provided"
                     for row in (item.get("rows") or []) if isinstance(row, dict)]
    has_target_reference = any(task_context.get(key) or request_envelope.get(key)
                               for key in ("gene_symbol", "gene_id", "transcript_id"))
    if (provided_rows and has_target_reference
            and not (isinstance(evaluated_payload, dict) and evaluated_payload.get("provided_asos"))):
        # Comparing target-directed molecules requires the same physical,
        # reference-aware evaluation used by a standalone evaluation task.
        # This is an internal dependency, not a second user-requested task.
        evaluated_payload = set_evaluation._evaluate_existing_asos_payload(
            state=state, request_envelope=request_envelope, run_dir=run_dir,
            task_id=task_id, provided_asos_override=provided_rows)
        if not evaluated_payload.get("error"):
            compare_sets = set_comparison._collect_aso_compare_sets(
                state=state, task=task, task_context=task_context,
                request_envelope=request_envelope, evaluated_payload=evaluated_payload)
    generated_set_count = sum(1 for item in compare_sets if item.get("source_type") == "generated")
    provided_set_count = sum(1 for item in compare_sets if item.get("source_type") == "provided")
    artifact_set_count = sum(1 for item in compare_sets if item.get("source_type") == "artifact")
    if len(compare_sets) >= 2:
        payload = set_comparison._multi_set_exact_overlap_payload(compare_sets)
        pooled_rows = None
        pooled_contract = task_context.get("comparison_contract")
        if isinstance(pooled_contract, dict):
            from ..pooled_report import (_read_csv, rank_saved_observations,
                                        render_pooled_report, ReportContractError)
            generated_sets = [item for item in compare_sets if item.get("source_type") == "generated"]
            if len(generated_sets) != 1 or provided_set_count != 1 or artifact_set_count:
                raise ReportContractError("typed exon/GC pooled comparison requires one generated and one supplied set")
            task_artifacts = state.get("task_artifacts") or {}
            generated_id = str(generated_sets[0].get("source_task_id") or "")
            generated_artifacts = task_artifacts.get(generated_id) or {}
            evaluated_tasks = [item for item in (state.get("request_envelope") or {}).get("tasks") or []
                               if isinstance(item, dict) and item.get("task_type") == "evaluate_existing_aso_set"
                               and item.get('task_id') in declared_dependencies]
            if len(evaluated_tasks) != 1:
                raise ReportContractError("typed pooled comparison needs one native supplied-set evaluation")
            evaluated_artifacts = task_artifacts.get(evaluated_tasks[0].get("task_id")) or {}
            generated_csv = Path(str(generated_artifacts.get("design_panel_csv") or ""))
            supplied_csv = Path(str(evaluated_artifacts.get("comparison_table_csv") or ""))
            design_result_json = Path(str(generated_artifacts.get("json") or ""))
            if not all(path.is_file() for path in (generated_csv, supplied_csv, design_result_json)):
                raise ReportContractError("saved native design/evaluation evidence is missing for pooled report")
            generated_source_rows = _read_csv(generated_csv)
            supplied_source_rows = _read_csv(supplied_csv)
            if (len(generated_source_rows) != len(generated_sets[0].get("rows") or [])
                    or len(supplied_source_rows) != len(next(
                        item for item in compare_sets if item.get("source_type") == "provided").get("rows") or [])):
                raise ReportContractError("saved panel cardinality differs from native comparison inputs")
            pooled_rows = rank_saved_observations(
                generated_source_rows, supplied_source_rows,
                run_state._read_json(design_result_json), pooled_contract)
            payload["pooled_ranking_contract"] = deepcopy(pooled_contract)
            payload["pooled_ranked_observations"] = pooled_rows
        if isinstance(evaluated_payload, dict):
            payload["target_evaluation_status"] = (
                "unavailable" if evaluated_payload.get("error") else
                "completed" if evaluated_payload.get("provided_asos") else "not_requested")
            if evaluated_payload.get("error"):
                payload["target_evaluation_error"] = evaluated_payload["error"]
        payload["candidate_evidence_by_set"] = [
            {**set_comparison._compare_set_summary(item),
             "top_rows_in_source_order": [set_comparison._compact_candidate_row_for_ranking(row) for row in (item.get("rows") or [])[:20]],
             "sampling_scope": "First 20 persisted rows from each supplied/generated set, retaining recorded rankings; full sets remain in source artifacts."}
            for item in compare_sets]
        from ..comparison_evidence import annotate_comparison_attributes
        annotate_comparison_attributes(payload)
        response = (
            {"answer_summary": f"Ranked {sum(bool(row['eligible']) for row in pooled_rows)} of {len(pooled_rows)} pooled observations.",
             "markdown": render_pooled_report(pooled_rows, pooled_contract),
             "limitations": ["Sequence-metric rank is not an efficacy prediction."],
             "evidence_refs": [str(generated_csv), str(supplied_csv), str(design_result_json)]}
            if pooled_rows is not None else
            set_comparison._build_compare_aso_sets_response(
                state=state, request_envelope=response_request_envelope, comparison_payload=payload,
                evaluated_payload=evaluated_payload or {},
                generated_rows=[row for item in compare_sets if item.get("source_type") == "generated" for row in (item.get("rows") or [])[:20]],
            )
        )
        payload["comparison_assessment"] = response
        grounded_submitted = isinstance(response.get("submitted_set_evidence"), list)
        markdown_text = (str(response.get("markdown") or "") if grounded_submitted or pooled_rows is not None else
                         set_comparison._multi_set_overlap_markdown(payload) + "\n\n" + str(response.get("markdown") or ""))
        artifacts = report_exports._write_v2_task_result_files(
            run_dir=run_dir,
            task_id=task_id,
            basename="aso_set_comparison",
            payload=payload,
            markdown_text=markdown_text,
            request_envelope=response_request_envelope,
            task_context=task_context,
        )
        if pooled_rows is not None:
            table_path = Path(artifacts["dir"]) / "pooled_observations.csv"
            with table_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(pooled_rows[0]))
                writer.writeheader()
                writer.writerows({key: _v2_excel_cell_value(value) for key, value in row.items()}
                                 for row in pooled_rows)
            artifacts["comparison_table_csv"] = str(table_path)
            manifest_path = Path(artifacts["manifest_json"])
            manifest = run_state._read_json(manifest_path)
            manifest["artifacts"]["comparison_table_csv"] = str(table_path)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        elif grounded_submitted:
            from ..provided_set_comparison import write_submitted_set_table
            table_path = Path(artifacts["dir"]) / "submitted_set_comparison.csv"
            write_submitted_set_table(table_path, response["submitted_set_evidence"])
            artifacts["comparison_table_csv"] = str(table_path)
            manifest_path = Path(artifacts["manifest_json"])
            manifest = run_state._read_json(manifest_path)
            manifest["artifacts"]["comparison_table_csv"] = str(table_path)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            # Native exact-overlap comparisons of generated, provided, and
            # artifact sets also own a source-bound table.  The old exporter
            # emitted one only for provided-vs-provided comparisons, leaving
            # an explicitly bound CSV undeliverable after the work completed.
            observation_rows = set_comparison._comparison_observation_table_rows(compare_sets)
            if observation_rows:
                table_path = Path(artifacts["dir"]) / "comparison_observations.csv"
                with table_path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(observation_rows[0]))
                    writer.writeheader()
                    writer.writerows({key: _v2_excel_cell_value(value) for key, value in row.items()}
                                     for row in observation_rows)
                artifacts["comparison_table_csv"] = str(table_path)
                manifest_path = Path(artifacts["manifest_json"])
                manifest = run_state._read_json(manifest_path)
                manifest["artifacts"]["comparison_table_csv"] = str(table_path)
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return task_results._complete_v2_task(
            state_path=state_path,
            state=state,
            tool_name="tool_compare_aso_sets",
            run_dir=run_dir,
            task_id=task_id,
            status="comparison_ready",
            phase="comparison_ready",
            message="Generated ASO sets compared for exact sequence overlap.",
            artifacts=artifacts,
            extra={
                "comparison_mode": payload.get("comparison_mode"),
                "shared_count": payload.get("shared_count"),
                "set_count": payload.get("set_count"),
                "artifact_set_count": artifact_set_count,
                "generated_set_count": generated_set_count,
                "provided_set_count": provided_set_count,
            },
        )
    provided_asos = (
        evaluated_payload.get("provided_asos")
        if isinstance(evaluated_payload.get("provided_asos"), list)
        else provided_inputs._normalize_provided_asos(request_envelope)
    )
    if not provided_asos:
        source_specs = set_comparison._compare_source_specs_for_task(task, task_context, state=state)
        loaded_sources = [
            {
                "set_id": item.get("set_id"),
                "label": item.get("label"),
                "source_type": item.get("source_type"),
                "source_task_id": item.get("source_task_id"),
                "artifact_path": item.get("artifact_path"),
                "count": len(item.get("sequence_set") or set()),
            }
            for item in compare_sets
        ]
        loaded_task_ids = {
            str(item.get("source_task_id") or "").strip()
            for item in loaded_sources
            if str(item.get("source_task_id") or "").strip()
        }
        task_statuses = state.get("task_statuses") if isinstance(state.get("task_statuses"), dict) else {}
        unavailable_sources: List[Dict[str, Any]] = []
        for spec in source_specs:
            source_task_id = str(spec.get("source_task_id") or "").strip()
            if source_task_id and source_task_id in loaded_task_ids:
                continue
            status_entry = (
                task_statuses.get(source_task_id)
                if source_task_id and isinstance(task_statuses.get(source_task_id), dict)
                else {}
            )
            design_outcome = (
                status_entry.get("design_outcome")
                if isinstance(status_entry.get("design_outcome"), dict)
                else {}
            )
            reason = str(design_outcome.get("no_candidate_reason") or design_outcome.get("failure_reason") or "").strip()
            outcome_status = str(design_outcome.get("outcome_status") or "").strip()
            if not reason:
                if outcome_status:
                    reason = f"upstream design outcome was {outcome_status}"
                else:
                    reason = "no generated ASO-set artifact with sequences was available"
            unavailable_sources.append(
                {
                    "source_task_id": source_task_id,
                    "source_output": spec.get("source_output"),
                    "label": spec.get("label"),
                    "task_status": str(status_entry.get("status") or "").strip(),
                    "outcome_status": outcome_status,
                    "reason": reason,
                    "design_outcome": deepcopy(design_outcome),
                }
            )
        reason = "fewer than two sequence-bearing ASO sets were available"
        payload = {
            "comparison_mode": "comparison_unavailable",
            "status": "skipped",
            "reason": reason,
            "task_id": task_id,
            "task_label": str(task.get("label") or task_id).strip(),
            "source_specs": source_specs,
            "loaded_sources": loaded_sources,
            "loaded_set_count": len(compare_sets),
            "unavailable_sources": unavailable_sources,
            "generated_count": sum(
                int(item.get("count") or 0)
                for item in loaded_sources
                if str(item.get("source_type") or "").strip() == "generated"
            ),
            "provided_count": 0,
            "artifact_count": sum(
                int(item.get("count") or 0)
                for item in loaded_sources
                if str(item.get("source_type") or "").strip() == "artifact"
            ),
            "overlap_count": 0,
        }
        markdown_text = "\n".join(
            [
                "## ASO Set Comparison",
                "- Status: comparison unavailable.",
                f"- Reason: {reason}.",
                f"- Loaded sequence-bearing sets: {len(compare_sets)}.",
                f"- Required/source specs: {len(source_specs)}.",
            ]
            + [
                f"- Loaded `{item.get('label') or item.get('set_id')}`: {int(item.get('count') or 0)} sequence(s)."
                for item in loaded_sources
            ]
            + [
                f"- Unavailable `{item.get('label') or item.get('source_task_id')}`: {item.get('reason') or 'unavailable'}."
                for item in unavailable_sources
            ]
        ).strip()
        artifacts = report_exports._write_v2_task_result_files(
            run_dir=run_dir,
            task_id=task_id,
            basename="aso_set_comparison",
            payload=payload,
            markdown_text=markdown_text,
            request_envelope=response_request_envelope,
            task_context=task_context,
        )
        return task_results._complete_v2_task(
            state=state,
            state_path=state_path,
            tool_name="tool_compare_aso_sets",
            run_dir=run_dir,
            task_id=task_id,
            status="comparison_ready",
            phase="comparison_unavailable",
            message="ASO-set comparison skipped because fewer than two sequence-bearing sets were available.",
            artifacts=artifacts,
            extra={
                "comparison_mode": payload.get("comparison_mode"),
                "loaded_set_count": len(compare_sets),
                "unavailable_source_count": len(unavailable_sources),
            },
        )
    candidate_run_dirs = task_results._candidate_run_dirs_for_task(state, request_envelope)
    generated_reference: Dict[str, Any] = {}
    for candidate in candidate_run_dirs:
        collected = set_comparison._collect_generated_stage_sets(candidate)
        stage_sets = collected.get("stage_sets") or {}
        final_set = stage_sets.get("final_output") or stage_sets.get("scored") or stage_sets.get("raw_generated") or set()
        if final_set:
            generated_reference = {"run_dir": candidate, "stage_sets": stage_sets, "sources": collected.get("sources") or {}}
            break
    final_set = generated_reference.get("stage_sets", {}).get("final_output") or generated_reference.get("stage_sets", {}).get("scored") or generated_reference.get("stage_sets", {}).get("raw_generated") or set()
    generated_rows = (
        set_comparison._collect_generated_candidate_rows(str(generated_reference.get("run_dir") or ""))
        if str(generated_reference.get("run_dir") or "").strip()
        else []
    )
    matched_sequences: Set[str] = set()
    provided_only_sequences: List[str] = []
    overlap_rows: List[Dict[str, Any]] = []
    for item in provided_asos:
        input_sequence = str(item.get("sequence") or item.get("raw_sequence") or "").strip().upper()
        match = provided_inputs._match_entry_against_sequence_set(item, final_set)
        if bool(match.get("matched")):
            matched_sequences.add(str(match.get("matched_sequence") or ""))
            display_orientation = provided_inputs._display_match_orientation(
                input_sequence,
                match.get("matched_sequence"),
                match.get("match_orientation"),
            )
            overlap_rows.append(
                {
                    "aso_id": item.get("aso_id"),
                    "name": item.get("name"),
                    "input_sequence": input_sequence,
                    "comparison_sequence": item.get("comparison_sequence"),
                    "matched_sequence": match.get("matched_sequence"),
                    "match_orientation": match.get("match_orientation"),
                    "match_orientation_display": display_orientation,
                    "transcript_id": item.get("transcript_id"),
                    "mapping_status": item.get("mapping_status"),
                }
            )
        elif input_sequence:
            provided_only_sequences.append(input_sequence)
    overlap = sorted(seq for seq in matched_sequences if seq)
    generated_only_count = max(0, len(final_set) - len(overlap))
    payload = {
        "task_type": "compare_aso_sets",
        "generated_reference_run_dir": generated_reference.get("run_dir"),
        "generated_reference_sources": generated_reference.get("sources") or {},
        "provided_count": len(provided_asos),
        "generated_count": len(final_set),
        "overlap_count": len(overlap_rows),
        "overlap_rows": overlap_rows,
        "overlap_sequences": overlap,
        "provided_only_sequences": provided_only_sequences,
        "generated_only_count": generated_only_count,
    }
    response = set_comparison._build_compare_aso_sets_response(
        state=state,
        request_envelope=request_envelope,
        comparison_payload=payload,
        evaluated_payload=evaluated_payload if isinstance(evaluated_payload, dict) else {},
        generated_rows=generated_rows,
    )
    markdown_text = str(response.get("markdown") or response.get("answer_summary") or "").strip()
    final_payload = dict(payload)
    final_payload["comparison_summary"] = deepcopy(payload)
    final_payload["llm_response"] = response
    final_payload["generated_candidate_row_count"] = len(generated_rows)
    if task_results._should_finalize_current_task(state, task_id):
        final_artifacts = report_exports._write_v2_response_outputs(
            run_dir=run_dir,
            markdown_text=markdown_text,
            response_payload=final_payload,
            response_basename="aso_set_comparison",
            title=str(response_meta.get("title") or "ASO Comparison"),
        )
        return task_results._complete_v2_task(
            state_path=state_path,
            state=state,
            tool_name="tool_compare_aso_sets",
            run_dir=run_dir,
            task_id=task_id,
            status="report_ready",
            phase="report_ready",
            message="ASO-set comparison completed.",
            artifacts=final_artifacts,
        )
    artifacts = report_exports._write_v2_task_result_files(
        run_dir=run_dir,
        task_id=task_id,
        basename="aso_set_comparison",
        payload=final_payload,
        markdown_text=markdown_text,
        request_envelope=response_request_envelope,
        task_context=task_context,
    )
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name="tool_compare_aso_sets",
        run_dir=run_dir,
        task_id=task_id,
        status="comparison_ready",
        phase="comparison_ready",
        message="ASO sets compared.",
        artifacts=artifacts,
    )


@function_tool
def tool_trace_filter_decisions(state_path: str) -> Dict[str, Any]:
    """Atomic V2 task: trace the first stage where provided ASOs dropped out of generated candidate sets."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_trace_filter_decisions",
        task_type="trace_filter_decisions",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task_id = prepared["task_id"]
    request_envelope = prepared["task_request_envelope"]
    task_context = prepared["task_context"]
    response_meta = task_results._task_scoped_response_metadata(
        parent_request_text=state.get("request"),
        request_envelope=request_envelope,
        task_context=task_context,
    )
    response_request_envelope = response_meta["request_envelope"]
    evaluated_payload = task_results._load_task_payload_by_type(state, "evaluate_existing_aso_set")
    provided_asos = (
        evaluated_payload.get("provided_asos")
        if isinstance(evaluated_payload.get("provided_asos"), list)
        else provided_inputs._normalize_provided_asos(request_envelope)
    )
    candidate_run_dirs = task_results._candidate_run_dirs_for_task(state, request_envelope)
    trace_contexts = goal_preparation._generated_trace_contexts(candidate_run_dirs)
    trace_context = trace_contexts[0] if trace_contexts else {}
    if not trace_context and file_inventory._resolve_artifact_ref_paths(request_envelope):
        return _execute_sandbox_analysis(prepared, tool_name="tool_trace_filter_decisions")
    traces: List[Dict[str, Any]] = []
    for entry in provided_asos:
        row = dict(entry)
        if trace_context and provided_inputs._entry_sequence_variants(row):
            row.update(workflow_outcomes._sequence_stage_trace(row, trace_context.get("stage_sets") or {}, stage_sources=trace_context.get('sources')))
        else:
            row["stage_presence"] = {}
            row["stage_matches"] = {}
            row["first_drop_stage"] = ""
            row["first_drop_reason"] = "no_generated_reference_context"
            row["terminal_classification"] = "no_generated_reference_context"
            row["terminal_status"] = "no_generated_reference_context"
        traces.append(row)
    reference_traces = [{
        'run_dir': context['run_dir'], 'reference_identity': context['reference_identity'],
        'sources': context.get('sources') or {},
        'trace_rows': [{'name': row.get('name') or row.get('aso_id'),
                       'input_row_id': row.get('input_row_id'), 'sequence': row.get('sequence'),
                       **workflow_outcomes._sequence_stage_trace(row, context.get('stage_sets') or {}, stage_sources=context.get('sources'))}
                      for row in provided_asos],
    } for context in trace_contexts]
    payload = {
        "task_type": "trace_filter_decisions",
        "generated_reference_run_dir": trace_context.get("run_dir"),
        "generated_reference_sources": trace_context.get("sources") or {},
        "trace_rows": traces,
        "reference_traces": reference_traces,
        "trace_scope": "Each reference_traces entry is a separate recorded dependency. Legacy trace_rows describes only generated_reference_run_dir. Not generated is not an observed downstream filter rejection; no unrecorded thresholds or outcomes are inferred.",
    }
    if task_results._should_finalize_current_task(state, task_id):
        response = _run_workbench_response_sync(
            {
                "task_type": "trace_filter_decisions",
                "request_text": response_meta.get("request_text"),
                "request_summary": response_meta.get("request_summary"),
                "filter_trace_summary": payload,
                "request_envelope": response_request_envelope,
            }
        )
        markdown_text = str(response.get("markdown") or response.get("answer_summary") or "").strip()
        final_payload = dict(response)
        final_payload["filter_trace_summary"] = payload
        final_artifacts = report_exports._write_v2_response_outputs(
            run_dir=run_dir,
            markdown_text=markdown_text,
            response_payload=final_payload,
            response_basename="filter_trace",
            title=str(response_meta.get("title") or "ASO Filter Trace"),
        )
        return task_results._complete_v2_task(
            state_path=state_path,
            state=state,
            tool_name="tool_trace_filter_decisions",
            run_dir=run_dir,
            task_id=task_id,
            status="report_ready",
            phase="report_ready",
            message="Filter-trace analysis completed.",
            artifacts=final_artifacts,
        )
    artifacts = report_exports._write_v2_task_result_files(
        run_dir=run_dir,
        task_id=task_id,
        basename="filter_trace",
        payload=payload,
        request_envelope=request_envelope,
        task_context=task_context,
    )
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name="tool_trace_filter_decisions",
        run_dir=run_dir,
        task_id=task_id,
        status="filter_trace_ready",
        phase="filter_trace_ready",
        message="Filter-trace task completed.",
        artifacts=artifacts,
    )


@function_tool
def tool_run_sandbox_analysis(state_path: str) -> Dict[str, Any]:
    """Atomic V2 task: run bounded generated analysis code over declared task/artifact inputs."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_run_sandbox_analysis",
        task_type="sandbox_analysis",
    )
    if prepared.get("status") != "ok" or prepared.get("needs_user_input"):
        return prepared
    return _execute_sandbox_analysis(prepared, tool_name="tool_run_sandbox_analysis")


def _execute_sandbox_analysis(
    prepared: Dict[str, Any], *, tool_name: str, response_basename: str = "sandbox_analysis",
    retrieval_context: Optional[Dict[str, Any]] = None,
    retrieval_artifacts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute an explicitly delegated table/sequence analysis for any task type."""
    state_path = str(prepared["state_path"])
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task_id = prepared["task_id"]
    request_envelope = prepared["task_request_envelope"]
    task_context = prepared["task_context"]
    response_meta = task_results._task_scoped_response_metadata(
        parent_request_text=state.get("request"),
        request_envelope=request_envelope,
        task_context=task_context,
    )
    response_request_envelope = response_meta["request_envelope"]
    # The scoped response label is useful delegation metadata, but composite
    # labels can omit the user's detailed computation and export requirements.
    # Keep those requirements authoritative without expanding this task's
    # already-scoped inputs, producers or output destinations.
    original_request = state.get("request")
    analysis_request_text = (original_request
                             if isinstance(original_request, str) and original_request.strip()
                             else str(response_meta.get("request_text") or ""))
    task_request_text = str(response_meta.get("request_text") or "")
    response_request_envelope["request_text"] = analysis_request_text

    output_dir = task_results._task_output_dir(run_dir, task_id, request_envelope=request_envelope)
    sandbox_dir = output_dir / "sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    declared_inputs = task_results._build_sandbox_declared_inputs(
        state, request_envelope, include_artifact_previews=response_basename == "sandbox_analysis",
    )
    declared_inputs.update(request_text=analysis_request_text,
                           task_request_text=task_request_text,
                           request_envelope=deepcopy(response_request_envelope))
    if retrieval_context and retrieval_context.get("used"):
        declared_inputs["retrieval_context"] = retrieval_context
    clarification_history = clarification_rules._clarification_qa_history(state, active_only=True)
    if clarification_history:
        declared_inputs["clarification_history"] = clarification_history
    from ..analysis_input_paths import write_analysis_manifest
    from ..analysis_execution import execute_analysis_program
    requested_paths = report_exports._requested_output_paths(run_dir, response_request_envelope.get("final_outputs"))
    source_tables = [
        Path(item["source_csv_path"])
        for item in declared_inputs.get("completed_design_candidates", [])
        if item.get("source_csv_path")
    ]
    declared_inputs_path = write_analysis_manifest(sandbox_dir, declared_inputs, requested_paths, source_tables)
    completed_design_count = sum(
        int(item.get("source_row_count") or 0)
        for item in declared_inputs.get("completed_design_candidates", [])
    )

    def validate_design_lineage(result: Dict[str, Any]) -> None:
        if not completed_design_count:
            return
        nested = result.get("sandbox_result")
        for payload in (result, nested if isinstance(nested, dict) else {}):
            for field in ("candidate_count", "gapmer_count", "aso_count", "molecule_count", "processed_count"):
                if field in payload and type(payload[field]) is int and payload[field] == 0:
                    raise ValueError(
                        f"The completed design has {completed_design_count} candidate rows, but "
                        f"the generated analysis reports {field}=0. Read the declared "
                        "completed_design_candidates rows or their source_json_path using its actual schema."
                    )
    from ..analysis_process import analysis_timeout_seconds
    execution_timeout = analysis_timeout_seconds()
    execution = execute_analysis_program(
        directory=sandbox_dir,
        timeout_seconds=execution_timeout,
        payload={
            "task_type": str(prepared["task"].get("task_type") or "sandbox_analysis"),
            "request_text": analysis_request_text,
            "task_request_text": task_request_text,
            "request_summary": response_meta.get("request_summary"),
            "request_envelope": response_request_envelope,
            "declared_inputs": declared_inputs,
            "execution_root": str(sandbox_dir),
            "resource_limits": {"timeout_seconds": execution_timeout},
            "require_tabular_report_views": response_basename == "sandbox_analysis" or bool(requested_paths),
        },
        generate=_run_sandbox_analysis_sync,
        review_program=_run_analysis_contract_review_sync,
        first_review_repair=True,
        required_outputs=requested_paths,
        readonly_outputs=source_tables,
        source_tables=source_tables,
        validate_result=validate_design_lineage,
        allow_input_clarification=True,
        max_attempts=5,
    )
    outcome = execution.get("clarification")
    if outcome:
        return task_results._block_v2_task_for_clarification(
            state=state, state_path=state_path, tool_name=tool_name, run_dir=run_dir, task_id=task_id,
            questions=[outcome["question"]], reason=str(outcome.get("reason") or outcome["question"]),
            artifacts={"declared_inputs_json": str(declared_inputs_path),
                       "result_json": str(sandbox_dir / "sandbox_result.json")},
            clarification_kind="artifact_input",
        )
    if not execution["ok"]:
        return checkpoint_store._tool_failure(state=state, state_path=state_path, tool_name=tool_name,
            stage_name="pipeline", phase="data_analysis_failed", error_kind="data_analysis_failed",
            error_message=execution["error"], details={"run_dir":run_dir, "task_id":task_id,
                "execution_attempts":execution["attempts"]})
    plan_payload = execution["plan"]
    sandbox_result, summary_text, exit_code = execution["result"], execution["summary"], execution["exit_code"]
    code_path = sandbox_dir / "generated_code.py"
    stdout_path, stderr_path = sandbox_dir / "stdout.log", sandbox_dir / "stderr.log"
    result_path, summary_path = sandbox_dir / "sandbox_result.json", sandbox_dir / "sandbox_summary.md"
    manifest_path = sandbox_dir / "sandbox_manifest.json"
    manifest = {
        "task_type": "sandbox_analysis",
        "sandbox_used": True,
        "declared_inputs_path": str(declared_inputs_path),
        "generated_code_path": str(code_path),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "sandbox_result_path": str(result_path),
        "sandbox_summary_path": str(summary_path),
        "resource_limits": {"timeout_seconds": execution_timeout},
        "exit_code": exit_code,
        "execution_attempts": execution["attempts"],
        "requested_outputs": [str(path) for path in requested_paths],
        "analysis_plan": plan_payload.get("analysis_plan"),
        "assumptions": plan_payload.get("assumptions") or [],
        "limitations": plan_payload.get("limitations") or [],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    sandbox_usage = state.get("sandbox_usage") if isinstance(state.get("sandbox_usage"), dict) else {}
    sandbox_usage["used"] = True
    runs_list = sandbox_usage.get("runs") if isinstance(sandbox_usage.get("runs"), list) else []
    runs_list.append({"task_id": task_id, "manifest_path": str(manifest_path), "exit_code": exit_code})
    sandbox_usage["runs"] = runs_list
    state["sandbox_usage"] = sandbox_usage

    artifacts = {
        "dir": str(sandbox_dir),
        "manifest_json": str(manifest_path),
        "result_json": str(result_path),
        "summary_md": str(summary_path),
        "generated_code_py": str(code_path),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }

    artifacts.update({"requested_export_" + str(i): str(path) for i, path in enumerate(requested_paths, 1)})

    if retrieval_artifacts:
        artifacts.update({f"retrieval_{key}": value for key, value in retrieval_artifacts.items()})
    response_payload = {
        "answer_summary": str(sandbox_result.get("summary") or summary_text).strip(),
        "markdown": summary_text,
        "assumptions": plan_payload.get("assumptions") or [],
        "limitations": plan_payload.get("limitations") or [],
        "evidence_refs": [str(manifest_path)],
        "sandbox_result": sandbox_result,
        "sandbox_manifest": manifest,
    }
    if retrieval_context and retrieval_context.get("used"):
        response_payload["retrieval"] = retrieval_context
    if task_results._should_finalize_current_task(state, task_id):
        final_artifacts = report_exports._write_v2_response_outputs(
            run_dir=run_dir,
            markdown_text=summary_text,
            response_payload=response_payload,
            response_basename=response_basename,
            title=str(response_meta.get("title") or "ASO Sandbox Analysis"),
        )
        final_artifacts.update(artifacts)
        return task_results._complete_v2_task(
            state_path=state_path,
            state=state,
            tool_name=tool_name,
            run_dir=run_dir,
            task_id=task_id,
            status="report_ready",
            phase="report_ready",
            message="Sandbox analysis completed.",
            artifacts=final_artifacts,
        )

    status = "sandbox_analysis_ready"
    if response_basename != "sandbox_analysis":
        status = "question_answer_ready" if tool_name == "tool_answer_question" else "artifact_analysis_ready"
        artifacts.update(report_exports._write_v2_task_result_files(
            run_dir=run_dir, task_id=task_id, basename=response_basename, payload=response_payload,
            markdown_text=summary_text, request_envelope=request_envelope, task_context=task_context,
        ))
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name=tool_name,
        run_dir=run_dir,
        task_id=task_id,
        status=status,
        phase=status,
        message="Analysis completed.",
        artifacts=artifacts,
    )


@function_tool
def tool_build_composite_report(state_path: str) -> Dict[str, Any]:
    """Atomic V2 task: synthesize completed task outputs into a final composite response."""
    prepared = task_results._prepare_v2_task_execution(
        state_path=state_path,
        tool_name="tool_build_composite_report",
        task_type="build_composite_report",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    task_id = prepared["task_id"]
    request_envelope = prepared["task_request_envelope"]
    task_validation = state.get("task_validation") if isinstance(state.get("task_validation"), dict) else {}
    completed_context, completed_tasks = task_results._collect_completed_task_outputs(state, exclude_task_id=task_id)
    design_report_path = run_state._run_path(run_dir, "report.md")
    design_report_excerpt = ""
    if design_report_path.exists():
        design_report_excerpt = file_inventory._artifact_excerpt(design_report_path, max_chars=4000)
    blocked_tasks = [
        deepcopy(entry)
        for entry in task_validation.values()
        if isinstance(entry, dict) and str(entry.get("status") or "").strip().lower() in {"blocked", "invalid"}
    ]
    seen_blocked_ids = {
        str(entry.get("task_id") or "").strip()
        for entry in blocked_tasks
        if isinstance(entry, dict) and str(entry.get("task_id") or "").strip()
    }
    for entry in request_envelope.get("blocked_tasks") or []:
        if not isinstance(entry, dict):
            continue
        task_id_text = str(entry.get("task_id") or "").strip()
        if task_id_text and task_id_text in seen_blocked_ids:
            continue
        blocked_tasks.append(deepcopy(entry))
        if task_id_text:
            seen_blocked_ids.add(task_id_text)
    response = task_results._build_deterministic_composite_response(
        request_envelope,
        completed_context,
        completed_tasks=completed_tasks,
        blocked_tasks=blocked_tasks,
    )
    if not isinstance(response, dict):
        from ..grounded_mixed_report import grounded_mixed_report
        response = grounded_mixed_report(completed_tasks, blocked_tasks)
    if not isinstance(response, dict):
        response = _run_workbench_response_sync(
            {
                "task_type": "build_composite_report",
                "request_text": state.get("request"),
                "request_summary": request_envelope.get("request_summary"),
                "request_envelope": request_envelope,
                "completed_task_context": completed_context,
                "completed_tasks": completed_tasks,
                "task_index": deepcopy(state.get("task_index") if isinstance(state.get("task_index"), dict) else {}),
                "blocked_tasks": blocked_tasks,
                "design_report_excerpt": design_report_excerpt,
            }
        )
    markdown_text = str(response.get("markdown") or response.get("answer_summary") or "").strip()
    composite_payload = dict(response)
    composite_payload["completed_task_context"] = completed_context
    composite_payload["completed_tasks"] = completed_tasks
    design_payloads = task_results._task_payloads_by_type(completed_tasks, "design_new_asos")
    incomplete_designs = task_results._design_outputs_are_partial(design_payloads)
    if blocked_tasks or incomplete_designs:
        composite_payload["report_status"] = "partial"
        composite_payload.setdefault("limitations", [])
        if isinstance(composite_payload["limitations"], list):
            limitation = "Composite report is partial because one or more requested design tasks are blocked, skipped, produced no candidates, or are missing required evidence."
            if limitation not in composite_payload["limitations"]:
                composite_payload["limitations"].append(limitation)
    else:
        composite_payload["report_status"] = "complete"
    final_artifacts = report_exports._write_v2_response_outputs(
        run_dir=run_dir,
        markdown_text=markdown_text,
        response_payload=composite_payload,
        response_basename="composite_report",
        title=str(request_envelope.get("request_summary") or "ASO Composite Report"),
        requested_outputs=[spec for spec in request_envelope.get("final_outputs") or []
                           if isinstance(spec, dict) and spec.get("task_id") == task_id]
                          if response.get("source_backed_reference_projection") else None,
    )
    return task_results._complete_v2_task(
        state_path=state_path,
        state=state,
        tool_name="tool_build_composite_report",
        run_dir=run_dir,
        task_id=task_id,
        status="partial_report_ready" if (blocked_tasks or incomplete_designs) else "report_ready",
        phase="partial_report_ready" if (blocked_tasks or incomplete_designs) else "report_ready",
        message=(
            "Composite report built with incomplete downstream design outputs."
            if (blocked_tasks or incomplete_designs)
            else "Composite report built."
        ),
        artifacts=final_artifacts,
    )
