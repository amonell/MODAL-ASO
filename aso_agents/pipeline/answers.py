"""Record answers and apply them to the goal or pending task."""

import json
from copy import deepcopy
from typing import Any, Dict, List, Optional

from . import (
    checkpoints as checkpoint_store, clarifications as clarification_rules, goal_audit, model_calls,
    orthologs as ortholog_selection, planning as action_plan, planning_agents,
    references as reference_checks, runtime as runtime_services, state as run_state, target_questions,
    task_graph as task_dependencies, tasks as task_results, tiling as tiling_tools,
)
from .review_agents import provided_sequence_role_agent
from agents import function_tool
from aso_agents.async_utils import run_async_from_sync
from aso_agents.clarification_identity import match_caller_replies, preserve_reply_sources
from aso_agents.goal_values import (
    normalize_isoform_transcript_confirmation_items as _normalize_isoform_transcript_confirmation_items,
)
from aso_agents.transcript_chooser_agent import (
    interpret_additional_transcript_selections, interpret_transcript_confirmation_answer,
)


@function_tool
def request_clarification(
    state_path: str,
    questions: Optional[List[str]] = None,
    reason: str = "",
    clarification_kind: str = "general",
    restart_stage: str = "resolution",
    context: str = "",
    why_this_matters: str = "",
    recommendation: str = "",
    suggested_answers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Pause execution and request human clarification; stores pending questions in run state."""
    return _record_clarification(
        state_path, from_execution=False, questions=questions, reason=reason,
        clarification_kind=clarification_kind, restart_stage=restart_stage,
        context=context, why_this_matters=why_this_matters,
        recommendation=recommendation, suggested_answers=suggested_answers,
    )


def _record_clarification(
    state_path: str,
    *,
    from_execution: bool,
    questions: Optional[List[str]] = None,
    reason: str = "",
    clarification_kind: str = "general",
    restart_stage: str = "resolution",
    context: str = "",
    why_this_matters: str = "",
    recommendation: str = "",
    suggested_answers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Save a planned question or one raised inside a built-in execution tool.

    A controller-dispatched tool has no automatic runner lease. Keep the origin
    private so the model cannot authorize its own questions through the schema.
    """
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}

    run_dir = state.get("run_dir")
    planning = action_plan._derive_next_actions(state)
    auto = (
        planning.get("clarification_request")
        if isinstance(planning, dict) and isinstance(planning.get("clarification_request"), dict)
        else None
    )
    if auto is None:
        auto = clarification_rules._pending_clarification_request_from_state(
            state,
            state.get("pending_questions") if isinstance(state.get("pending_questions"), list) else [],
        )

    if not clarification_rules._clarification_request_allowed_for_state(state, planning):
        direct_questions = clarification_rules._normalize_questions_input(questions)
    else:
        direct_questions = []

    if not (from_execution and direct_questions) and not clarification_rules._clarification_request_allowed_for_state(
        state, planning, direct_questions=direct_questions,
    ):
        return {
            "status": "fatal_error",
            "error": "ad_hoc_request_clarification_not_allowed",
            "message": "Clarification is only allowed when planning exposes an explicit clarification_request or pending questions.",
        }

    normalized_questions: List[str] = []
    normalized_suggested_answers: List[str] = []
    if isinstance(auto, dict):
        normalized_questions = clarification_rules._normalize_questions_input(auto.get("questions"))
        reason = str(auto.get("reason") or "").strip()
        clarification_kind = str(auto.get("kind") or "general").strip().lower() or "general"
        restart_stage = str(auto.get("restart_stage") or "resolution").strip().lower() or "resolution"
        context = str(auto.get("context") or "").strip()
        why_this_matters = str(auto.get("why_this_matters") or "").strip()
        recommendation = str(auto.get("recommendation") or "").strip()
        normalized_suggested_answers = clarification_rules._normalize_text_items(auto.get("suggested_answers"))
    else:
        normalized_questions = direct_questions or clarification_rules._normalize_questions_input(questions)
        normalized_suggested_answers = clarification_rules._normalize_text_items(suggested_answers)

    if not normalized_questions:
        return {"status": "fatal_error", "error": "no_questions_provided"}

    clarification = state.get("clarification")
    if not isinstance(clarification, dict):
        clarification = {"isoform_scope_confirmed": False}
        state["clarification"] = clarification
    clarification["kind"] = (clarification_kind or "general").strip().lower()
    clarification["reason"] = (reason or "").strip()
    clarification["restart_stage"] = (restart_stage or "resolution").strip().lower()
    clarification["requested_at"] = run_state._timestamp()
    clarification["questions_count"] = len(normalized_questions)
    clarification_context = (context or "").strip()
    clarification_why = (why_this_matters or "").strip()
    clarification_recommendation = (recommendation or "").strip()
    if clarification_context:
        clarification["context"] = clarification_context
    else:
        clarification.pop("context", None)
    if clarification_why:
        clarification["why_this_matters"] = clarification_why
    else:
        clarification.pop("why_this_matters", None)
    if clarification_recommendation:
        clarification["recommendation"] = clarification_recommendation
    else:
        clarification.pop("recommendation", None)
    clarification["suggested_answers"] = normalized_suggested_answers
    clarification.pop("transcript_choices", None)
    if (clarification["kind"] == "isoform_transcript_confirmation"
            and isinstance(auto, dict) and auto.get("transcript_choices")):
        clarification["transcript_choices"] = deepcopy(auto["transcript_choices"])
    state["pending_questions"] = normalized_questions
    state["status"] = "needs_user_input"
    state["phase"] = "awaiting_clarification"
    state["last_error"] = None
    run_state._mark_last_tool(state, "request_clarification", "ok")
    run_state._event(state, "awaiting_clarification", f"Clarification requested ({clarification.get('kind')}).")
    run_state._save_state(state_path, state, snapshot_reason="clarification_requested")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "needs_user_input": True,
        "questions": normalized_questions,
        "reason": clarification.get("reason"),
        "clarification_kind": clarification.get("kind"),
        "context": clarification.get("context"),
        "why_this_matters": clarification.get("why_this_matters"),
        "recommendation": clarification.get("recommendation"),
        "suggested_answers": clarification.get("suggested_answers"),
    }


def submit_clarification_answers(
    state_path: str,
    answers: List[Any],
    answer_summary: str = "",
    *,
    from_caller: bool = False,
) -> Dict[str, Any]:
    """Save the replies and their source together before any application or restart."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}

    clarification = state.get("clarification")
    if not isinstance(clarification, dict):
        clarification = {"isoform_scope_confirmed": False}
        state["clarification"] = clarification
    run_dir = state.get("run_dir")

    pending_questions = state.get("pending_questions")
    pending_questions_list = pending_questions if isinstance(pending_questions, list) else []
    if not pending_questions_list:
        return {"status": "fatal_error", "error": "no_pending_clarification"}
    normalized_answers = match_caller_replies(pending_questions_list, answers)
    if not normalized_answers:
        return {
            "status": "needs_user_input",
            "stop_reason": "clarification_answers_mismatch",
            "pending_questions": pending_questions_list,
            "progress": "Please supply one answer for each question currently displayed.",
        }
    for entry in normalized_answers:
        refs = clarification_rules._clarification_evidence_refs(entry)
        entry.pop("evidence_refs", None)
        if refs:
            entry["evidence_refs"] = refs

    # The controller has no access to this function. A direct API invocation
    # does not confirm an external user's choice for the resolution fast path.
    preserve_reply_sources(state)
    source = "external_user" if from_caller else "api"
    clarification["answer_source"] = source
    history = state.get("clarification_history")
    if not isinstance(history, list):
        history = []
        state["clarification_history"] = history
    history.append(
        {
            "ts": run_state._timestamp(),
            "kind": clarification.get("kind") or "general",
            "reason": clarification.get("reason") or "",
            "answers": normalized_answers,
            "summary": (answer_summary or "").strip(),
            "answer_source": source,
        }
    )
    if len(history) > 100:
        del history[:-100]

    if str(clarification.get("kind") or "").strip().lower() == "isoform_scope":
        clarification["isoform_scope_confirmed"] = True
    clarification["pending_apply"] = True
    clarification.pop("question_details", None)
    clarification["last_answers"] = normalized_answers
    clarification["last_answer_summary"] = (answer_summary or "").strip()
    clarification["answered_at"] = run_state._timestamp()

    state["pending_questions"] = []
    restart_stage = task_dependencies._normalize_restart_stage(str(clarification.get("restart_stage") or "resolution")) or "resolution"
    state["status"] = "clarification_answers_ready"
    state["phase"] = "clarification_answers_ready"
    state["pending_clarification_restart_stage"] = restart_stage
    state["pending_clarification_issue_summary"] = (
        (answer_summary or "Clarification answers received; apply before restart.").strip()
    )
    state["last_error"] = None
    run_state._mark_last_tool(state, "submit_clarification_answers", "ok")
    run_state._event(state, state["phase"], f"Clarification answers accepted; waiting for apply at stage {restart_stage}.")
    run_state._save_state(state_path, state, snapshot_reason="clarification_answers")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "restart_stage": restart_stage,
        "answers_recorded": len(normalized_answers),
        "apply_required": True,
    }


def _apply_provided_sequence_role_answers(state, state_path, answers):
    pending = state.get("pending_sequence_role_confirmation") or {}
    items = pending.get("items") or []
    keys = [item["key"] for item in items]
    schema = {"type":"object", "properties":{"items":{"type":"array", "minItems":len(keys), "maxItems":len(keys),
        "items":{"type":"object", "properties":{"key":{"type":"string", "enum":keys},
        "role":{"type":"string", "enum":["antisense_oligo_sequence","target_site_sequence","unknown"]},
        "reason":{"type":"string"}}, "required":["key","role","reason"], "additionalProperties":False}}},
        "required":["items"], "additionalProperties":False}
    async def classify():
        agent = planning_agents._agent_with_strict_output_schema(provided_sequence_role_agent, schema_name="provided_sequence_role", schema=schema)
        return await model_calls._run_schema_validated_agent_once(agent=agent, prompt=json.dumps({"items":items,"answers":answers}),
            schema=schema, error_prefix="provided_sequence_role",
            contract_validator=lambda result: model_calls._json_schema_validation_errors(result, schema) or
                ([] if sorted(x.get("key", "") for x in result["items"]) == sorted(keys) else ["Return each supplied key exactly once"]))
    result = run_async_from_sync(classify) if keys and runtime_services.provider_credentials_available() else {}
    decisions = {item["key"]:item for item in result.get("items", [])} if not result.get("error") else {}
    confirmations = state.setdefault("provided_sequence_role_confirmations", {})
    for item in items:
        decision = decisions.get(item["key"]) or {"role":"unknown", "reason":"No unambiguous role confirmation was available."}
        confirmations[item["key"]] = {**decision, "answers":deepcopy(answers), "sequence":item["sequence"]}
    task_id = pending.get("task_id")
    validation = (state.get("task_validation") or {}).get(task_id)
    if isinstance(validation, dict):
        validation.update(status="runnable", issues=[], missing_fields=[], questions=[], reason="")
    status = (state.get("task_statuses") or {}).get(task_id)
    if isinstance(status, dict):
        status.update(status="pending", updated_at=run_state._timestamp())
    state["blocked_task_ids"] = [t for t in state.get("blocked_task_ids", []) if t != task_id]
    state["clarification_queue"] = [q for q in state.get("clarification_queue", []) if q.get("task_id") != task_id]
    state.pop("pending_sequence_role_confirmation", None)
    state.pop("pending_clarification_restart_stage", None)
    state.pop("pending_clarification_issue_summary", None)
    state["clarification"].update(pending_apply=False, applied_at=run_state._timestamp(), applied_restart_stage="")
    state.update(status="request_parsed_ready", phase="request_parsed_ready", pending_questions=[], last_error=None)
    run_state._mark_last_tool(state, "apply_clarification_to_goal", "ok")
    run_state._save_state(state_path, state, snapshot_reason="provided_sequence_role_applied")
    return {"status":"ok", "state_path":state_path, "run_dir":state.get("run_dir"), "restart_stage":"",
            "applied_answers":len(answers), "resumed_task_ids":[task_id]}


@function_tool
def apply_clarification_to_goal(
    state_path: str,
    restart_stage: str = "",
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Apply accepted clarification answers into run state so a restart can deterministically recompute outputs."""
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}

    clarification = state.get("clarification")
    if not isinstance(clarification, dict):
        clarification = {"isoform_scope_confirmed": False}
        state["clarification"] = clarification
    run_dir = state.get("run_dir")
    pending_apply = bool(clarification.get("pending_apply"))
    answers = clarification.get("last_answers")
    normalized_answers = answers if isinstance(answers, list) else []
    if clarification.get("answer_source") == "controller" and pending_apply:
        # A saved run can predate the separation between asking and answering.
        # Keep the round in the audit trail, but ask before applying anything.
        questions = state.get("pending_questions") or [
            item["question"].strip() for item in normalized_answers
            if isinstance(item, dict) and isinstance(item.get("question"), str) and item["question"].strip()
        ]
        if not questions:
            return {"status": "fatal_error", "error": "missing_original_clarification_question"}
        clarification["pending_apply"] = False
        if clarification.get("kind") == "isoform_scope":
            clarification["isoform_scope_confirmed"] = False
        state.update(status="needs_user_input", phase="awaiting_clarification", pending_questions=questions)
        state.pop("pending_clarification_issue_summary", None)
        state.pop("pending_clarification_restart_stage", None)
        run_state._event(state, state["phase"], "The model supplied the saved answer. Waiting for a caller reply.")
        run_state._save_state(state_path, state, snapshot_reason="clarification_reopened")
        return {"status": "needs_user_input", "state_path": str(run_state._state_path_to_obj(state_path)),
                "needs_user_input": True, "pending_questions": questions}
    # Prior answers remain in the history for provenance. A new question
    # needs its own reply, including when tools arrive together in one turn.
    if not pending_apply and state.get("pending_questions"):
        return {
            "status": "needs_user_input", "state_path": str(run_state._state_path_to_obj(state_path)),
            "needs_user_input": True, "pending_questions": state["pending_questions"],
        }
    if not normalized_answers:
        return {"status": "fatal_error", "error": "no_pending_clarification_application"}

    selection_kind = clarification.get("kind")
    if selection_kind in {"shortlist_size", "supplied_reference_background"}:
        resume_stage = "report" if selection_kind == "shortlist_size" else "resolution"
        if not pending_apply and clarification.get("applied_at") and not state.get("pending_questions"):
            return {"status":"ok", "state_path":state_path, "run_dir":run_dir,
                    "restart_stage":resume_stage, "scientific_recomputation":selection_kind != "shortlist_size",
                    "applied_answers":0, "already_applied":True}
        from ..shortlist_clarification import parse_size_answer
        try:
            preference = parse_size_answer(normalized_answers) if selection_kind == "shortlist_size" else {}
        except ValueError as exc:
            clarification["pending_apply"] = False
            state["pending_questions"] = [str(exc)]
            state["status"], state["phase"] = "needs_user_input", "awaiting_clarification"
            run_state._save_state(state_path, state, snapshot_reason="shortlist_size_unresolved")
            return {"status":"needs_user_input", "needs_user_input":True,
                    "state_path":state_path,"questions":state["pending_questions"]}
        child = clarification_rules._child_task_clarification_request_from_state(
            state, preferred_task_id=str(state.get("current_task_id") or ""))
        if child and child.get("kind") == selection_kind:
            if [item.get("question") for item in normalized_answers] != child.get("questions"):
                return {"status":"fatal_error", "error":f"{selection_kind}_answer_child_question_mismatch"}
            task_id = child["task_id"]
            artifact = state["task_artifacts"][task_id]
            artifact.update(child_resume_answers=deepcopy(normalized_answers),
                child_resume_summary=f"Apply the {selection_kind} clarification to this design only.",
                child_pending_questions=[], child_status="resume_requested")
            validation = state.setdefault("task_validation", {}).setdefault(task_id, {})
            validation.update(status="runnable", issues=[], questions=[], reason="")
            state.setdefault("task_statuses", {}).setdefault(task_id, {}).update(status="pending", updated_at=run_state._timestamp())
            state["blocked_task_ids"] = [item for item in state.get("blocked_task_ids", []) if item != task_id]
            state["clarification_queue"] = [item for item in state.get("clarification_queue", []) if item.get("task_id") != task_id]
            state.setdefault("clarification_qa_history", []).extend({**deepcopy(item),
                "kind":selection_kind, "task_id":task_id, "request_effect":"augment",
                "ts":run_state._timestamp(), "answer_source":clarification.get("answer_source", "controller")}
                for item in normalized_answers)
            clarification.update(pending_apply=False, applied_at=run_state._timestamp(), applied_restart_stage="")
            state.pop("pending_clarification_restart_stage", None)
            state.pop("pending_clarification_issue_summary", None)
            state.update(pending_questions=[], status="request_parsed_ready",
                phase="clarification_applied_task_resume", last_error=None)
            run_state._mark_last_tool(state, "apply_clarification_to_goal", "ok")
            run_state._save_state(state_path, state, snapshot_reason=f"{selection_kind}_child_resume")
            return {"status":"ok", "state_path":state_path, "run_dir":run_dir,
                    "restart_stage":"", "scientific_recomputation":selection_kind != "shortlist_size",
                    "applied_answers":len(normalized_answers), "resumed_child_task_ids":[task_id]}
        context = tiling_tools._load_goal_context_from_run_dir(run_dir)
        goal, final = context["structured_goal"], context["final_payload"]
        if selection_kind == "supplied_reference_background":
            from ..supplied_reference_role import apply_role_answers
            try:
                apply_role_answers(goal, normalized_answers)
            except ValueError as exc:
                clarification["pending_apply"] = False
                clarification["reason"] = str(exc)
                state["pending_questions"] = [p["question"] for p in goal.get("pending_supplied_reference_roles") or []]
                state.update(status="needs_user_input", phase="awaiting_clarification")
                run_state._save_state(state_path, state, snapshot_reason="supplied_reference_background_unresolved")
                return {"status": "needs_user_input", "needs_user_input": True,
                        "state_path": state_path, "questions": state["pending_questions"], "reason": str(exc)}
            final["supplied_sequence_roles"] = deepcopy(goal["supplied_sequence_roles"])
            final.pop("pending_supplied_reference_roles", None)
        goal.update(preference)
        final.update(preference)
        final.pop("report_payload", None)
        for item in normalized_answers:
            state.setdefault("clarification_qa_history", []).append({
                **deepcopy(item), "kind":selection_kind, "ts":run_state._timestamp(),
                "request_effect":"augment",
                "answer_source":clarification.get("answer_source", "controller")})
        context["payload"]["qa_history"] = clarification_rules._clarification_qa_history(state)
        checkpoint_store._save_goal_payload(run_dir, context["payload"], goal, final)
        clarification.update(pending_apply=False, applied_at=run_state._timestamp(), applied_restart_stage=resume_stage)
        state.pop("pending_clarification_restart_stage", None)
        state.pop("pending_clarification_issue_summary", None)
        state["pending_questions"] = []
        if selection_kind == "shortlist_size":
            state["status"], state["phase"] = "shortlist_size_ready", "shortlist_size_ready"
        else:
            state["status"], state["phase"] = "intake_ready", "restart_resolution_pending"
            state["pending_clarification_restart_stage"] = "resolution"
            clarification_rules._append_unique_force_stage(state, "resolution")
        state["last_error"] = None
        run_state._mark_last_tool(state, "apply_clarification_to_goal", "ok")
        run_state._save_state(state_path, state, snapshot_reason=f"{selection_kind}_applied")
        return {"status":"ok", "state_path":state_path, "run_dir":run_dir,
                "restart_stage":resume_stage, "scientific_recomputation":selection_kind != "shortlist_size",
                "applied_answers":len(normalized_answers)}

    scope_payload = {
        "original_request": str(state.get("request") or "").strip(),
        "clarification_kind": str(clarification.get("kind") or "").strip(),
        "clarification_reason": str(clarification.get("reason") or "").strip(),
        "answers": [
            {
                "answer_index": index,
                "question": str(item.get("question") or "").strip(),
                "answer": str(item.get("answer") or "").strip(),
            }
            for index, item in enumerate(normalized_answers)
            if isinstance(item, dict)
        ],
    }
    scope_resolution = (
        goal_audit._run_clarification_request_scope_sync(scope_payload)
        if runtime_services.provider_credentials_available()
        else {
            "decision": "augment_current_request",
            "replacement_answer_index": None,
            "reason": "No model provider was available; preserving the original request is the safe default.",
        }
    )
    if str(scope_resolution.get("error") or "").strip():
        scope_resolution = {
            "decision": "augment_current_request",
            "replacement_answer_index": None,
            "reason": "The scope classifier failed; preserving the original request is the safe default.",
        }
    clarification["request_scope_resolution"] = deepcopy(scope_resolution)
    scope_decision = str(scope_resolution.get("decision") or "").strip().lower()
    replacement_answer_index = scope_resolution.get("replacement_answer_index")
    if scope_decision == "replace_current_request":
        replacement_question = (
            normalized_answers[replacement_answer_index].get("question")
            if isinstance(replacement_answer_index, int)
            and not isinstance(replacement_answer_index, bool)
            and 0 <= replacement_answer_index < len(normalized_answers)
            and isinstance(normalized_answers[replacement_answer_index], dict)
            else None
        )
        # A reply to a parameter/fact question augments the task.  It cannot
        # silently turn a full request into the reply text, which would drop
        # unrelated constraints and requested exports.  Whole-task restatement
        # questions are the only clarification path that can replace a task.
        if not clarification_rules._clarification_question_is_aso_restatement(replacement_question):
            clarification["request_scope_override"] = {
                "classifier_decision": deepcopy(scope_resolution),
                "reason": "Replacement requires an explicit whole-task restatement question; preserving the original request and treating the reply as an augmentation.",
            }
            scope_decision = "augment_current_request"
            replacement_answer_index = None

    qa_history = state.get("clarification_qa_history")
    if not isinstance(qa_history, list):
        qa_history = []
    for answer_index, item in enumerate(normalized_answers):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not question and not answer:
            continue
        history_entry: Dict[str, Any] = {
            "question": question,
            "answer": answer,
            "request_effect": (
                "replace"
                if scope_decision == "replace_current_request"
                and answer_index == replacement_answer_index
                else "close"
                if scope_decision == "close_out_of_scope"
                else "augment"
            ),
        }
        if clarification.get("answer_source") in ("external_user", "api"):
            history_entry["answer_source"] = clarification["answer_source"]
        evidence_refs = clarification_rules._clarification_evidence_refs(item)
        if evidence_refs:
            history_entry["evidence_refs"] = evidence_refs
        qa_history.append(history_entry)
    if len(qa_history) > 300:
        qa_history = qa_history[-300:]
    state["clarification_qa_history"] = qa_history
    qa_history = clarification_rules._clarification_qa_history(state)
    if scope_decision == "close_out_of_scope":
        return clarification_rules._finish_intake_out_of_scope(
            state=state,
            state_path=state_path,
            tool_name="apply_clarification_to_goal",
        )
    effective_request = clarification_rules._effective_intake_request_text(
        str(state.get("request") or ""),
        qa_history,
    )
    request_was_replaced = bool(
        effective_request
        and effective_request != str(state.get("request") or "").strip()
    )
    if request_was_replaced:
        state["request"] = effective_request
    clarified_target_context = clarification_rules._target_context_from_clarification_answers(normalized_answers)
    if clarified_target_context:
        clarification_rules._apply_target_context_clarification_to_state(state, clarified_target_context)
        clarification["extracted_target_context"] = clarified_target_context
    if clarification_rules._apply_request_text_binding_interval_constraints_to_state(state, qa_history):
        clarification["extracted_binding_interval_constraints"] = True
    reference_data_root = reference_checks._reference_root_from_scoped_clarification(state)
    if reference_data_root:
        reference_data_root = reference_checks._apply_reference_data_root_choice(reference_data_root)
        state["reference_data_root"] = reference_data_root
    clarification_preseed = target_questions._explicit_splice_target_preseed_from_clarifications(state, normalized_answers)
    if clarification_preseed:
        state["design_objective_preseed"] = target_questions._merge_design_objective_preseed(
            state.get("design_objective_preseed"),
            clarification_preseed,
        )
        clarification["extracted_design_objective_preseed"] = deepcopy(clarification_preseed)

    # Free-form changes to splice outcomes return to semantic intake. The
    # reviewed typed goal is never rewritten by a prose conversion matcher.
    if str(clarification.get("kind") or "").strip().lower() == "isoform_transcript_scope":
        restart_stage = "intake"

    applied_cross_species_ortholog_confirmations = ortholog_selection._apply_cross_species_ortholog_clarification_to_goal(
        state,
        normalized_answers,
    )
    cross_species_clarification_active = (
        str(clarification.get("kind") or "").strip().lower() == "cross_species_ortholog_selection"
    )
    if cross_species_clarification_active and not applied_cross_species_ortholog_confirmations:
        pending_cross_species_ortholog_confirmations: List[Dict[str, Any]] = []
        structured_goal_for_retry: Dict[str, Any] = {}
        if isinstance(run_dir, str) and run_dir.strip():
            try:
                context = tiling_tools._load_goal_context_from_run_dir(run_dir.strip())
                structured_goal_for_retry = (
                    context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
                )
                pending_cross_species_ortholog_confirmations = ortholog_selection._cross_species_pending_items_from_goal(
                    structured_goal_for_retry,
                    context.get("final_payload") if isinstance(context.get("final_payload"), dict) else {},
                )
            except Exception:
                pending_cross_species_ortholog_confirmations = []
        if pending_cross_species_ortholog_confirmations:
            retry_payload = ortholog_selection._cross_species_ortholog_clarification_payload(
                structured_goal_for_retry,
                pending_cross_species_ortholog_confirmations,
            )
            clarification["pending_apply"] = False
            clarification["last_application_error"] = "cross_species_ortholog_selection_not_applied"
            state["pending_questions"] = retry_payload["questions"]
            task_results._apply_clarification_request_to_state(state, retry_payload)
            state["status"] = "needs_user_input"
            state["phase"] = "task_waiting_for_clarification"
            state["last_error"] = {
                "kind": "cross_species_ortholog_selection_not_applied",
                "message": "The clarification answer did not identify a valid requested-species ortholog.",
            }
            run_state._mark_last_tool(state, "apply_clarification_to_goal", "ok")
            run_state._event(
                state,
                state["phase"],
                "Cross-species ortholog clarification could not be applied; asking again.",
            )
            run_state._save_state(state_path, state, snapshot_reason="cross_species_ortholog_clarification_retry")
            return {
                "status": "ok",
                "state_path": str(run_state._state_path_to_obj(state_path)),
                "run_dir": run_dir,
                "needs_user_input": True,
                "pending_questions": retry_payload["questions"],
                "reason": "cross_species_ortholog_selection_not_applied",
                "applied_answers": len(normalized_answers),
                "applied_cross_species_ortholog_confirmations": 0,
            }

    if str(clarification.get("kind") or "") == "provided_sequence_role":
        return _apply_provided_sequence_role_answers(state, state_path, normalized_answers)

    task_validation = state.get("task_validation") if isinstance(state.get("task_validation"), dict) else {}
    task_statuses = state.get("task_statuses") if isinstance(state.get("task_statuses"), dict) else {}
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    if applied_cross_species_ortholog_confirmations:
        remaining_cross_species_ortholog_confirmations: List[Dict[str, Any]] = []
        if isinstance(run_dir, str) and run_dir.strip():
            try:
                context = tiling_tools._load_goal_context_from_run_dir(run_dir.strip())
                remaining_cross_species_ortholog_confirmations = ortholog_selection._cross_species_pending_items_from_goal(
                    context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {},
                    context.get("final_payload") if isinstance(context.get("final_payload"), dict) else {},
                )
            except Exception:
                remaining_cross_species_ortholog_confirmations = []
        if not remaining_cross_species_ortholog_confirmations:
            cross_species_blocked_task_ids = [
                str(task_id)
                for task_id, payload in task_validation.items()
                if isinstance(payload, dict)
                and str(payload.get("status") or "").strip().lower() == "blocked"
                and "cross_species_ortholog_selection" in {
                    str(item or "").strip()
                    for item in (payload.get("issues") or payload.get("missing_fields") or [])
                }
            ]
            for task_id in cross_species_blocked_task_ids:
                validation_entry = task_validation.get(task_id)
                if isinstance(validation_entry, dict):
                    validation_entry["status"] = "runnable"
                    validation_entry["issues"] = []
                    validation_entry["missing_fields"] = []
                    validation_entry["questions"] = []
                    validation_entry["reason"] = ""
                    validation_entry.pop("suggested_answers", None)
                status_entry = task_statuses.get(task_id)
                if isinstance(status_entry, dict):
                    status_entry["status"] = "pending"
                    status_entry["updated_at"] = run_state._timestamp()
                artifact_entry = task_artifacts.get(task_id)
                if isinstance(artifact_entry, dict):
                    artifact_entry["cross_species_ortholog_selection"] = "resolved"
                    artifact_entry["cross_species_ortholog_answers"] = deepcopy(normalized_answers)
            state["blocked_task_ids"] = [
                str(task_id)
                for task_id, payload in task_validation.items()
                if isinstance(payload, dict) and str(payload.get("status") or "").strip().lower() == "blocked"
            ]
            state["clarification_queue"] = [
                {
                    "task_id": str(task_id),
                    "label": str(payload.get("label") or payload.get("task_type") or task_id).strip(),
                    "missing_fields": task_dependencies._normalize_text_list(payload.get("missing_fields") or payload.get("issues")),
                    "questions": clarification_rules._normalize_questions_input(payload.get("questions")),
                    "reason": str(payload.get("reason") or "task_clarification_required").strip(),
                    "suggested_answers": clarification_rules._normalize_text_items(payload.get("suggested_answers")),
                }
                for task_id, payload in task_validation.items()
                if isinstance(payload, dict)
                and str(task_id or "").strip() in set(state.get("blocked_task_ids") or [])
            ]
    child_blocked_task_ids = [
        str(task_id)
        for task_id, payload in task_validation.items()
        if isinstance(payload, dict)
        and str(payload.get("status") or "").strip().lower() == "blocked"
        and "child_design_clarification_needed" in {
            str(item or "").strip()
            for item in (payload.get("issues") or [])
        }
    ]
    if child_blocked_task_ids:
        for task_id in child_blocked_task_ids:
            validation_entry = task_validation.get(task_id)
            if isinstance(validation_entry, dict):
                validation_entry["status"] = "runnable"
                validation_entry["issues"] = []
                validation_entry["questions"] = []
                validation_entry["reason"] = ""
            status_entry = task_statuses.get(task_id)
            if isinstance(status_entry, dict):
                status_entry["status"] = "pending"
                status_entry["updated_at"] = run_state._timestamp()
            artifact_entry = task_artifacts.get(task_id)
            if isinstance(artifact_entry, dict):
                artifact_entry["child_resume_answers"] = deepcopy(normalized_answers)
                artifact_entry["child_resume_summary"] = str(clarification.get("last_answer_summary") or "").strip()
                artifact_entry["child_pending_questions"] = []
                artifact_entry["child_status"] = "resume_requested"
                if reference_data_root:
                    artifact_entry["child_reference_data_root"] = reference_data_root
        state["blocked_task_ids"] = [
            str(task_id)
            for task_id, payload in task_validation.items()
            if isinstance(payload, dict) and str(payload.get("status") or "").strip().lower() == "blocked"
        ]
        state["clarification_queue"] = [
            deepcopy(payload)
            for task_id, payload in task_validation.items()
            if isinstance(payload, dict)
            and str(task_id or "").strip() in set(state["blocked_task_ids"])
        ]
        state["pending_questions"] = []
        clarification["pending_apply"] = False
        clarification["applied_at"] = run_state._timestamp()
        clarification["applied_restart_stage"] = ""
        clarification["applied_issue_summary"] = "Clarification answers were attached to blocked child design tasks."
        state["pending_clarification_restart_stage"] = ""
        state["pending_clarification_issue_summary"] = ""
        state["status"] = "request_parsed_ready"
        state["phase"] = "clarification_applied_task_resume"
        state["last_error"] = None
        run_state._mark_last_tool(state, "apply_clarification_to_goal", "ok")
        run_state._event(
            state,
            state["phase"],
            f"Clarification applied; {len(child_blocked_task_ids)} blocked child design task(s) are ready to resume.",
        )
        run_state._save_state(state_path, state, snapshot_reason="clarification_applied_child_tasks")
        return {
            "status": "ok",
            "state_path": str(run_state._state_path_to_obj(state_path)),
            "run_dir": run_dir,
            "restart_stage": "",
            "issue_summary": "",
            "applied_answers": len(normalized_answers),
            "resumed_child_task_ids": child_blocked_task_ids,
        }

    applied_transcript_confirmations = 0
    if (
        isinstance(run_dir, str)
        and run_dir.strip()
        and str(clarification.get("kind") or "").strip().lower() == "isoform_transcript_confirmation"
    ):
        run_dir_text = run_dir.strip()
        try:
            context = tiling_tools._load_goal_context_from_run_dir(run_dir_text)
            payload = context["payload"] if isinstance(context.get("payload"), dict) else {}
            final_payload = context["final_payload"] if isinstance(context.get("final_payload"), dict) else {}
            structured_goal = context["structured_goal"] if isinstance(context.get("structured_goal"), dict) else {}
            pending_items = _normalize_isoform_transcript_confirmation_items(
                structured_goal.get("pending_isoform_transcript_confirmations")
                or final_payload.get("pending_isoform_transcript_confirmations")
            )
            existing_items = _normalize_isoform_transcript_confirmation_items(
                structured_goal.get("isoform_transcript_confirmations")
                or final_payload.get("isoform_transcript_confirmations")
            )
            existing_by_isoform = {
                item["isoform_label"]: item for item in existing_items if item.get("isoform_label")
            }
            known_labels = set((structured_goal.get("isoform_transcripts") or {}).keys())
            for field in ("splice_isoform_objectives", "preservation_targets"):
                known_labels.update(item["isoform_label"] for item in structured_goal.get(field) or []
                                    if isinstance(item, dict) and item.get("isoform_label"))
            pending_labels = {item["isoform_label"] for item in pending_items}
            from ..clarification_identity import declared_product_scope
            product_scope = declared_product_scope(
                payload.get("request") or state.get("request"), structured_goal.get("splice_isoform_objectives"))
            product_ids = {tid.partition(".")[0] for ids in product_scope.values() for tid in ids}
            additional_selections = interpret_additional_transcript_selections(
                normalized_answers, sorted(label for label in known_labels - pending_labels
                                           if label.upper().partition(".")[0] not in product_ids))
            for selection in additional_selections:
                existing_by_isoform[selection["isoform_label"]] = selection
                applied_transcript_confirmations += 1
            transcript_candidates = clarification_rules._load_transcript_confirmation_candidates(structured_goal)
            answers_by_isoform, positional_answers, allow_positional_answers = clarification_rules._index_transcript_confirmation_answers(
                normalized_answers,
                pending_items,
            )
            positional_idx = 0
            pending_retry_items: List[Dict[str, Any]] = []
            for pending_item in pending_items:
                isoform_label = str(pending_item.get("isoform_label") or "").strip()
                if not isoform_label:
                    continue
                answer_item = answers_by_isoform.get(isoform_label)
                if answer_item is None and allow_positional_answers and positional_idx < len(positional_answers):
                    answer_item = positional_answers[positional_idx]
                    positional_idx += 1
                if answer_item is None:
                    pending_retry_items.append(dict(pending_item))
                    continue
                answer_text = str(answer_item.get("answer") or "").strip()
                question_text = str(answer_item.get("question") or "").strip()
                parsed = interpret_transcript_confirmation_answer(
                    answer_text,
                    question=question_text,
                    gene_symbol=str(structured_goal.get("gene_symbol") or "").strip(),
                    isoform_label=isoform_label,
                    suggested_transcript_id=str(
                        pending_item.get("suggested_transcript_id")
                        or pending_item.get("transcript_id")
                        or ""
                    ).strip(),
                    suggested_display_name=str(pending_item.get("display_name") or "").strip(),
                    suggested_description=str(pending_item.get("description") or "").strip(),
                    method=str(pending_item.get("method") or "").strip(),
                    confidence=str(pending_item.get("confidence") or "").strip(),
                    rationale=str(pending_item.get("rationale") or "").strip(),
                    evidence_summary=str(pending_item.get("evidence_summary") or "").strip(),
                    candidate_transcripts=transcript_candidates,
                    **({"declared_ids": product_scope[isoform_label]} if isoform_label in product_scope else {}),
                )
                decision = str(parsed.get("decision") or "").strip().lower()
                parsed_rationale = str(parsed.get("rationale") or "").strip()
                if decision == "clarify":
                    retry_item = dict(pending_item)
                    retry_item["raw_answer"] = answer_text
                    retry_item["error"] = parsed_rationale or "The answer did not identify one transcript clearly enough."
                    pending_retry_items.append(retry_item)
                    continue
                record: Dict[str, Any] = {
                    "isoform_label": isoform_label,
                    "decision": decision,
                    "raw_answer": answer_text,
                    "method": pending_item.get("method") or "",
                    "confidence": pending_item.get("confidence") or "",
                    "rationale": pending_item.get("rationale") or "",
                    "suggested_transcript_id": pending_item.get("suggested_transcript_id")
                    or pending_item.get("transcript_id")
                    or "",
                }
                transcript_id = parsed.get("transcript_id")
                if transcript_id:
                    record["transcript_id"] = transcript_id
                if decision == "delegate":
                    record["delegation_quote"] = parsed["delegation_quote"]
                    for key in ("evidence_summary", "evidence_refs"):
                        if pending_item.get(key):
                            record[key] = deepcopy(pending_item[key])
                if parsed_rationale:
                    record["note"] = parsed_rationale
                display_name = str(pending_item.get("display_name") or "").strip()
                description = str(pending_item.get("description") or "").strip()
                if display_name:
                    record["display_name"] = display_name
                if description:
                    record["description"] = description
                existing_by_isoform[isoform_label] = record
                applied_transcript_confirmations += 1
            confirmations_payload = list(existing_by_isoform.values())
            from aso_agents.clarification_identity import apply_confirmed_transcript_identities
            for container in (structured_goal, final_payload):
                apply_confirmed_transcript_identities(container, confirmations_payload)
            if confirmations_payload:
                structured_goal["isoform_transcript_confirmations"] = deepcopy(confirmations_payload)
                final_payload["isoform_transcript_confirmations"] = deepcopy(confirmations_payload)
            else:
                structured_goal.pop("isoform_transcript_confirmations", None)
                final_payload.pop("isoform_transcript_confirmations", None)
            if pending_retry_items:
                structured_goal["pending_isoform_transcript_confirmations"] = deepcopy(pending_retry_items)
                final_payload["pending_isoform_transcript_confirmations"] = deepcopy(pending_retry_items)
            else:
                structured_goal.pop("pending_isoform_transcript_confirmations", None)
                final_payload.pop("pending_isoform_transcript_confirmations", None)
            structured_goal.pop("isoform_resolution_locked", None)
            final_payload.pop("isoform_resolution_locked", None)
            final_payload.pop("isoform_resolution", None)
            checkpoint_store._save_goal_payload(run_dir_text, payload, structured_goal, final_payload)
        except Exception as exc:
            return {
                "status": "fatal_error",
                "error": f"apply_isoform_transcript_confirmation_failed: {exc}",
            }

    requested_restart = task_dependencies._normalize_restart_stage(restart_stage)
    if not requested_restart:
        requested_restart = task_dependencies._normalize_restart_stage(state.get("pending_clarification_restart_stage"))
    if not requested_restart:
        requested_restart = task_dependencies._normalize_restart_stage(clarification.get("restart_stage"))
    if not requested_restart:
        requested_restart = "resolution"

    prompt = state.pop("pending_exon_ordinal_choice", None)
    if (prompt and requested_restart == "intake" and selection_kind == "goal_intake"
            and pending_apply and not request_was_replaced and len(normalized_answers) == 1):
        from ..exon_identity_clarification import confirmed_ordinal_only
        if confirmed_ordinal_only(target_questions._load_structured_goal_for_clarification_preseed(state),
                                  prompt, qa_history, state.get("request") or ""):
            requested_restart = "resolution"
            issue_summary = "Recheck the confirmed transcript position against the saved reference."

    summary = str(issue_summary or "").strip()
    if not summary:
        summary = str(state.get("pending_clarification_issue_summary") or "").strip()
    if not summary:
        summary = "Clarification answers were applied and require recomputation from checkpoint."

    clarification["pending_apply"] = False
    clarification["applied_at"] = run_state._timestamp()
    clarification["applied_restart_stage"] = requested_restart
    clarification["applied_issue_summary"] = summary
    state["pending_clarification_restart_stage"] = requested_restart
    state["pending_clarification_issue_summary"] = summary
    state["pending_questions"] = []
    clarification_rules._append_unique_force_stage(state, requested_restart)
    if requested_restart == "intake":
        state["status"] = "initialized"
        state["phase"] = "restart_intake_pending"
    elif requested_restart == "resolution":
        state["status"] = "intake_ready"
        state["phase"] = "restart_resolution_pending"
    else:
        state["status"] = "resolution_ready"
        state["phase"] = f"restart_{requested_restart}_pending"
    state["last_error"] = None
    run_state._mark_last_tool(state, "apply_clarification_to_goal", "ok")
    run_state._event(
        state,
        state["phase"],
        f"Clarification applied. Next step: restart from {requested_restart}.",
    )
    run_state._save_state(state_path, state, snapshot_reason="clarification_applied")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "restart_stage": requested_restart,
        "issue_summary": summary,
        "applied_answers": len(normalized_answers),
        "applied_transcript_confirmations": applied_transcript_confirmations,
        "applied_cross_species_ortholog_confirmations": applied_cross_species_ortholog_confirmations,
    }
