"""Interpret clarification questions, answers and previously supplied context."""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifact_paths as input_paths, contracts as request_contracts, planning as action_plan,
    state as run_state, task_graph as task_dependencies,
)
from .controller_policy import _is_execution_tool_name
from .expression import _target_context_text_validation_issue, _target_context_to_text
from .runtime import _coerce_positive_int
from aso_agents.clarification_identity import request_replies
from aso_agents.goal_values import (
    normalize_isoform_transcript_confirmation_items as _normalize_isoform_transcript_confirmation_items,
)
from aso_agents.species_config import normalize_species
from aso_agents.transcript_chooser_agent import list_transcripts


def _workflow_stage_order_for_state(state: Dict[str, Any]) -> List[str]:
    return task_dependencies._normalize_workflow_stage_order(
        state.get("workflow_stage_order"),
        state.get("workflow_name"),
    )


def _routing_execution_pending(state: Dict[str, Any]) -> bool:
    routing_state = state.get("routing") if isinstance(state.get("routing"), dict) else {}
    try:
        total_steps = int(routing_state.get("total_steps") or 0)
    except Exception:
        total_steps = 0
    try:
        next_goal_index = int(routing_state.get("next_goal_index") or 0)
    except Exception:
        next_goal_index = 0
    return total_steps > 0 and next_goal_index < total_steps


def _planned_allowed_next_tools_for_state(state: Dict[str, Any]) -> List[str]:
    planning = action_plan._derive_next_actions(state)
    allowed = planning.get("allowed_next_tools") if isinstance(planning.get("allowed_next_tools"), list) else []
    return [str(tool).strip() for tool in allowed if str(tool).strip()]


def _reject_disallowed_tool_call(
    *,
    state_path: str,
    state: Dict[str, Any],
    tool_name: str,
) -> Optional[Dict[str, Any]]:
    if (
        tool_name == "restart_from_stage"
        and str(state.get("status") or "").strip().lower() == "failed"
    ):
        return None
    allowed_next_tools = _planned_allowed_next_tools_for_state(state)
    if allowed_next_tools and tool_name not in allowed_next_tools:
        return {
            "status": "fatal_error",
            "error": "tool_not_allowed_in_current_state",
            "tool_name": tool_name,
            "state_path": str(run_state._state_path_to_obj(state_path)),
            "allowed_next_tools": allowed_next_tools,
        }
    # The transition list after evaluate_step_output is intentionally broad so
    # the controller can inspect and recover. It is not a license to skip the
    # selected workflow branch. Check the planner's concrete actions as well.
    planning = action_plan._derive_next_actions(state)
    next_actions = planning.get("next_actions") if isinstance(planning, dict) else None
    planned_tools = [
        str(action.get("tool") or "").strip()
        for action in next_actions
        if isinstance(action, dict) and str(action.get("tool") or "").strip()
    ] if isinstance(next_actions, list) else []
    if planned_tools and tool_name not in planned_tools:
        return {
            "status": "retryable_error",
            "error": "tool_not_selected_by_current_plan",
            "tool_name": tool_name,
            "state_path": str(run_state._state_path_to_obj(state_path)),
            "next_actions": next_actions,
            "message": "Read the current run state and execute one of planning.next_actions.",
        }
    return None


def _append_unique_force_stage(state: Dict[str, Any], stage: str) -> None:
    normalized = task_dependencies._normalize_restart_stage(stage)
    if not normalized:
        return
    force_queue = state.get("force_rerun_stages")
    if not isinstance(force_queue, list):
        force_queue = []
    force_queue.append(normalized)
    state["force_rerun_stages"] = sorted(
        set(task_dependencies._normalize_restart_stage(item) for item in force_queue if task_dependencies._normalize_restart_stage(item))
    )


def _clarification_evidence_refs(item: Any) -> List[str]:
    if not isinstance(item, dict):
        return []
    raw_refs = item.get("evidence_refs")
    if isinstance(raw_refs, str):
        raw_refs = [raw_refs]
    if not isinstance(raw_refs, list):
        return []
    return list(
        dict.fromkeys(
            str(ref).strip()
            for ref in raw_refs
            if str(ref).strip()
        )
    )


def _clarification_qa_history(state: Dict[str, Any], *, active_only=False) -> List[Dict[str, Any]]:
    pairs = {}
    for key, item in request_replies(state):
        effect = str(item.get("request_effect") or "").strip().lower()
        if active_only and key in pairs:
            pairs[key] = pairs.pop(key)
        pair = pairs.setdefault(key, {"question": key[0], "answer": key[1]})
        if item.get("answer_source") == "external_user":
            pair["answer_source"] = "external_user"
        elif item.get("answer_source") == "api":
            pair.setdefault("answer_source", "api")
        if effect in {"augment", "replace", "close"}:
            pair["request_effect"] = effect
        refs = _clarification_evidence_refs(item)
        if refs:
            pair["evidence_refs"] = list(dict.fromkeys(pair.get("evidence_refs", []) + refs))
    history = list(pairs.values())
    if active_only:
        # The saved rounds mirror the applied history without request_effect.
        # Merge them first so a mirror can't restore a superseded answer.
        start = next((i + 1 for i in reversed(range(len(history)))
                      if history[i].get("request_effect") in {"replace", "close"}), 0)
        return [item for item in history[start:] if item["answer"]]
    return history


def _clarification_question_mentions_target_context(question: Any) -> bool:
    text = str(question or "").strip().lower().replace("-", " ").replace("_", " ")
    if not text:
        return False
    return bool(
        "target context" in text
        or "biological context" in text
        or "biological target context" in text
        or ("cell type" in text and "tissue" in text)
        or ("cell line" in text and "context" in text)
        or ("experimental" in text and "context" in text)
    )


def _answer_looks_like_biological_target_context(answer: Any) -> bool:
    text = _target_context_to_text(answer)
    if not text or _target_context_text_validation_issue(text):
        return False
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if normalized in {"download to default", "download default", "skip", "stop", "continue"}:
        return False
    if text.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", text):
        return False
    biological_clues = (
        "cell",
        "cells",
        "cell line",
        "tissue",
        "neuron",
        "fibroblast",
        "hepatocyte",
        "myotube",
        "organoid",
        "in vitro",
        "in vivo",
        "model",
        "assay",
        "patient",
        "human",
        "mouse",
        "rat",
        "liver",
        "brain",
        "muscle",
        "kidney",
        "lung",
        "heart",
        "hek",
        "hela",
        "huh",
        "k562",
        "a549",
        "ipsc",
    )
    return any(clue in normalized for clue in biological_clues)


def _baseline_target_context_from_clarification_answer(question: Any, answer: Any) -> str:
    question_text = str(question or "").strip()
    answer_text = _target_context_to_text(answer)
    if not question_text or not answer_text:
        return ""
    question_normalized = re.sub(r"[^a-z0-9]+", " ", question_text.lower()).strip()
    answer_normalized = re.sub(r"[^a-z0-9]+", " ", answer_text.lower()).strip()
    if not question_normalized or not answer_normalized:
        return ""
    if answer_text.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", answer_text):
        return ""
    baseline_answers = {
        "general",
        "baseline",
        "broad",
        "broad baseline",
        "general baseline",
        "general context",
        "no specific tissue",
        "no specific cell type",
        "no specific tissue or cell type",
        "no specific disease",
        "no specific model",
        "no specific disease or model",
        "no preference",
        "not specific",
        "nonspecific",
        "non specific",
        "you determine",
        "you decide",
        "your choice",
        "default",
        "canonical",
        "whatever you think",
    }
    if answer_normalized not in baseline_answers:
        return ""
    if not any(
        clue in question_normalized
        for clue in (
            "broad baseline",
            "general human baseline",
            "general baseline",
            "baseline context",
            "no specific tissue",
            "no specific cell",
            "no specific disease",
            "no specific model",
            "biological target context",
            "tissue and/or cell",
        )
    ):
        return ""
    for species in ("human", "mouse", "rat"):
        if re.search(rf"\b{species}\b", question_normalized):
            return f"general {species} baseline"
    return "general baseline"


def _target_context_from_clarification_answers(answers: Any) -> str:
    if not isinstance(answers, list):
        return ""
    for item in reversed(answers):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = _target_context_to_text(item.get("answer"))
        if not answer:
            continue
        if not _clarification_question_mentions_target_context(question):
            continue
        baseline_context = _baseline_target_context_from_clarification_answer(question, answer)
        if baseline_context:
            return baseline_context
        if _answer_looks_like_biological_target_context(answer):
            return answer
    return ""


def _interval_coverage_question_mentions_policy(question: Any) -> bool:
    text = str(question or "").strip().lower().replace("-", " ").replace("_", " ")
    if not text:
        return False
    return bool(
        ("union" in text and ("per interval" in text or "any site" in text or "coverage" in text))
        or ("separately" in text and "interval" in text)
        or ("cover any" in text and ("site" in text or "interval" in text))
        or ("coverage" in text and ("interval" in text or "site" in text))
    )


def _interval_coverage_policy_from_clarification_answers(answers: Any) -> str:
    if not isinstance(answers, list):
        return ""
    for item in reversed(answers):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not answer or not _interval_coverage_question_mentions_policy(question):
            continue
        normalized = re.sub(r"[^a-z0-9]+", " ", answer.lower()).strip()
        if (
            normalized == "union"
            or "union coverage" in normalized
            or "overlap any one" in normalized
            or "cover any site" in normalized
            or "cover any one" in normalized
            or "combined ranked" in normalized
            or "do not split" in normalized
        ):
            return "union"
        if (
            "per interval" in normalized
            or "separate top" in normalized
            or "separate candidate" in normalized
            or "ensure coverage for each" in normalized
        ) and "do not" not in normalized:
            return "per_interval"
    return ""


def _request_text_interval_overlap_requirement(text: Any, qa_history: Optional[List[Dict[str, str]]] = None) -> Tuple[str, Optional[int]]:
    chunks = [str(text or "")]
    for item in qa_history or []:
        if isinstance(item, dict):
            chunks.append(str(item.get("question") or ""))
            chunks.append(str(item.get("answer") or ""))
    combined = " ".join(chunk for chunk in chunks if chunk)
    normalized = re.sub(r"[^a-z0-9_]+", " ", combined.lower()).strip()
    overlap_requirement = ""
    if (
        "any overlap counts" in normalized
        or re.search(r"\b(?:accept|allow|permit|use)\s+any\s+overlap\b", normalized)
        or re.search(r"\bwith\s+any\s+overlap\b", normalized)
        or re.search(r"\bany\s+overlap\s+with\s+(?:each|any|the)\s+(?:site|sites|interval|intervals|region|regions)\b", normalized)
        or "partial overlap counts" in normalized
        or "partial overlap" in normalized
        or re.search(r"\b1\s+(?:nt|bp|base|nucleotide)\s+overlap\s+is\s+sufficient\b", normalized)
        or _interval_coverage_policy_from_clarification_answers(qa_history or []) == "union"
    ):
        overlap_requirement = "any_overlap"
    elif (
        "full containment" in normalized
        or "fully contained" in normalized
        or "entirely within" in normalized
    ) and "do not require full containment" not in normalized:
        overlap_requirement = "full_containment"
    min_overlap: Optional[int] = None
    if (
        re.search(r"\bminimum_overlap_bp\b.{0,40}\b1\b", combined, flags=re.IGNORECASE | re.DOTALL)
        or re.search(r"\bmin(?:imum)?\s+overlap(?:\s+bp)?\b.{0,40}\b1\b", normalized)
        or re.search(r"\b1\s+(?:nt|bp|base|nucleotide)\s+overlap\s+is\s+sufficient\b", normalized)
    ):
        min_overlap = 1
    return overlap_requirement, min_overlap


def _request_text_has_binding_interval_intent(text: Any) -> bool:
    normalized = str(text or "").lower()
    if not normalized.strip():
        return False
    binding_terms = (
        "target-site",
        "target site",
        "binding site",
        "regulatory site",
        "regulatory interval",
        "3' utr",
        "3 utr",
        "utr3",
        "eclip",
        "mir-",
        "mirna",
        "targetscan",
        "blocker",
        "blocking",
    )
    splice_terms = ("splice", "splicing", "donor", "acceptor", "junction")
    return any(term in normalized for term in binding_terms) and not any(term in normalized for term in splice_terms)


def _explicit_bed_interval_constraints_from_request_text(
    request_text: Any,
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, Any]]:
    from . import target_questions
    text = str(request_text or "")
    if not text.strip() or not _request_text_has_binding_interval_intent(text):
        return []
    intervals: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, int, int, str]] = set()
    for idx, match in enumerate(
        re.finditer(
            r"\b(?:(?P<assembly>hg19|hg38|grch37|grch38)\s+)?"
            r"(?P<chrom>chr[0-9A-Za-z_.]+|[0-9]{1,2}|X|Y|MT|M)"
            r"\s*:\s*(?P<start>\d[\d,]*)\s*[-\u2013\u2014]\s*(?P<end>\d[\d,]*)",
            text,
            flags=re.IGNORECASE,
        ),
        start=1,
    ):
        start = _coerce_positive_int(str(match.group("start")).replace(",", ""))
        end = _coerce_positive_int(str(match.group("end")).replace(",", ""))
        chrom = str(match.group("chrom") or "").strip()
        if not chrom or start is None or end is None or start == end:
            continue
        if not chrom.lower().startswith("chr"):
            chrom = f"chr{chrom}"
        left = text[max(0, match.start() - 140): match.start()]
        label = ""
        label_match = re.search(r"(?P<label>[A-Za-z0-9][A-Za-z0-9_ /'().+-]{1,90})\s*:\s*$", left)
        if label_match:
            label = re.sub(r"\s+", " ", str(label_match.group("label") or "").strip())
            label = re.sub(r"^(?:and|or|the|exact answer to the site localization question)\s+", "", label, flags=re.IGNORECASE).strip()
        if not label or len(label) > 90:
            label = f"user_interval_{idx}"
        right = text[match.end(): match.end() + 40]
        strand = target_questions._strand_from_clarification_text(f"{match.group(0)} {right}") or "+"
        entry: Dict[str, Any] = {
            "interval_id": re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower() or f"user_interval_{idx}",
            "label": label,
            "chrom": chrom,
            "start": min(start, end),
            "end": max(start, end),
            "strand": strand,
        }
        assembly = str(match.group("assembly") or "").strip()
        if assembly:
            entry["genome_build"] = "GRCh38" if assembly.lower() in {"hg38", "grch38"} else "GRCh37"
        key = (entry["chrom"], int(entry["start"]), int(entry["end"]), strand)
        if key in seen:
            continue
        seen.add(key)
        intervals.append(entry)
    if not intervals:
        return []
    overlap_requirement, min_overlap = _request_text_interval_overlap_requirement(text, qa_history)
    constraint: Dict[str, Any] = {
        "constraint_id": "user_provided_target_intervals",
        "label": "User-provided target intervals",
        "operator": "union",
        "source_type": "explicit_rows",
        "coordinate_space": "genomic",
        "intervals_bed0_half_open": intervals,
        "source": "user_request",
    }
    if overlap_requirement:
        constraint["aso_overlap_requirement"] = overlap_requirement
    if min_overlap is not None:
        constraint["minimum_overlap_bp"] = min_overlap
    interval_builds = {
        str(item.get("genome_build") or "").strip()
        for item in intervals
        if str(item.get("genome_build") or "").strip()
    }
    if len(interval_builds) == 1:
        constraint["genome_build"] = next(iter(interval_builds))
    return [constraint]


def _remove_resolved_interval_coverage_blocks(
    request_envelope: Dict[str, Any],
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> bool:
    policy = _interval_coverage_policy_from_clarification_answers(qa_history or [])
    if not policy:
        return False
    blocked_tasks = request_envelope.get("blocked_tasks")
    if not isinstance(blocked_tasks, list):
        return False
    retained: List[Dict[str, Any]] = []
    changed = False
    for item in blocked_tasks:
        if not isinstance(item, dict):
            retained.append(item)
            continue
        item_copy = deepcopy(item)
        questions = _normalize_questions_input(item_copy.get("questions"))
        kept_questions = [
            question
            for question in questions
            if not _interval_coverage_question_mentions_policy(question)
        ]
        if len(kept_questions) != len(questions):
            changed = True
        if kept_questions:
            item_copy["questions"] = kept_questions
            retained.append(item_copy)
        else:
            item_copy.pop("questions", None)
            fields = task_dependencies._normalize_text_list(item_copy.get("missing_fields") or item_copy.get("issues"))
            kept_fields = [
                field
                for field in fields
                if "coverage" not in field.lower() and "interval" not in field.lower()
            ]
            if kept_fields:
                item_copy["missing_fields"] = kept_fields
                retained.append(item_copy)
            else:
                changed = True
    if retained:
        request_envelope["blocked_tasks"] = retained
    else:
        request_envelope.pop("blocked_tasks", None)
    return changed


def _apply_request_text_binding_interval_constraints_to_envelope(
    request_envelope: Any,
    request_text: Any,
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> bool:
    if not isinstance(request_envelope, dict):
        return False
    constraints = _explicit_bed_interval_constraints_from_request_text(request_text, qa_history)
    if not constraints:
        return _remove_resolved_interval_coverage_blocks(request_envelope, qa_history)
    changed = False
    default_context = request_envelope.get("default_context")
    default_context = default_context if isinstance(default_context, dict) else {}
    root_goal = request_envelope.get("structured_goal") if isinstance(request_envelope.get("structured_goal"), dict) else {}

    def _apply_to_goal(goal: Dict[str, Any]) -> None:
        nonlocal changed
        if not isinstance(goal, dict):
            return
        # Explicit coordinate intervals in the user's request are authoritative.
        # Model-inferred eCLIP/miRNA constraints may retain the labels while
        # dropping the coordinates, which would otherwise launch a different
        # live-data search instead of tiling the supplied spans.
        if goal.get("region_constraints") != constraints:
            goal["region_constraints"] = deepcopy(constraints)
            changed = True
        overlap_requirement, min_overlap = _request_text_interval_overlap_requirement(request_text, qa_history)
        if overlap_requirement and goal.get("aso_overlap_requirement") in (None, "", [], {}):
            goal["aso_overlap_requirement"] = overlap_requirement
            changed = True
        if min_overlap is not None and goal.get("minimum_overlap_bp") in (None, "", [], {}):
            goal["minimum_overlap_bp"] = min_overlap
            changed = True
        if not str(goal.get("target_region") or "").strip() and re.search(r"\b(?:3'?|three prime)\s*utr\b|utr3", str(request_text or ""), flags=re.IGNORECASE):
            goal["target_region"] = "utr3"
            changed = True
        if str(goal.get("intent") or "").strip().lower() in {"", "target_site_blocking", "steric_blocker"}:
            goal["intent"] = "binding"
            changed = True

    _apply_to_goal(root_goal)
    if root_goal:
        request_envelope["structured_goal"] = root_goal
    tasks = request_envelope.get("tasks") if isinstance(request_envelope.get("tasks"), list) else []
    for task in tasks:
        if not isinstance(task, dict) or task_dependencies._normalize_task_type_value(task.get("task_type")) != "design_new_asos":
            continue
        context = task.get("context")
        if not isinstance(context, dict):
            context = {}
            task["context"] = context
            changed = True
        goal = context.get("structured_goal")
        if not isinstance(goal, dict):
            goal = deepcopy(root_goal) if root_goal else {}
            context["structured_goal"] = goal
            changed = True
        _apply_to_goal(goal)
        if context.get("region_constraints") != goal.get("region_constraints"):
            context["region_constraints"] = deepcopy(goal.get("region_constraints"))
            changed = True
        for field in ("aso_overlap_requirement", "minimum_overlap_bp", "target_region", "intent"):
            if goal.get(field) not in (None, "", [], {}) and context.get(field) in (None, "", [], {}):
                context[field] = deepcopy(goal.get(field))
                changed = True
    changed = _remove_resolved_interval_coverage_blocks(request_envelope, qa_history) or changed
    if changed:
        finalized = request_contracts._finalize_request_envelope_contract(request_envelope)
        request_envelope.clear()
        request_envelope.update(finalized)
    return changed


def _apply_request_text_binding_interval_constraints_to_state(
    state: Dict[str, Any],
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> bool:
    from . import tasks as task_results
    request_text = str(state.get("request") or "")
    history = qa_history if isinstance(qa_history, list) else _clarification_qa_history(state)
    changed = False
    request_envelope = state.get("request_envelope")
    if isinstance(request_envelope, dict):
        envelope_copy = deepcopy(request_envelope)
        if _apply_request_text_binding_interval_constraints_to_envelope(envelope_copy, request_text, history):
            state["request_envelope"] = envelope_copy
            task_results._sync_request_metadata_from_envelope(state, envelope_copy)
            changed = True
    return changed


def _set_structured_goal_target_context_from_clarification(goal: Any, target_context: str) -> bool:
    if not isinstance(goal, dict) or not target_context:
        return False
    changed = False
    if goal.get("target_context") != target_context:
        goal["target_context"] = target_context
        changed = True
    expression_settings = goal.get("off_target_expression")
    if not isinstance(expression_settings, dict):
        expression_settings = {}
        changed = True
    if expression_settings.get("target_context") != target_context:
        expression_settings["target_context"] = target_context
        changed = True
    if expression_settings:
        goal["off_target_expression"] = expression_settings
    programs = goal.get("design_programs") if isinstance(goal.get("design_programs"), list) else []
    for program in programs:
        if not isinstance(program, dict):
            continue
        if program.get("target_context") != target_context:
            program["target_context"] = target_context
            changed = True
    return changed


def _set_context_target_context_from_clarification(context: Any, target_context: str) -> bool:
    if not isinstance(context, dict) or not target_context:
        return False
    changed = False
    if context.get("target_context") != target_context:
        context["target_context"] = target_context
        changed = True
    structured_goal = context.get("structured_goal")
    if isinstance(structured_goal, dict):
        changed = _set_structured_goal_target_context_from_clarification(structured_goal, target_context) or changed
    return changed


def _remove_resolved_target_context_blocks(request_envelope: Dict[str, Any]) -> bool:
    blocked_tasks = request_envelope.get("blocked_tasks")
    if not isinstance(blocked_tasks, list):
        return False
    retained: List[Dict[str, Any]] = []
    changed = False
    for item in blocked_tasks:
        if not isinstance(item, dict):
            retained.append(item)
            continue
        item_copy = deepcopy(item)
        fields = task_dependencies._normalize_text_list(item_copy.get("missing_fields") or item_copy.get("issues"))
        kept_fields = [
            field
            for field in fields
            if "target_context" not in field.lower() and "target context" not in field.lower()
        ]
        questions = _normalize_questions_input(item_copy.get("questions"))
        kept_questions = [
            question
            for question in questions
            if not _clarification_question_mentions_target_context(question)
        ]
        if len(kept_fields) != len(fields) or len(kept_questions) != len(questions):
            changed = True
        if kept_fields:
            item_copy["missing_fields"] = kept_fields
        else:
            item_copy.pop("missing_fields", None)
        if kept_questions:
            item_copy["questions"] = kept_questions
        else:
            item_copy.pop("questions", None)
        if kept_fields or kept_questions:
            retained.append(item_copy)
    if retained:
        request_envelope["blocked_tasks"] = retained
    else:
        request_envelope.pop("blocked_tasks", None)
    return changed


def _apply_target_context_clarification_to_request_envelope(
    request_envelope: Any,
    target_context: str,
) -> bool:
    if not isinstance(request_envelope, dict) or not target_context:
        return False
    changed = False
    for key in ("default_context", "shared_inputs"):
        container = request_envelope.get(key)
        if isinstance(container, dict):
            changed = _set_context_target_context_from_clarification(container, target_context) or changed
    changed = _set_context_target_context_from_clarification(request_envelope, target_context) or changed
    if isinstance(request_envelope.get("structured_goal"), dict):
        changed = _set_structured_goal_target_context_from_clarification(request_envelope["structured_goal"], target_context) or changed
    tasks = request_envelope.get("tasks") if isinstance(request_envelope.get("tasks"), list) else []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        if task_dependencies._normalize_task_type_value(task.get("task_type")) != "design_new_asos":
            continue
        context = task.get("context")
        if not isinstance(context, dict):
            context = {}
            task["context"] = context
            changed = True
        changed = _set_context_target_context_from_clarification(context, target_context) or changed
        changed = _set_context_target_context_from_clarification(task, target_context) or changed
    changed = _remove_resolved_target_context_blocks(request_envelope) or changed
    if changed:
        finalized = request_contracts._finalize_request_envelope_contract(request_envelope)
        request_envelope.clear()
        request_envelope.update(finalized)
    return changed


def _apply_target_context_clarification_to_state(state: Dict[str, Any], target_context: str) -> bool:
    from . import checkpoints as checkpoint_store, tasks as task_results, tiling as tiling_tools
    if not isinstance(state, dict) or not target_context:
        return False
    changed = False
    request_envelope = state.get("request_envelope")
    if isinstance(request_envelope, dict):
        changed = _apply_target_context_clarification_to_request_envelope(request_envelope, target_context) or changed
        state["request_envelope"] = request_envelope
        task_results._sync_request_metadata_from_envelope(state, request_envelope)

    task_graph = state.get("task_graph") if isinstance(state.get("task_graph"), dict) else {}
    tasks = task_graph.get("tasks") if isinstance(task_graph.get("tasks"), list) else []
    for task in tasks:
        if isinstance(task, dict) and task_dependencies._normalize_task_type_value(task.get("task_type")) == "design_new_asos":
            changed = _set_context_target_context_from_clarification(task.get("context"), target_context) or changed

    task_contexts = state.get("task_contexts") if isinstance(state.get("task_contexts"), dict) else {}
    for context in task_contexts.values():
        changed = _set_context_target_context_from_clarification(context, target_context) or changed

    task_validation = state.get("task_validation") if isinstance(state.get("task_validation"), dict) else {}
    for entry in task_validation.values():
        if not isinstance(entry, dict):
            continue
        changed = _set_context_target_context_from_clarification(entry.get("context"), target_context) or changed
        issues = task_dependencies._normalize_text_list(entry.get("issues"))
        filtered_issues = [
            issue
            for issue in issues
            if "target_context" not in issue.lower() and "target context" not in issue.lower()
        ]
        questions = _normalize_questions_input(entry.get("questions"))
        filtered_questions = [
            question
            for question in questions
            if not _clarification_question_mentions_target_context(question)
        ]
        if len(filtered_issues) != len(issues) or len(filtered_questions) != len(questions):
            entry["issues"] = filtered_issues
            entry["questions"] = filtered_questions
            if not filtered_issues and not filtered_questions and str(entry.get("status") or "").strip().lower() == "blocked":
                entry["status"] = "runnable"
                entry["reason"] = ""
            changed = True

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
            "questions": _normalize_questions_input(payload.get("questions")),
            "reason": str(payload.get("reason") or "task_context_missing").strip(),
        }
        for task_id, payload in task_validation.items()
        if isinstance(payload, dict) and str(payload.get("status") or "").strip().lower() == "blocked"
    ]

    run_dir = str(state.get("run_dir") or "").strip()
    if run_dir:
        try:
            context = tiling_tools._load_goal_context_from_run_dir(run_dir)
            payload = context["payload"] if isinstance(context.get("payload"), dict) else {}
            final_payload = context["final_payload"] if isinstance(context.get("final_payload"), dict) else {}
            structured_goal = context["structured_goal"] if isinstance(context.get("structured_goal"), dict) else {}
            payload_envelope = payload.get("request_envelope") if isinstance(payload.get("request_envelope"), dict) else None
            final_envelope = final_payload.get("request_envelope") if isinstance(final_payload.get("request_envelope"), dict) else None
            if isinstance(payload_envelope, dict):
                changed = _apply_target_context_clarification_to_request_envelope(payload_envelope, target_context) or changed
            if isinstance(final_envelope, dict):
                changed = _apply_target_context_clarification_to_request_envelope(final_envelope, target_context) or changed
            changed = _set_structured_goal_target_context_from_clarification(structured_goal, target_context) or changed
            changed = _set_structured_goal_target_context_from_clarification(final_payload, target_context) or changed
            if changed:
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        except Exception:
            pass
    return changed


def _decode_json_like(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    if text[0] not in {"[", "{"}:
        return value
    try:
        return json.loads(text)
    except Exception:
        return value


def _normalize_text_items(raw_items: Any) -> List[str]:
    raw_items = _decode_json_like(raw_items)
    if isinstance(raw_items, dict):
        for key in ("items", "questions", "suggested_answers", "values"):
            candidate = raw_items.get(key)
            if isinstance(candidate, (list, str)):
                raw_items = candidate
                break
    if isinstance(raw_items, list):
        normalized: List[str] = []
        for item in raw_items:
            parsed_item = _decode_json_like(item)
            if isinstance(parsed_item, dict):
                for key in ("text", "value", "label", "question", "answer"):
                    candidate = str(parsed_item.get(key) or "").strip()
                    if candidate:
                        normalized.append(candidate)
                        break
                else:
                    dumped = json.dumps(parsed_item, ensure_ascii=False).strip()
                    if dumped:
                        normalized.append(dumped)
            else:
                text = str(parsed_item).strip()
                if text:
                    normalized.append(text)
        return normalized
    if isinstance(raw_items, str):
        text = raw_items.strip()
        if not text:
            return []
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) > 1:
            normalized: List[str] = []
            for line in lines:
                cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
                if cleaned:
                    normalized.append(cleaned)
            return normalized
        return [text]
    return []


def _normalize_questions_input(raw_questions: Any) -> List[str]:
    raw_questions = _decode_json_like(raw_questions)
    if isinstance(raw_questions, dict):
        for key in ("questions", "items", "values"):
            candidate = raw_questions.get(key)
            if isinstance(candidate, (list, str)):
                raw_questions = candidate
                break
    if isinstance(raw_questions, str):
        text = raw_questions.strip()
        if not text:
            return []
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) > 1:
            normalized: List[str] = []
            for line in lines:
                cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
                if cleaned:
                    normalized.append(cleaned)
            return _dedupe_clarification_questions(normalized)
        numbered = re.findall(r"\d+[.)]\s*([^?]+?\?)", text)
        if numbered:
            return _dedupe_clarification_questions([item.strip() for item in numbered if item.strip()])
        return [text]
    return _dedupe_clarification_questions(_normalize_text_items(raw_questions))


def _question_has_lexical_content(question: Any) -> bool:
    """Return whether a proposed question contains any human-readable token.

    This is deliberately only a structural boundary. Whether the text is a
    necessary or answerable clarification remains the independent review
    agent's decision; punctuation-only serialization fragments are not valid
    obligations to place on a user.
    """

    return any(character.isalnum() for character in str(question or ""))


_QUESTION_STOPWORDS: Set[str] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "if",
    "in",
    "is",
    "it",
    "me",
    "or",
    "of",
    "on",
    "that",
    "the",
    "this",
    "to",
    "want",
    "what",
    "which",
    "with",
    "you",
    "your",
}
_RESOURCE_CLARIFICATION_TOKENS: Set[str] = {
    "accessible",
    "artifact",
    "artifacts",
    "attach",
    "directory",
    "file",
    "inspect",
    "local",
    "path",
    "provide",
    "referenced",
    "replacement",
    "run",
    "source",
    "upload",
}


def _question_tokens(question: str) -> Set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", str(question or "").lower())
        if len(token) > 2 and token not in _QUESTION_STOPWORDS
    }


def _question_path_refs(question: str) -> Set[str]:
    refs: Set[str] = set()
    for match in re.findall(r"(?<![A-Za-z0-9_.-])(?:/|~/)[^\s`'\",;:)]+", str(question or "")):
        refs.add(match.rstrip("."))
    return refs


def _question_file_refs(question: str) -> Set[str]:
    text = str(question or "")
    refs: Set[str] = set()
    for path_ref in _question_path_refs(text):
        name = Path(path_ref).name.strip().lower().rstrip(".")
        if name:
            refs.add(name)
        text = text.replace(path_ref, " ")
    for match in re.findall(r"(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+\.[A-Za-z0-9]{2,8})(?![A-Za-z0-9_.-])", text):
        cleaned = match.strip().lower().rstrip(".")
        if cleaned:
            refs.add(cleaned)
    return refs


def _question_identifier_refs(question: str) -> Set[str]:
    text = str(question or "")
    for path_ref in _question_path_refs(text):
        text = text.replace(path_ref, " ")
    return {
        token.lower()
        for token in re.findall(r"\b[a-zA-Z][a-zA-Z0-9]*_[a-zA-Z0-9_]+\b", text)
    }


def _questions_are_near_duplicate(existing: str, candidate: str) -> bool:
    existing_text = str(existing or "").strip().lower()
    candidate_text = str(candidate or "").strip().lower()
    if not existing_text or not candidate_text:
        return False
    if existing_text == candidate_text:
        return True

    existing_paths = _question_path_refs(existing)
    candidate_paths = _question_path_refs(candidate)
    if existing_paths and candidate_paths and existing_paths.isdisjoint(candidate_paths):
        return False
    existing_files = _question_file_refs(existing)
    candidate_files = _question_file_refs(candidate)
    if existing_files and candidate_files and existing_files.isdisjoint(candidate_files):
        return False
    shared_files = existing_files & candidate_files
    existing_identifiers = _question_identifier_refs(existing)
    candidate_identifiers = _question_identifier_refs(candidate)
    if existing_identifiers and candidate_identifiers and existing_identifiers.isdisjoint(candidate_identifiers):
        return False

    existing_tokens = _question_tokens(existing)
    candidate_tokens = _question_tokens(candidate)
    # Similar wording can refer to different columns, versions, numbers or
    # opposite choices. Only combine paraphrases of a missing resource request.
    first = existing_tokens & _RESOURCE_CLARIFICATION_TOKENS
    second = candidate_tokens & _RESOURCE_CLARIFICATION_TOKENS
    if len(first) < 3 or len(second) < 3:
        return False
    if shared_files:
        return True
    overlap = existing_tokens & candidate_tokens
    containment = len(overlap) / min(len(existing_tokens), len(candidate_tokens))
    return len(first & second) >= 2 and containment >= 0.4


def _question_content_action_score(question: str) -> int:
    tokens = _question_tokens(question)
    content_tokens = {
        "cds",
        "contents",
        "corresponding",
        "dna",
        "enst",
        "exact",
        "file",
        "mrna",
        "paste",
        "sequence",
        "transcript",
        "upload",
    }
    score = len(tokens & content_tokens)
    lower = str(question or "").lower()
    if "valid run directory, artifact file, or aso set source" in lower:
        score -= 3
    if "referenced artifact path does not exist" in lower:
        score -= 1
    return score


def _question_specificity_score(question: str) -> Tuple[int, int, int, int, int]:
    text = str(question or "")
    text_without_paths = text
    for path_ref in _question_path_refs(text_without_paths):
        text_without_paths = text_without_paths.replace(path_ref, " ")
    return (
        _question_content_action_score(text),
        len(_question_file_refs(text)),
        len(_question_path_refs(text)),
        len(re.findall(r"`[^`]+`|'[^']+'|\"[^\"]+\"", text_without_paths)),
        len(_question_tokens(text_without_paths)),
    )


def _dedupe_clarification_questions(questions: List[str]) -> List[str]:
    deduped: List[str] = []
    seen_exact: Set[str] = set()
    for question in questions:
        text = str(question or "").strip()
        if not text or not _question_has_lexical_content(text):
            continue
        exact_key = re.sub(r"\s+", " ", text.lower())
        if exact_key in seen_exact:
            continue
        seen_exact.add(exact_key)
        duplicate_index: Optional[int] = None
        for idx, existing in enumerate(deduped):
            if _questions_are_near_duplicate(existing, text):
                duplicate_index = idx
                break
        if duplicate_index is None:
            deduped.append(text)
            continue
        if _question_specificity_score(text) > _question_specificity_score(deduped[duplicate_index]):
            deduped[duplicate_index] = text
    return deduped


def _resolved_clarification_evidence(
    qa_history: List[Dict[str, Any]],
    *,
    max_refs: int = 8,
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for item in qa_history or []:
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        clarification_scope = {
            "question": question,
            "answer": answer,
            "policy": (
                "This source may substantiate only the paired clarification "
                "answer; it is not an additional user request."
            ),
        }
        for ref in _clarification_evidence_refs(item):
            if ref in seen or len(entries) >= max_refs:
                continue
            seen.add(ref)
            if not input_paths._artifact_ref_is_local_path(ref):
                entries.append(
                    {
                        "ref": ref,
                        "kind": "external_reference",
                        "clarification_scope": deepcopy(clarification_scope),
                    }
                )
                continue
            path = input_paths._artifact_ref_path(ref)
            entry: Dict[str, Any] = {
                "ref": ref,
                "resolved_path": str(path),
                "exists": path.exists(),
                "clarification_scope": deepcopy(clarification_scope),
            }
            # The selected answer carries the resolved fact. Keep the cited
            # source as provenance without exposing unrelated source content as
            # additional request evidence. Task-consumed artifacts are indexed
            # independently through declared artifact references.
            if path.exists():
                entry["is_dir"] = path.is_dir()
            entries.append(entry)
    return entries


def _render_request_workbench_history(qa_history: List[Dict[str, Any]]) -> str:
    if not qa_history:
        return "(none)"
    lines: List[str] = []
    for idx, item in enumerate(qa_history, start=1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not question and not answer:
            continue
        lines.append(f"{idx}. Q: {question or '(missing)'}")
        lines.append(f"   A: {answer or '(missing)'}")
        request_effect = str(item.get("request_effect") or "").strip().lower()
        if request_effect in {"augment", "replace", "close"}:
            lines.append(f"   Request effect: {request_effect}")
        evidence_refs = _clarification_evidence_refs(item)
        if evidence_refs:
            lines.append(
                "   Evidence refs: "
                + json.dumps(evidence_refs, ensure_ascii=False)
            )
    resolved_evidence = _resolved_clarification_evidence(qa_history)
    if resolved_evidence:
        lines.extend(
            [
                "Resolved source evidence (authoritative only within each paired clarification question/answer; it is not additional request intent):",
                json.dumps(
                    resolved_evidence,
                    ensure_ascii=False,
                    indent=2,
                ),
            ]
        )
    return "\n".join(lines) if lines else "(none)"


_ASO_INTAKE_RESTATEMENT_QUESTION = (
    "Please describe the ASO task you want, including the target and desired effect."
)


def _clarification_question_is_aso_restatement(question: Any) -> bool:
    text = re.sub(r"[^a-z0-9]+", " ", str(question or "").lower()).strip()
    if not text:
        return False
    if "restate" in text and "aso" in text:
        return True
    return "doesn t look like an aso" in text or (
        "aso" in text and "task" in text and ("describe" in text or "related" in text)
    )


def _effective_intake_request_text(original: str, qa_history: Any) -> str:
    original_text = str(original or "").strip()
    if not isinstance(qa_history, list):
        return original_text
    for item in reversed(qa_history):
        if not isinstance(item, dict):
            continue
        if str(item.get("request_effect") or "").strip().lower() != "replace":
            continue
        answer = str(item.get("answer") or "").strip()
        if answer:
            return answer
    return original_text


def _intake_should_close_out_of_scope(original: str, qa_history: Any) -> bool:
    """Use the audited clarification decision; prose alone cannot close a run."""
    if not isinstance(qa_history, list):
        return False
    for item in reversed(qa_history):
        if not isinstance(item, dict):
            continue
        effect = str(item.get("request_effect") or "").strip().lower()
        if effect == "replace":
            return False
        if effect == "close":
            return True
    return False


def _intake_should_ask_aso_restatement(original: str, qa_history: Any) -> bool:
    """Handle an empty greeting locally; classify substantive requests semantically.

    Chemistry notation, exclusions and unfamiliar wording must reach the request
    workbench. Clarification history also belongs to that semantic review.
    """
    if qa_history:
        return False
    return str(original or "").strip().casefold() in {
        "", "hi", "hello", "hey", "hello there", "hi there", "hey there",
    }


def _finish_intake_out_of_scope(
    *,
    state: Dict[str, Any],
    state_path: str,
    tool_name: str,
) -> Dict[str, Any]:
    run_dir = state.get("run_dir")
    run_dir_text = run_dir.strip() if isinstance(run_dir, str) and run_dir.strip() else ""
    reason = (
        "This request is outside ASO design, evaluation, or analysis. "
        "The intake is closed instead of asking again for an ASO task."
    )
    state["status"] = "out_of_scope"
    state["phase"] = "out_of_scope"
    state["last_error"] = None
    state["pending_questions"] = []
    clarification = state.get("clarification")
    if not isinstance(clarification, dict):
        clarification = {"isoform_scope_confirmed": False}
        state["clarification"] = clarification
    clarification["kind"] = "out_of_scope"
    clarification["reason"] = reason
    clarification["pending_apply"] = False
    if run_dir_text:
        state["artifacts"] = run_state._discover_core_artifacts(run_dir_text)
    run_state._mark_last_tool(state, tool_name, "ok")
    run_state._event(state, "out_of_scope", reason)
    run_state._save_state(state_path, state, snapshot_reason="intake_out_of_scope")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir_text,
        "intake_status": "out_of_scope",
        "out_of_scope": True,
        "reason": reason,
    }


def _pause_intake_for_aso_restatement(
    *,
    state: Dict[str, Any],
    state_path: str,
    tool_name: str,
) -> Dict[str, Any]:
    run_dir = state.get("run_dir")
    run_dir_text = run_dir.strip() if isinstance(run_dir, str) and run_dir.strip() else ""
    question = _ASO_INTAKE_RESTATEMENT_QUESTION
    reason = "The current text is not an ASO design, evaluation, or analysis request I can run yet."
    payload = {
        "kind": "aso_task_restatement",
        "reason": reason,
        "restart_stage": "intake",
        "why_this_matters": (
            "I need a concrete ASO task before I can design, evaluate, or analyze anything."
        ),
        "recommendation": (
            "Reply with the ASO task, or say you do not want ASO work and I will close intake."
        ),
    }
    state["status"] = "intake_partial"
    state["phase"] = "intake_partial"
    state["last_error"] = None
    state["pending_questions"] = [question]
    clarification = state.get("clarification")
    if not isinstance(clarification, dict):
        clarification = {"isoform_scope_confirmed": False}
    state["clarification"] = _update_goal_intake_clarification_from_payload(
        clarification,
        payload,
        [question],
    )
    if run_dir_text:
        state["artifacts"] = run_state._discover_core_artifacts(run_dir_text)
    run_state._mark_last_tool(state, tool_name, "ok")
    run_state._event(state, "intake_partial", reason)
    run_state._save_state(state_path, state, snapshot_reason="intake_aso_task_restatement")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir_text,
        "intake_partial": True,
        "intake_status": "need_clarification",
        "pending_questions": [question],
        "reason": reason,
    }


def _build_request_workbench_followup_prompt(
    user_request: str,
    qa_history: List[Dict[str, str]],
    current_envelope: Optional[Dict[str, Any]] = None,
    validation_feedback: Optional[List[Dict[str, Any]]] = None,
) -> str:
    history_text = _render_request_workbench_history(qa_history)
    envelope_text = (
        json.dumps(current_envelope, indent=2, sort_keys=True)
        if isinstance(current_envelope, dict) and current_envelope
        else "(none)"
    )
    effective_request = _effective_intake_request_text(user_request, qa_history)
    feedback_text = (
        json.dumps(validation_feedback, indent=2, sort_keys=True)
        if isinstance(validation_feedback, list) and validation_feedback
        else "(none)"
    )
    return (
        "Continue V3 ASO request intake using the original request and clarification history below.\n\n"
        f"Original request: {effective_request}\n"
        f"Clarification history:\n{history_text}\n\n"
        f"Current request envelope:\n{envelope_text}\n\n"
        f"Prior validation feedback:\n{feedback_text}\n\n"
        "Refine the current request envelope in place using the clarification answers. Preserve every "
        "existing task and its task_id unless the user explicitly cancelled that task. Resolve matching "
        "blocked_tasks without renumbering unrelated tasks. Do not infer cancellation from a clarification "
        "answer. If an answer requests every option or otherwise expands one blocked scope into multiple "
        "scopes, replace that blocked task with one independently scoped task per requested option, assign "
        "stable derived task_ids, and replace references to the old task_id in downstream dependencies with "
        "references to every expanded task. Do not repeat a question that the clarification history answered. "
        "A clarification answer augments the original request unless its Request effect is explicitly "
        "marked replace. Only a replace-marked answer becomes the current request; ASO terminology, "
        "coordinates, or target details in an augment answer do not make it a replacement. Do not keep "
        "earlier declined-ASO answers as blockers after a replace-marked answer. When prior validation "
        "feedback is present, correct every reported path according to its supplied reason and exact "
        "schema. Preserve user-authored nomenclature exactly as request-facing nomenclature; do not "
        "replace it with resolver-derived labels. Store resolved annotations only in canonical fields "
        "whose schemas explicitly represent resolved metadata. Remove an unsupported optional assertion "
        "instead of inventing evidence for it. "
        "Only ask new questions if absolutely necessary."
    )


def _request_parse_output_from_envelope_preseed(
    state: Dict[str, Any],
    qa_history: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Reuse a parent-validated task envelope without reinterpreting it as prose."""

    if qa_history:
        return {}
    preseed = state.get("request_envelope_preseed")
    if not isinstance(preseed, dict) or not preseed:
        return {}
    return {
        "status": "ready",
        "questions": [],
        "reason": None,
        "request_envelope": deepcopy(preseed),
    }


def _parse_llm_json_object(payload: Any, error_prefix: str) -> Dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    decoded = _decode_json_like(payload)
    if isinstance(decoded, dict):
        return decoded
    raise RuntimeError(f"{error_prefix} did not return a JSON object")


def _normalize_clarification_answers(raw_answers: Any, pending_questions: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    pending = [str(q).strip() for q in (pending_questions or []) if str(q).strip()]
    normalized: List[Dict[str, Any]] = []

    raw_answers = _decode_json_like(raw_answers)
    if isinstance(raw_answers, dict):
        candidate = raw_answers.get("answers")
        raw_answers = candidate if isinstance(candidate, list) else [raw_answers]

    if isinstance(raw_answers, str):
        raw_answers = _decode_json_like(raw_answers)
    if isinstance(raw_answers, dict):
        candidate = raw_answers.get("answers")
        raw_answers = candidate if isinstance(candidate, list) else [raw_answers]
    if isinstance(raw_answers, str):
        raw_answers = [raw_answers]

    if not isinstance(raw_answers, list):
        return []

    for idx, entry in enumerate(raw_answers):
        entry = _decode_json_like(entry)
        question = ""
        answer = ""
        evidence_refs: List[str] = []
        if isinstance(entry, dict):
            question = str(entry.get("question") or "").strip()
            answer = str(entry.get("answer") or "").strip()
            evidence_refs = _clarification_evidence_refs(entry)
            parsed_question = _decode_json_like(question)
            if isinstance(parsed_question, list):
                parsed_question_items = [str(item).strip() for item in parsed_question if str(item).strip()]
                if parsed_question_items:
                    if idx < len(parsed_question_items):
                        question = parsed_question_items[idx]
                    else:
                        question = parsed_question_items[0]
            elif isinstance(parsed_question, dict):
                for key in ("question", "text", "value", "label"):
                    candidate = str(parsed_question.get(key) or "").strip()
                    if candidate:
                        question = candidate
                        break
            parsed_answer = _decode_json_like(answer)
            if isinstance(parsed_answer, dict):
                nested_answer = str(parsed_answer.get("answer") or "").strip()
                nested_question = str(parsed_answer.get("question") or "").strip()
                if nested_answer:
                    answer = nested_answer
                if not question and nested_question:
                    question = nested_question
        else:
            answer = str(entry or "").strip()
        if not question and idx < len(pending):
            question = pending[idx]
        elif pending and question and question not in pending and idx < len(pending):
            question = pending[idx]
        # Drop malformed placeholder fragments that can appear from bad tool-call serialization.
        if answer and not re.search(r"[A-Za-z0-9]", answer):
            answer = ""
        if not answer:
            continue
        normalized_entry: Dict[str, Any] = {
            "question": question,
            "answer": answer,
        }
        if evidence_refs:
            normalized_entry["evidence_refs"] = evidence_refs
        normalized.append(normalized_entry)
    return normalized


def _match_transcript_confirmation_answer_label(
    answer_item: Any,
    pending_items: List[Dict[str, Any]],
) -> str:
    if not isinstance(answer_item, dict):
        return ""
    question_text = str(answer_item.get("question") or "").strip()
    if not question_text:
        return ""
    for pending_item in pending_items:
        if not isinstance(pending_item, dict):
            continue
        label = str(pending_item.get("isoform_label") or "").strip()
        if not label:
            continue
        quoted_variants = (
            f"'{label}'",
            f'"{label}"',
            f"`{label}`",
            f"‘{label}’",
            f"“{label}”",
        )
        if any(variant in question_text for variant in quoted_variants) or label in question_text:
            return label
    return ""


def _index_transcript_confirmation_answers(
    normalized_answers: List[Dict[str, str]],
    pending_items: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, str]], List[Dict[str, str]], bool]:
    answers_by_label: Dict[str, Dict[str, str]] = {}
    positional_answers: List[Dict[str, str]] = []
    saw_question_text = False
    for answer_item in normalized_answers:
        if not isinstance(answer_item, dict):
            continue
        if str(answer_item.get("question") or "").strip():
            saw_question_text = True
        label = _match_transcript_confirmation_answer_label(answer_item, pending_items)
        if label:
            answers_by_label.setdefault(label, answer_item)
        else:
            positional_answers.append(answer_item)
    return answers_by_label, positional_answers, not saw_question_text


def _load_transcript_confirmation_candidates(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    gene_symbol = str(structured_goal.get("gene_symbol") or "").strip()
    if not gene_symbol:
        return []
    species = normalize_species(structured_goal.get("species"))
    gene_id = str(structured_goal.get("gene_id") or "").strip() or None
    try:
        listing = list_transcripts(symbol=gene_symbol, species=species, gene_id=gene_id)
    except Exception:
        return []
    transcripts = listing.get("transcripts") if isinstance(listing, dict) else None
    return transcripts if isinstance(transcripts, list) else []


def _clarification_request_from_state(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from . import stage as stage_control
    run_dir_raw = state.get("run_dir")
    if not isinstance(run_dir_raw, str) or not run_dir_raw.strip():
        return None
    run_dir = run_dir_raw.strip()
    context = stage_control._goal_payload_context(run_dir)
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    if not isinstance(structured_goal, dict):
        return None

    pending_transcript_confirmations = _normalize_isoform_transcript_confirmation_items(
        structured_goal.get("pending_isoform_transcript_confirmations")
        or final_payload.get("pending_isoform_transcript_confirmations")
    )
    if pending_transcript_confirmations:
        context_lines: List[str] = []
        questions: List[str] = []
        for item in pending_transcript_confirmations[:8]:
            isoform_label = str(item.get("isoform_label") or "isoform").strip()
            transcript_id = str(
                item.get("suggested_transcript_id") or item.get("transcript_id") or "unknown"
            ).strip()
            method = str(item.get("method") or "auto").strip()
            confidence = str(item.get("confidence") or "unknown").strip()
            detail_bits = [f"{isoform_label}: suggested transcript {transcript_id}"]
            if method:
                detail_bits.append(f"method={method}")
            if confidence:
                detail_bits.append(f"confidence={confidence}")
            display_name = str(item.get("display_name") or "").strip()
            description = str(item.get("description") or "").strip()
            rationale = str(item.get("rationale") or "").strip()
            evidence_summary = str(item.get("evidence_summary") or "").strip()
            error = str(item.get("error") or "").strip()
            if display_name:
                detail_bits.append(f"name={display_name}")
            if description:
                detail_bits.append(f"description={description}")
            if rationale:
                detail_bits.append(f"rationale={rationale}")
            if evidence_summary:
                detail_bits.append(f"evidence={evidence_summary}")
            if error:
                detail_bits.append(f"issue={error}")
            context_lines.append("; ".join(detail_bits))
            if error:
                questions.append(f"For isoform '{isoform_label}': {error}")
            else:
                questions.append(
                    f"For isoform '{isoform_label}', should I use transcript {transcript_id}? "
                    "You can accept it, delegate the choice, skip it, upload a SnapGene reference, "
                    "paste an ENST ID, or describe the transcript you want."
                )
        return {
            "kind": "isoform_transcript_confirmation",
            "transcript_choices": [
                {"isoform_label": item.get("isoform_label"),
                 "transcript_id": item.get("suggested_transcript_id") or item.get("transcript_id"),
                 **{key: item[key] for key in ("lookup_source", "versioned_id", "display_name",
                                               "feature", "selection_reason", "is_default", "equal_matches", "confidence")
                    if item.get("lookup_source") and item.get(key) and not item.get("error")}}
                for item in pending_transcript_confirmations[:8]
            ],
            "reason": "Transcript resolution found one or more auto-matched isoform transcripts that need your confirmation before continuation.",
            "context": " | ".join(context_lines),
            "why_this_matters": (
                "Transcript choice changes exon structure, splice-site mapping, and downstream ASO ranking."
            ),
            "recommendation": (
                "You can accept, delegate a provisional choice, skip, upload, paste an ENST ID, or describe the transcript you want."
            ),
            "suggested_answers": ["accept" for _question in questions],
            "restart_stage": "resolution",
            "questions": questions,
        }

    clarification = state.get("clarification") if isinstance(state.get("clarification"), dict) else {}
    iso_scope_confirmed = bool(clarification.get("isoform_scope_confirmed"))
    if iso_scope_confirmed:
        return None

    intent = str(structured_goal.get("intent") or "").strip().lower()
    objectives = structured_goal.get("splice_isoform_objectives")
    objective_count = len(objectives) if isinstance(objectives, list) else 0
    isoform_scope_source = stage_control._normalize_isoform_scope_source(structured_goal.get("isoform_scope_source"))
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    resolved_isoform_count = len(isoform_transcripts) if isinstance(isoform_transcripts, dict) else 0
    transcript_policy = str(structured_goal.get("transcript_policy") or "").strip().lower()
    transcript_lock = structured_goal.get("transcript_lock")
    requested_isoforms = structured_goal.get("requested_isoform_labels")
    requested_isoform_count = len(requested_isoforms) if isinstance(requested_isoforms, list) else 0
    exon_label = structured_goal.get("exon_label")

    should_request_isoform_scope = (
        intent == "splice_modulation"
        and isoform_scope_source == "resolver_inferred"
        and resolved_isoform_count > 1
        and objective_count > 1
        and not isinstance(exon_label, int)
        and transcript_policy != "user_locked"
        and not (isinstance(transcript_lock, dict) and str(transcript_lock.get("value") or "").strip())
        and requested_isoform_count == 0
    )

    if should_request_isoform_scope:
        gene = str(structured_goal.get("gene_symbol") or "").strip() or "the target gene"
        exon_text = f"exon {exon_label}" if isinstance(exon_label, int) else "the requested exon"
        target_context = str(structured_goal.get("target_context") or "").strip()

        objective_lines: List[str] = []
        if isinstance(objectives, list):
            for idx, item in enumerate(objectives, start=1):
                if idx > 6:
                    objective_lines.append(f"{idx}) additional objective not shown.")
                    break
                if isinstance(item, dict):
                    label = ""
                    for key in ("label", "isoform_label", "transcript_id", "transcript", "name", "id"):
                        candidate = str(item.get(key) or "").strip()
                        if candidate:
                            label = candidate
                            break
                    direction = ""
                    for key in ("direction", "desired_direction", "desired_effect", "effect"):
                        candidate = str(item.get(key) or "").strip()
                        if candidate:
                            direction = candidate
                            break
                    objective_exon = item.get("exon_label")
                    parts: List[str] = []
                    if label:
                        parts.append(label)
                    if isinstance(objective_exon, int):
                        parts.append(f"exon {objective_exon}")
                    if direction:
                        parts.append(f"direction {direction}")
                    objective_desc = ", ".join(parts).strip() or json.dumps(item, ensure_ascii=False)
                else:
                    objective_desc = str(item).strip() or "unspecified objective"
                objective_lines.append(f"{idx}) {objective_desc}")

        context_bits = [f"You asked to modulate {exon_text} for {gene}."]
        if target_context:
            context_bits.append(f"Context: {target_context}.")
        context_bits.append("I inferred multiple isoform objectives from your request.")
        if objective_lines:
            context_bits.append("Inferred objectives: " + " | ".join(objective_lines))

        questions = [
            (
                "Should I optimize one primary isoform objective, or keep a multi-objective design?"
            )
        ]
        if objective_lines:
            questions.append(
                "If primary-objective mode, which inferred objective should be primary? Reply with its number."
            )
        else:
            questions.append(
                "If primary-objective mode, specify the primary isoform/transcript and desired direction."
            )

        suggested_answers = [
            "Use one primary objective (recommended for a clearer optimization target).",
        ]
        if objective_lines:
            suggested_answers.append("Primary objective: 1")
        else:
            suggested_answers.append("Primary objective: <isoform/transcript> with desired direction.")

        return {
            "kind": "isoform_scope",
            "reason": "I found multiple isoform objectives and need your preference before ranking candidates.",
            "context": " ".join(context_bits),
            "why_this_matters": (
                "Primary-vs-multi objective changes how ASOs are prioritized and can lead to different top candidates."
            ),
            "recommendation": (
                "If you are unsure, choose one primary objective first; we can expand to multi-objective afterward."
            ),
            "suggested_answers": suggested_answers,
            "restart_stage": "resolution",
            "questions": questions,
        }
    return None


def _child_task_clarification_request_from_state(
    state: Dict[str, Any],
    preferred_task_id: str = "",
) -> Optional[Dict[str, Any]]:
    from . import tasks as task_results
    task_artifacts = state.get("task_artifacts") if isinstance(state.get("task_artifacts"), dict) else {}
    task_validation = state.get("task_validation") if isinstance(state.get("task_validation"), dict) else {}
    ordered_task_ids: List[str] = []
    preferred = str(preferred_task_id or "").strip()
    if preferred:
        ordered_task_ids.append(preferred)
    ordered_task_ids.extend(
        [
            str(task.get("task_id") or "").strip()
            for task in task_results._task_graph_tasks(state)
            if isinstance(task, dict) and str(task.get("task_id") or "").strip()
        ]
    )
    for task_id in task_artifacts.keys():
        task_id_text = str(task_id or "").strip()
        if task_id_text:
            ordered_task_ids.append(task_id_text)
    seen: Set[str] = set()
    for task_id in ordered_task_ids:
        task_id_text = str(task_id or "").strip()
        if not task_id_text or task_id_text in seen:
            continue
        seen.add(task_id_text)
        artifact_entry = task_artifacts.get(task_id_text)
        if not isinstance(artifact_entry, dict):
            continue
        child_status = str(artifact_entry.get("child_status") or "").strip().lower()
        fallback_questions = _normalize_questions_input(artifact_entry.get("child_pending_questions"))
        if child_status != "needs_user_input" or not fallback_questions:
            continue
        validation_entry = task_validation.get(task_id_text) if isinstance(task_validation.get(task_id_text), dict) else {}
        child_state_path = str(artifact_entry.get("child_state_path") or "").strip()
        child_run_dir = str(artifact_entry.get("child_run_dir") or "").strip()
        payload: Dict[str, Any] = {
            "kind": "general",
            "reason": str(validation_entry.get("reason") or "").strip(),
            "restart_stage": "resolution",
            "questions": fallback_questions,
            "task_id": task_id_text,
        }
        if child_state_path:
            child_state_obj = Path(child_state_path).expanduser()
            if child_state_obj.exists():
                try:
                    child_state = json.loads(child_state_obj.read_text(encoding="utf-8"))
                except Exception:
                    child_state = {}
                if isinstance(child_state, dict):
                    clarification = child_state.get("clarification") if isinstance(child_state.get("clarification"), dict) else {}
                    child_questions = _normalize_questions_input(child_state.get("pending_questions"))
                    if child_questions:
                        payload["questions"] = child_questions
                    payload["kind"] = str(clarification.get("kind") or payload.get("kind") or "general").strip().lower() or "general"
                    payload["reason"] = str(clarification.get("reason") or payload.get("reason") or "").strip()
                    payload["restart_stage"] = (
                        str(clarification.get("restart_stage") or payload.get("restart_stage") or "resolution").strip().lower()
                        or "resolution"
                    )
                    for field in ("context", "why_this_matters", "recommendation"):
                        text = str(clarification.get(field) or "").strip()
                        if text:
                            payload[field] = text
                    suggested_answers = _normalize_text_items(clarification.get("suggested_answers"))
                    if suggested_answers:
                        payload["suggested_answers"] = suggested_answers
        if not str(payload.get("reason") or "").strip():
            task_payload = task_results._task_payload_by_id(state, task_id_text)
            task_label = str(task_payload.get("label") or task_id_text).strip() or task_id_text
            payload["reason"] = f"Design task '{task_label}' is waiting for clarification from its child design run."
        if child_state_path:
            payload["child_state_path"] = child_state_path
        if child_run_dir:
            payload["child_run_dir"] = child_run_dir
        questions = _normalize_questions_input(payload.get("questions"))
        if questions:
            payload["questions"] = questions
            return payload
    return None


def _pending_clarification_request_from_state(
    state: Dict[str, Any],
    pending_questions: List[str],
) -> Optional[Dict[str, Any]]:
    if not pending_questions:
        return None
    clarification = state.get("clarification")
    if not isinstance(clarification, dict):
        clarification = {}
    payload: Dict[str, Any] = {
        "kind": str(clarification.get("kind") or "general").strip().lower() or "general",
        "reason": str(clarification.get("reason") or "").strip(),
        "restart_stage": str(clarification.get("restart_stage") or "resolution").strip().lower() or "resolution",
        "questions": pending_questions,
    }
    details = [item for item in clarification.get("question_details") or []
               if isinstance(item, dict) and item.get("question") in pending_questions]
    if details:
        payload["question_details"] = deepcopy(details)
    for field in ("context", "why_this_matters", "recommendation"):
        text = str(clarification.get(field) or "").strip()
        if text:
            payload[field] = text
    suggested_answers = _normalize_text_items(clarification.get("suggested_answers"))
    if suggested_answers:
        payload["suggested_answers"] = suggested_answers
    if payload["kind"] == "isoform_transcript_confirmation" and clarification.get("transcript_choices"):
        payload["transcript_choices"] = deepcopy(clarification["transcript_choices"])
    return payload


def _update_goal_intake_clarification_from_payload(
    clarification: Dict[str, Any],
    final_payload: Dict[str, Any],
    intake_questions: List[str],
) -> Dict[str, Any]:
    clarification["kind"] = str(final_payload.get("kind") or final_payload.get("clarification_kind") or "goal_intake").strip().lower() or "goal_intake"
    clarification["reason"] = (
        str(final_payload.get("reason") or clarification.get("reason") or "").strip()
        or "Goal intake returned clarification questions that require user input."
    )
    clarification["restart_stage"] = (
        str(final_payload.get("restart_stage") or clarification.get("restart_stage") or "intake").strip().lower()
        or "intake"
    )
    clarification["requested_at"] = run_state._timestamp()
    clarification["questions_count"] = len(intake_questions)
    clarification.pop("question_details", None)
    details = [item for item in final_payload.get("question_details") or []
               if isinstance(item, dict) and item.get("question") in intake_questions]
    if details:
        clarification["question_details"] = deepcopy(details)
    requirements = [
        deepcopy(item)
        for item in final_payload.get("clarification_requirements", [])
        if isinstance(item, dict)
        and str(item.get("missing_field") or "").strip()
        and str(item.get("question") or "").strip()
        and str(item.get("reason") or "").strip()
    ]
    if requirements:
        existing_requirements = [
            deepcopy(item)
            for item in clarification.get("requirement_history", [])
            if isinstance(item, dict)
        ]
        for requirement in requirements:
            if requirement not in existing_requirements:
                existing_requirements.append(requirement)
        clarification["requirement_history"] = existing_requirements
        clarification["missing_fields"] = list(
            dict.fromkeys(
                str(item.get("missing_field") or "").strip()
                for item in existing_requirements
                if str(item.get("missing_field") or "").strip()
            )
        )
    for field in ("context", "why_this_matters", "recommendation"):
        text = str(final_payload.get(field) or "").strip()
        if text:
            clarification[field] = text
        else:
            clarification.pop(field, None)
    suggested_answers = _normalize_text_items(final_payload.get("suggested_answers"))
    if suggested_answers:
        clarification["suggested_answers"] = suggested_answers
    else:
        clarification.pop("suggested_answers", None)
    return clarification


def _clarification_request_allowed_for_state(
    state: Dict[str, Any],
    planning: Optional[Dict[str, Any]] = None,
    direct_questions: Optional[List[str]] = None,
) -> bool:
    active_runner = state.get("active_runner") if isinstance(state.get("active_runner"), dict) else {}
    active_tool = str(active_runner.get("tool") or "").strip()
    if (
        isinstance(direct_questions, list)
        and any(str(item).strip() for item in direct_questions)
        and active_tool
        and active_tool != "request_clarification"
        and _is_execution_tool_name(active_tool)
    ):
        return True
    planning_payload = planning if isinstance(planning, dict) else action_plan._derive_next_actions(state)
    if not isinstance(planning_payload, dict):
        return False
    allowed_next_tools = planning_payload.get("allowed_next_tools")
    if isinstance(allowed_next_tools, list) and "request_clarification" not in allowed_next_tools:
        return False
    clarification_request = planning_payload.get("clarification_request")
    pending_questions = planning_payload.get("pending_questions")
    return bool(
        isinstance(clarification_request, dict)
        or (isinstance(pending_questions, list) and any(str(item).strip() for item in pending_questions))
    )
