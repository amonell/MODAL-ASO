"""Resolve cross-species declarations, approvals and preflight records."""

import json
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

from . import (
    checkpoints as checkpoint_store, contracts as request_contracts, goal_validation as goal_checks,
    jobs as design_jobs, programs as program_rules, recommendations as panel_review,
    report_payload as report_builder, runtime as runtime_services, stage as stage_control,
    state as run_state, workbench as workbench_agents,
)
from .runtime import _coerce_bool, _coerce_positive_int
from aso_agents.species_config import normalize_requested_species
from aso_agents.transcript_chooser_agent import lookup_gene_by_id


def _cross_species_required(
    task_context: Optional[Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]],
) -> bool:
    explicit_optional = any(
        request_contracts._request_contract_cross_species_optional(source)
        for source in (task_context, structured_goal)
        if isinstance(source, dict)
    )
    if len(panel_review._requested_species_from_contexts(task_context, structured_goal)) > 1 and not explicit_optional:
        return True
    for source in (task_context, structured_goal):
        if not isinstance(source, dict):
            continue
        constraints = source.get("constraints") if isinstance(source.get("constraints"), dict) else {}
        for container in (source, constraints):
            for field in (
                "cross_species_requirement",
                "cross_species_conservation",
                "cross_species_exact_match",
            ):
                value = container.get(field)
                if value in (None, "", [], {}):
                    continue
                if isinstance(value, dict):
                    if request_contracts._request_contract_cross_species_optional({field: value}):
                        continue
                return True
        filters = source.get("filters") if isinstance(source.get("filters"), list) else []
        if any(
            isinstance(filter_entry, dict)
            and str(filter_entry.get("kind") or "").strip().lower().startswith("cross_species")
            and _coerce_bool(filter_entry.get("retain_only_passing")) is not False
            for filter_entry in filters
        ):
            return True
    return False


def _ortholog_gene_id_base(value: Any) -> str:
    return str(value or "").split(".", 1)[0].strip()


def _ortholog_symbol_key(value: Any) -> str:
    return "".join(ch for ch in str(value or "").strip().lower() if ch.isalnum())


def _ortholog_float(value: Any) -> Optional[float]:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except Exception:
        return None


def _normalize_cross_species_ortholog_candidates(raw: Any) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return candidates
    seen: Set[str] = set()
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        gene_id = _ortholog_gene_id_base(item.get("gene_id") or item.get("target_gene_id"))
        if not gene_id or gene_id in seen:
            continue
        seen.add(gene_id)
        candidate = {
            "rank": item.get("rank") or idx,
            "species": item.get("species") or item.get("target_species"),
            "ensembl_species": item.get("ensembl_species"),
            "gene_id": gene_id,
            "gene_symbol": item.get("gene_symbol") or item.get("target_gene_symbol") or gene_id,
            "description": item.get("description"),
            "homology_type": item.get("homology_type"),
            "percent_identity": item.get("percent_identity"),
            "source_percent_identity": item.get("source_percent_identity"),
            "source_gene_id": item.get("source_gene_id"),
            "source_gene_symbol": item.get("source_gene_symbol"),
            "target_protein_id": item.get("target_protein_id"),
            "source_protein_id": item.get("source_protein_id"),
            "resolution_source": item.get("resolution_source") or "ensembl_homology",
        }
        candidates.append({key: value for key, value in candidate.items() if value not in (None, "", [])})
    return sorted(
        candidates,
        key=lambda item: (
            _coerce_positive_int(item.get("rank")) or 10**9,
            -(_ortholog_float(item.get("percent_identity")) or 0.0),
            str(item.get("gene_id") or ""),
        ),
    )


def _cross_species_ambiguous_ortholog_targets(targets: Any) -> List[Dict[str, Any]]:
    if not isinstance(targets, dict):
        return []
    ambiguous: List[Dict[str, Any]] = []
    for species_key, target in targets.items():
        if not isinstance(target, dict):
            continue
        if str(target.get("status") or "").strip().lower() != "ambiguous":
            continue
        candidates = _normalize_cross_species_ortholog_candidates(
            target.get("ortholog_candidates") or target.get("candidates")
        )
        ambiguous.append(
            {
                "species": str(species_key),
                "source_gene_id": target.get("source_gene_id"),
                "source_gene_symbol": target.get("source_gene_symbol"),
                "selected_candidate": deepcopy(target.get("selected_candidate") or {}),
                "candidates": candidates,
                "ambiguity_reasons": [
                    str(item).strip()
                    for item in target.get("ambiguity_reasons") or []
                    if str(item).strip()
                ],
            }
        )
    return ambiguous


def _ortholog_candidate_option(candidate: Dict[str, Any]) -> str:
    symbol = str(candidate.get("gene_symbol") or candidate.get("gene_id") or "candidate").strip()
    gene_id = _ortholog_gene_id_base(candidate.get("gene_id"))
    bits = [f"Use {symbol}"]
    if gene_id and gene_id != symbol:
        bits.append(gene_id)
    homology_type = str(candidate.get("homology_type") or "").strip()
    if homology_type:
        bits.append(homology_type)
    identity = _ortholog_float(candidate.get("percent_identity"))
    if identity is not None:
        bits.append(f"{identity:.1f}% identity")
    return bits[0] + (" (" + "; ".join(bits[1:]) + ")" if len(bits) > 1 else "")


def _cross_species_ortholog_clarification_payload(
    structured_goal: Dict[str, Any],
    ambiguous_targets: List[Dict[str, Any]],
) -> Dict[str, Any]:
    gene_symbol = str(structured_goal.get("gene_symbol") or "the source gene").strip()
    questions: List[str] = []
    suggested_answers: List[str] = []
    for target in ambiguous_targets:
        species_key = str(target.get("species") or "requested species").strip()
        source_symbol = str(target.get("source_gene_symbol") or gene_symbol).strip()
        candidates = _normalize_cross_species_ortholog_candidates(target.get("candidates"))
        shown = candidates[:8]
        option_text = "; ".join(_ortholog_candidate_option(candidate) for candidate in shown)
        if len(candidates) > len(shown):
            option_text += f"; and {len(candidates) - len(shown)} more candidate(s)"
        if not option_text:
            option_text = "provide the exact Ensembl gene ID to use, or say stop this target"
        question = (
            f"Cross-species ASO design for {source_symbol} has ambiguous orthology in {species_key}. "
            f"Which {species_key} gene should satisfy the exact target-sequence match requirement? "
            f"Options: {option_text}; provide another Ensembl gene ID; or say stop this target."
        )
        questions.append(question)
        for candidate in shown[:3]:
            suggested_answers.append(_ortholog_candidate_option(candidate))
        suggested_answers.append(f"Stop this target; no acceptable {species_key} ortholog")
    suggested_answers = list(dict.fromkeys(item for item in suggested_answers if item))
    return {
        "questions": questions,
        "reason": "cross_species_ortholog_selection_required",
        "kind": "cross_species_ortholog_selection",
        "restart_stage": "region_assembly",
        "context": "Cross-species ASO design requires a user-confirmed ortholog when Ensembl homology is non-one-to-one, low-confidence, or otherwise ambiguous.",
        "why_this_matters": "A silent auto-choice can make the mouse-human exact-match filter test the wrong mouse gene.",
        "recommendation": "Select the ortholog you want treated as the mouse target, or stop only this target if none is acceptable.",
        "suggested_answers": suggested_answers,
    }


def _ensembl_gene_ids_from_text(text: str) -> List[str]:
    seen: Set[str] = set()
    ids: List[str] = []
    for match in re.finditer(r"\bENS[A-Z]*G\d+(?:\.\d+)?\b", str(text or ""), flags=re.IGNORECASE):
        gene_id = _ortholog_gene_id_base(match.group(0)).upper()
        if gene_id and gene_id not in seen:
            seen.add(gene_id)
            ids.append(gene_id)
    return ids


def _deterministic_cross_species_ortholog_answer(
    answer_text: str,
    question_text: str,
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    text = str(answer_text or "").strip()
    answer_lower = str(answer_text or "").strip().lower()
    if answer_lower:
        skip_phrases = (
            "stop this target",
            "skip this target",
            "no acceptable",
            "none acceptable",
            "no ortholog",
            "do not use",
        )
        if any(phrase in answer_lower for phrase in skip_phrases) or answer_lower in {"stop", "skip", "none"}:
            return {"decision": "skip", "reason": "user_declined_ortholog_candidates"}
    candidate_by_id = {
        _ortholog_gene_id_base(candidate.get("gene_id")).upper(): candidate
        for candidate in candidates
        if _ortholog_gene_id_base(candidate.get("gene_id"))
    }
    for gene_id in _ensembl_gene_ids_from_text(text):
        if gene_id in candidate_by_id:
            return {"decision": "select", "gene_id": gene_id, "candidate": deepcopy(candidate_by_id[gene_id])}
        return {"decision": "select", "gene_id": gene_id, "candidate": {"gene_id": gene_id}}
    answer_key = _ortholog_symbol_key(answer_text)
    matched_by_symbol: List[Dict[str, Any]] = []
    if answer_key:
        for candidate in candidates:
            symbol_key = _ortholog_symbol_key(candidate.get("gene_symbol"))
            if symbol_key and symbol_key in answer_key:
                matched_by_symbol.append(candidate)
    unique_matches: Dict[str, Dict[str, Any]] = {
        _ortholog_gene_id_base(candidate.get("gene_id")).upper(): candidate
        for candidate in matched_by_symbol
        if _ortholog_gene_id_base(candidate.get("gene_id"))
    }
    if len(unique_matches) == 1:
        gene_id, candidate = next(iter(unique_matches.items()))
        return {"decision": "select", "gene_id": gene_id, "candidate": deepcopy(candidate)}
    if answer_lower in {"yes", "y", "default", "recommended", "ok", "okay", "accept"} and len(candidates) == 1:
        candidate = candidates[0]
        return {
            "decision": "select",
            "gene_id": _ortholog_gene_id_base(candidate.get("gene_id")).upper(),
            "candidate": deepcopy(candidate),
        }
    for candidate in candidates:
        rank = _coerce_positive_int(candidate.get("rank"))
        if rank is None:
            continue
        if f"option {rank}" in answer_lower or f"rank {rank}" in answer_lower or f"candidate {rank}" in answer_lower:
            return {
                "decision": "select",
                "gene_id": _ortholog_gene_id_base(candidate.get("gene_id")).upper(),
                "candidate": deepcopy(candidate),
            }
    return {"decision": "clarify", "reason": "answer_did_not_match_one_ortholog"}


def _interpret_cross_species_ortholog_answer(
    *,
    question: str,
    answer: str,
    pending_item: Dict[str, Any],
) -> Dict[str, Any]:
    candidates = _normalize_cross_species_ortholog_candidates(pending_item.get("candidates"))
    deterministic = _deterministic_cross_species_ortholog_answer(answer, question, candidates)
    if deterministic.get("decision") != "clarify":
        return deterministic
    payload = {
        "question": str(question or "").strip(),
        "answer": str(answer or "").strip(),
        "species": pending_item.get("species"),
        "source_gene_symbol": pending_item.get("source_gene_symbol"),
        "candidates": candidates,
    }
    try:
        parsed = workbench_agents._run_cross_species_ortholog_selection_sync(payload)
    except Exception:
        parsed = {}
    decision = str(parsed.get("decision") or "").strip().lower()
    if decision == "skip":
        return {"decision": "skip", "reason": str(parsed.get("reason") or "user_declined_ortholog_candidates")}
    if decision == "select":
        selected_id = _ortholog_gene_id_base(parsed.get("gene_id")).upper()
        if selected_id:
            candidate_by_id = {
                _ortholog_gene_id_base(candidate.get("gene_id")).upper(): candidate
                for candidate in candidates
                if _ortholog_gene_id_base(candidate.get("gene_id"))
            }
            return {
                "decision": "select",
                "gene_id": selected_id,
                "candidate": deepcopy(candidate_by_id.get(selected_id) or {"gene_id": selected_id}),
            }
    return {"decision": "clarify", "reason": str(parsed.get("reason") or deterministic.get("reason") or "answer_did_not_match_one_ortholog")}


def _cross_species_pending_items_from_goal(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> List[Dict[str, Any]]:
    for source in (structured_goal, final_payload):
        pending = source.get("pending_cross_species_ortholog_confirmations") if isinstance(source, dict) else None
        if isinstance(pending, list) and pending:
            return [
                item for item in pending
                if isinstance(item, dict) and str(item.get("species") or "").strip()
            ]
    targets = (
        structured_goal.get("cross_species_targets")
        if isinstance(structured_goal.get("cross_species_targets"), dict)
        else final_payload.get("cross_species_targets")
        if isinstance(final_payload.get("cross_species_targets"), dict)
        else {}
    )
    return _cross_species_ambiguous_ortholog_targets(targets)


def _ortholog_target_from_selected_candidate(
    pending_item: Dict[str, Any],
    parsed: Dict[str, Any],
    answer_text: str,
) -> Dict[str, Any]:
    candidate = parsed.get("candidate") if isinstance(parsed.get("candidate"), dict) else {}
    gene_id = _ortholog_gene_id_base(parsed.get("gene_id") or candidate.get("gene_id"))
    expected_species = normalize_requested_species(pending_item.get("species"))
    pending_candidates = _normalize_cross_species_ortholog_candidates(pending_item.get("candidates"))
    candidate_ids = {
        _ortholog_gene_id_base(item.get("gene_id")).upper()
        for item in pending_candidates
        if _ortholog_gene_id_base(item.get("gene_id"))
    }
    known_candidate = bool(gene_id) and gene_id.upper() in candidate_ids
    candidate_species = normalize_requested_species(candidate.get("species")) if candidate.get("species") else ""
    if known_candidate and candidate_species and expected_species and candidate_species != expected_species:
        return {
            "status": "error",
            "error": "selected_ortholog_species_mismatch",
            "gene_id": gene_id,
            "expected_species": expected_species,
            "observed_species": candidate_species,
        }
    gene_symbol = str(candidate.get("gene_symbol") or "").strip()
    description = candidate.get("description")
    if gene_id and (not known_candidate or not gene_symbol or gene_symbol == gene_id):
        try:
            metadata = lookup_gene_by_id(gene_id)
        except Exception as exc:
            metadata = {"error": str(exc)}
        if isinstance(metadata, dict) and metadata.get("error") and not known_candidate:
            return {
                "status": "error",
                "error": f"selected_ortholog_metadata_unavailable:{metadata.get('error')}",
                "gene_id": gene_id,
                "expected_species": expected_species,
            }
        if isinstance(metadata, dict) and not metadata.get("error"):
            observed_species = normalize_requested_species(metadata.get("species")) if metadata.get("species") else ""
            if observed_species and expected_species and observed_species != expected_species:
                return {
                    "status": "error",
                    "error": "selected_ortholog_species_mismatch",
                    "gene_id": gene_id,
                    "expected_species": expected_species,
                    "observed_species": observed_species,
                }
            gene_symbol = str(metadata.get("display_name") or gene_symbol or gene_id).strip()
            description = description or metadata.get("description")
    payload = {
        "status": "resolved",
        "species": pending_item.get("species"),
        "source_gene_id": pending_item.get("source_gene_id"),
        "source_gene_symbol": pending_item.get("source_gene_symbol"),
        "gene_id": gene_id,
        "gene_symbol": gene_symbol or gene_id,
        "description": description,
        "homology_type": candidate.get("homology_type"),
        "percent_identity": candidate.get("percent_identity"),
        "source_percent_identity": candidate.get("source_percent_identity"),
        "resolution_source": "user_clarification",
        "user_confirmed": True,
        "selected_from_ambiguous_candidates": bool(candidate),
        "clarification_answer": str(answer_text or "").strip()[:1000],
    }
    return {key: value for key, value in payload.items() if value not in (None, "", [])}


def _apply_cross_species_ortholog_clarification_to_goal(
    state: Dict[str, Any],
    answers: List[Dict[str, Any]],
) -> int:
    from . import tiling as tiling_tools
    clarification = state.get("clarification") if isinstance(state.get("clarification"), dict) else {}
    if str(clarification.get("kind") or "").strip().lower() != "cross_species_ortholog_selection":
        return 0
    run_dir = str(state.get("run_dir") or "").strip()
    if not run_dir:
        return 0
    try:
        context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    except Exception:
        return 0
    payload = context.get("payload") if isinstance(context.get("payload"), dict) else {}
    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    final_payload = context.get("final_payload") if isinstance(context.get("final_payload"), dict) else {}
    if not structured_goal:
        return 0
    pending_items = _cross_species_pending_items_from_goal(structured_goal, final_payload)
    if not pending_items:
        return 0
    answer_records = [item for item in answers if isinstance(item, dict)]
    combined_answer = "\n".join(str(item.get("answer") or "").strip() for item in answer_records if str(item.get("answer") or "").strip())
    targets = (
        deepcopy(structured_goal.get("cross_species_targets"))
        if isinstance(structured_goal.get("cross_species_targets"), dict)
        else {}
    )
    applied = 0
    remaining: List[Dict[str, Any]] = []
    applied_records: List[Dict[str, Any]] = []
    for idx, pending_item in enumerate(pending_items):
        question = ""
        answer = ""
        if idx < len(answer_records):
            question = str(answer_records[idx].get("question") or "").strip()
            answer = str(answer_records[idx].get("answer") or "").strip()
        if not answer:
            answer = combined_answer
        parsed = _interpret_cross_species_ortholog_answer(
            question=question,
            answer=answer,
            pending_item=pending_item,
        )
        decision = str(parsed.get("decision") or "").strip().lower()
        species_key = str(pending_item.get("species") or "").strip()
        if decision == "select":
            target = _ortholog_target_from_selected_candidate(pending_item, parsed, answer)
            if str(target.get("status") or "").strip().lower() == "error":
                remaining.append({**pending_item, "last_error": str(target.get("error") or "selected_ortholog_invalid")})
                continue
            if not target.get("gene_id"):
                remaining.append({**pending_item, "last_error": "selected_ortholog_gene_id_missing"})
                continue
            targets[species_key] = target
            applied_records.append({"species": species_key, "decision": "select", "target": deepcopy(target)})
            applied += 1
        elif decision == "skip":
            target = {
                "status": "no_ortholog",
                "species": species_key,
                "source_gene_id": pending_item.get("source_gene_id"),
                "source_gene_symbol": pending_item.get("source_gene_symbol"),
                "resolution_source": "user_clarification",
                "user_declined": True,
                "reason": str(parsed.get("reason") or "user_declined_ortholog_candidates"),
                "clarification_answer": str(answer or "").strip()[:1000],
            }
            targets[species_key] = {key: value for key, value in target.items() if value not in (None, "", [])}
            applied_records.append({"species": species_key, "decision": "skip", "target": deepcopy(targets[species_key])})
            applied += 1
        else:
            remaining.append({**pending_item, "last_error": str(parsed.get("reason") or "answer_did_not_match_one_ortholog")})
    if not applied:
        return 0
    structured_goal["cross_species_targets"] = deepcopy(targets)
    final_payload["cross_species_targets"] = deepcopy(targets)
    if remaining:
        structured_goal["pending_cross_species_ortholog_confirmations"] = deepcopy(remaining)
        final_payload["pending_cross_species_ortholog_confirmations"] = deepcopy(remaining)
    else:
        structured_goal.pop("pending_cross_species_ortholog_confirmations", None)
        final_payload.pop("pending_cross_species_ortholog_confirmations", None)
    preflight = {
        "status": "user_resolved_ortholog_selection",
        "targets": deepcopy(targets),
        "applied_cross_species_ortholog_confirmations": applied_records,
    }
    structured_goal["cross_species_preflight"] = deepcopy(preflight)
    final_payload["cross_species_preflight"] = deepcopy(preflight)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    clarification["applied_cross_species_ortholog_confirmations"] = applied_records
    return applied


def _preflight_request_design_genes(
    request_envelope: Dict[str, Any],
    *,
    lookup_gene_id_fn: Any = None,
    lookup_gene_by_id_fn: Any = None,
) -> Dict[str, Any]:
    """Resolve LLM-structured design genes before any child design task starts."""
    envelope = deepcopy(request_envelope) if isinstance(request_envelope, dict) else {}
    tasks = envelope.get("tasks") if isinstance(envelope.get("tasks"), list) else []
    design_tasks = [
        task
        for task in tasks
        if isinstance(task, dict) and str(task.get("task_type") or "").strip().lower() == "design_new_asos"
    ]
    if len(design_tasks) <= 1:
        return {
            "status": "complete",
            "request_envelope": envelope,
            "blocked_tasks": [],
            "service_errors": [],
            "skipped": "single_design_task_resolved_downstream",
        }
    if lookup_gene_id_fn is None or lookup_gene_by_id_fn is None:
        runtime = runtime_services._goal_runtime_module()
        lookup_gene_id_fn = lookup_gene_id_fn or getattr(runtime, "lookup_gene_id", None)
        lookup_gene_by_id_fn = lookup_gene_by_id_fn or getattr(runtime, "lookup_gene_by_id", None)
    if not callable(lookup_gene_id_fn) or not callable(lookup_gene_by_id_fn):
        return {
            "status": "unavailable",
            "request_envelope": envelope,
            "service_errors": [{"error": "gene_lookup_function_missing"}],
        }

    existing_blocked = envelope.get("blocked_tasks") if isinstance(envelope.get("blocked_tasks"), list) else []
    blocked_by_id = {
        str(item.get("task_id") or "").strip(): deepcopy(item)
        for item in existing_blocked
        if isinstance(item, dict) and str(item.get("task_id") or "").strip()
    }
    resolved_tasks: List[Dict[str, Any]] = []
    service_errors: List[Dict[str, Any]] = []

    for raw_task in tasks:
        if not isinstance(raw_task, dict):
            continue
        task = deepcopy(raw_task)
        task_id = str(task.get("task_id") or "").strip()
        if str(task.get("task_type") or "").strip().lower() != "design_new_asos":
            resolved_tasks.append(task)
            continue
        if task_id in blocked_by_id:
            resolved_tasks.append(task)
            continue

        context = goal_checks._task_context_from_request_envelope(envelope, task)
        structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
        gene_symbol = str(context.get("gene_symbol") or structured_goal.get("gene_symbol") or "").strip()
        gene_id = str(context.get("gene_id") or structured_goal.get("gene_id") or "").strip()
        species = (panel_review._requested_species_from_contexts(context, structured_goal) or ["human"])[0]
        lookup_payload: Dict[str, Any] = {}
        try:
            if gene_id:
                result = lookup_gene_by_id_fn(gene_id)
            elif gene_symbol:
                result = lookup_gene_id_fn(gene_symbol, species=species)
            else:
                result = {"status": "not_found", "error": "gene_identifier_missing"}
            lookup_payload = result if isinstance(result, dict) else {}
        except Exception as exc:
            service_errors.append(
                {
                    "task_id": task_id,
                    "gene_symbol": gene_symbol or None,
                    "gene_id": gene_id or None,
                    "species": species,
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
            resolved_tasks.append(task)
            continue

        resolved_gene_id = str(lookup_payload.get("gene_id") or "").strip()
        if lookup_payload.get("error") or not resolved_gene_id:
            requested_identifier = gene_symbol or gene_id or "the requested gene"
            blocked_by_id[task_id] = {
                "task_id": task_id,
                "missing_fields": ["resolvable_gene_identifier"],
                "questions": [
                    f"I could not resolve {requested_identifier!r} as a {species} Ensembl gene. "
                    "Which exact gene symbol or Ensembl gene ID should I use?"
                ],
                "reason": (
                    "An exact, resolvable gene identifier is required before this design task can start."
                ),
            }
            resolved_tasks.append(task)
            continue

        task_context = task.get("context") if isinstance(task.get("context"), dict) else {}
        task_context = deepcopy(task_context)
        task_context["gene_id"] = resolved_gene_id
        resolved_symbol = str(lookup_payload.get("display_name") or lookup_payload.get("gene_symbol") or gene_symbol).strip()
        if resolved_symbol:
            task_context.setdefault("gene_symbol", resolved_symbol)
        task_context["gene_resolution"] = {
            "status": "resolved",
            "gene_id": resolved_gene_id,
            "gene_symbol_input": gene_symbol or None,
            "gene_symbol_resolved": resolved_symbol or None,
            "species": species,
            "method": "parent_design_preflight",
        }
        task["context"] = task_context
        resolved_tasks.append(task)

    envelope["tasks"] = resolved_tasks
    envelope["blocked_tasks"] = list(blocked_by_id.values())
    if not envelope["blocked_tasks"]:
        envelope.pop("blocked_tasks", None)
    return {
        "status": "unavailable" if service_errors else "blocked" if blocked_by_id else "complete",
        "request_envelope": envelope,
        "blocked_tasks": list(blocked_by_id.values()),
        "service_errors": service_errors,
    }


def _row_cross_species_pass(row: Dict[str, Any]) -> Optional[bool]:
    for key in (
        "cross_species_pass",
        "Cross_species_pass",
        "cross_species_exact_match",
        "Cross_species_exact_match",
        "human_mouse_exact_match",
        "Human_mouse_exact_match",
    ):
        if key not in row:
            continue
        return _coerce_bool(row.get(key))
    return None


def _route_candidate_count(run_dir: str, final_payload: Dict[str, Any]) -> Optional[int]:
    routing = final_payload.get("strategy_routing") if isinstance(final_payload.get("strategy_routing"), dict) else {}
    goals = routing.get("goals") if isinstance(routing.get("goals"), list) else None
    if goals is None:
        summary_path = run_state._run_path(run_dir, "strategy_router_summary.json")
        if summary_path.exists():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                payload = {}
            if isinstance(payload, dict):
                goals = payload.get("goals") if isinstance(payload.get("goals"), list) else None
    if goals is None:
        return None
    total = 0
    saw_count = False
    for goal in goals:
        if not isinstance(goal, dict):
            continue
        try:
            total += int(goal.get("count") or 0)
            saw_count = True
        except Exception:
            continue
    return total if saw_count else None


def _design_no_candidate_reason(final_payload: Dict[str, Any]) -> str:
    reasons: List[str] = []
    branch_outcomes = final_payload.get("branch_outcomes") if isinstance(final_payload.get("branch_outcomes"), dict) else {}
    for modality in ("gapmer", "steric"):
        outcome = branch_outcomes.get(modality) if isinstance(branch_outcomes.get(modality), dict) else {}
        status = str(outcome.get("status") or "").strip()
        reason = str(outcome.get("reason") or "").strip()
        if status.startswith("no_candidates") or reason:
            reasons.append(reason or f"{modality} branch reported {status}.")
    for modality in ("gapmer", "steric"):
        jobs = design_jobs._get_design_jobs(final_payload, modality)
        if not jobs:
            continue
        skipped = report_builder._summarize_skipped_design_jobs(jobs, modality)
        if skipped:
            reasons.append(skipped)
        if all(not design_jobs._normalize_region_rows(job.get("region_rows")) for job in jobs if isinstance(job, dict)):
            reasons.append(f"All {modality} design jobs had zero targetable regions.")
    if reasons:
        deduped: List[str] = []
        for reason in reasons:
            if reason and reason not in deduped:
                deduped.append(reason)
        return " ".join(deduped)
    return "No generated candidate rows were found in final design artifacts."


def _requested_design_modalities(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    child_run_dir: str,
) -> List[str]:
    modalities: Set[str] = set()
    for program in program_rules._design_programs(structured_goal):
        modality = program_rules._program_modality(program)
        if modality:
            modalities.add(modality)
    if design_jobs._get_design_jobs(final_payload, "gapmer"):
        modalities.add("gapmer")
    if design_jobs._get_design_jobs(final_payload, "steric"):
        modalities.add("steric")
    intent = str(structured_goal.get("intent") or "").strip().lower()
    if intent == "splice_modulation":
        modalities.add("steric")
        modalities.add("splice_mod")
    if intent == "binding":
        modalities.add("steric")
    if intent == "knockdown" and not modalities:
        modalities.add("gapmer")
    try:
        if child_run_dir and (stage_control._resolve_run_splice_eval(child_run_dir) or stage_control._resolve_run_splice_router(child_run_dir)):
            modalities.add("splice_mod")
    except Exception:
        pass
    return sorted(modalities)
