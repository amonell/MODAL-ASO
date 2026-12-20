"""Rank eligible routes and retain the reasons for each decision."""

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    design_goals as goal_preparation, programs as program_rules, route_exports as route_files,
    route_sites as routing_sites, runtime as runtime_services, state as run_state,
)
from .runtime import _coerce_exon_label_int
from aso_agents.route_measurements import directional_evidence, measured_fields, review_note
from aso_agents.route_request import ranker_context, response_evidence, response_summary
from aso_agents.splice_strategy_router_agent import rank_route_candidates_with_llm, ROUTE_RANKER_MODEL


def _routing_target_entries(
    structured_goal: Dict[str, Any],
    *,
    scored_path: str = "",
    measurement_coverage=None,
) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    runtime = runtime_services._goal_runtime_module()
    if isinstance(scored_path, str) and scored_path.strip():
        try:
            rows = run_state._read_json(Path(scored_path)).get("rows") or []
        except (OSError, ValueError):
            return []
        observed = routing_sites._routing_measurements(rows, measurement_coverage)
        observed_entries = routing_sites._observed_routing_targets(
            structured_goal=structured_goal, observed=observed, row_count=len(rows), runtime=runtime)
        if observed_entries:
            prioritized = routing_sites._objective_relevant_routing_entries(structured_goal, observed_entries, runtime)
            if prioritized:
                return prioritized
            if routing_sites._routing_anchor_source_entries(structured_goal):
                return []
            return observed_entries
        fallback_entries = routing_sites._explicit_splice_objective_fallback_routing_entries(structured_goal, runtime, observed, len(rows))
        if fallback_entries:
            return fallback_entries
        return []
    return routing_sites._routing_catalog_entries(structured_goal)


def _routing_llm_excerpt(value: Any, limit: int = 1800) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _routing_goal_labels(labels: Any) -> List[str]:
    items = labels if isinstance(labels, list) else []
    normalized: List[str] = []
    for item in items:
        label = str(item or "").strip()
        if label and label not in normalized:
            normalized.append(label)
    return normalized


def _route_isoform_key(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _route_isoform_objective_direction_map(structured_goal: Dict[str, Any]) -> Dict[str, str]:
    if not isinstance(structured_goal, dict):
        return {}
    objective_map: Dict[str, str] = {}
    for objective in routing_sites._splice_plan_objectives_from_goal(structured_goal):
        if not isinstance(objective, dict):
            continue
        direction = str(objective.get("desired_abundance") or "").strip().lower()
        if direction not in {"increase", "decrease"}:
            continue
        for key in (
            objective.get("isoform_label"),
            objective.get("label"),
            objective.get("transcript_id"),
            objective.get("transcript"),
        ):
            normalized = _route_isoform_key(key)
            if normalized:
                objective_map[normalized] = direction
    for label in _routing_goal_labels(structured_goal.get("increase_isoforms")):
        objective_map[_route_isoform_key(label)] = "increase"
    for label in _routing_goal_labels(structured_goal.get("decrease_isoforms")):
        objective_map[_route_isoform_key(label)] = "decrease"
    return objective_map


def _route_goal_splice_effect(structured_goal: Dict[str, Any]) -> str:
    if not isinstance(structured_goal, dict):
        return ""
    for key in ("desired_effect", "desired_splice_effect", "desired_delta", "direction", "objective_type", "objective"):
        effect = goal_preparation._normalized_splice_effect(structured_goal.get(key))
        if effect:
            return effect

    containers: List[Any] = []
    for key in (
        "splice_isoform_objectives",
        "isoform_objectives",
        "isoform_modulation_objectives",
        "evaluation_targets",
        "exon_targets",
        "objectives",
        "splice_objectives",
    ):
        value = structured_goal.get(key)
        if isinstance(value, list):
            containers.extend(value)
        elif isinstance(value, dict):
            containers.append(value)
    for item in containers:
        if not isinstance(item, dict):
            continue
        for key in (
            "desired_splice_effect",
            "desired_effect",
            "desired_delta",
            "direction",
            "objective",
            "objective_kind",
            "objective_type",
            "type",
        ):
            effect = goal_preparation._normalized_splice_effect(item.get(key))
            if effect:
                return effect
    return ""


def _route_goal_exon_labels(structured_goal: Dict[str, Any]) -> Set[int]:
    labels: Set[int] = set()
    if not isinstance(structured_goal, dict):
        return labels
    sources: List[Any] = [structured_goal.get("exon_label"), structured_goal.get("exon_labels")]
    for key in ("evaluation_targets", "exon_targets", "splice_isoform_objectives", "objectives", "splice_objectives"):
        value = structured_goal.get(key)
        items = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            sources.extend([item.get("exon_label"), item.get("exon_labels")])
    for source in sources:
        values = source if isinstance(source, list) else [source]
        for value in values:
            exon_int = _coerce_exon_label_int(value)
            if exon_int is not None:
                labels.add(int(exon_int))
    return labels


def _routing_context_expected_site_direction(
    entry: Dict[str, Any],
    structured_goal: Dict[str, Any],
) -> str:
    if not isinstance(entry, dict):
        return ""
    scoped_direction = str(entry.get("decision_direction") or "").strip().lower()
    source_direction = str(entry.get("source_delta_direction") or "").strip().lower()
    if scoped_direction in {"increase", "decrease"} and source_direction != "context":
        return scoped_direction
    routing_job = (
        structured_goal.get("routing_job")
        if isinstance(structured_goal.get("routing_job"), dict)
        else {}
    )
    delta_map = _route_delta_per_isoform(entry)
    normalized_delta_map = {
        _route_isoform_key(identity): direction
        for identity, direction in delta_map.items()
        if _route_isoform_key(identity)
    }
    selection_meta = (
        routing_job.get("selection_meta")
        if isinstance(routing_job.get("selection_meta"), dict)
        else {}
    )
    for source in (routing_job, selection_meta):
        for key in ("isoform_label", "transcript_id"):
            direction = normalized_delta_map.get(_route_isoform_key(source.get(key)))
            if direction in {"increase", "decrease"}:
                return direction

    # An exact per-isoform value is narrower than the aggregate site direction.
    # Without an exact job identity, the site's typed aggregate direction remains
    # authoritative for candidate routing.
    explicit_direction = str(entry.get("delta_direction") or "").strip().lower()
    if explicit_direction in {"increase", "decrease"}:
        return explicit_direction
    requested_direction = str(routing_job.get("desired_delta") or "").strip().lower()
    if requested_direction in {"increase", "decrease"}:
        return requested_direction

    directions = {direction for direction in delta_map.values() if direction in {"increase", "decrease"}}
    if len(directions) == 1:
        return next(iter(directions))

    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    if site_kind in {"acceptor", "donor"}:
        effect = _route_goal_splice_effect(structured_goal)
        goal_exons = _route_goal_exon_labels(structured_goal)
        entry_exons = routing_sites._routing_entry_exon_indices(entry)
        hits_goal_exon = bool(goal_exons and entry_exons and (goal_exons & entry_exons))
        if hits_goal_exon:
            if effect == "inclusion":
                return "increase"
            if effect == "skipping":
                return "decrease"
    return ""


def _route_delta_per_isoform(entry: Dict[str, Any]) -> Dict[str, str]:
    if not isinstance(entry, dict):
        return {}
    if entry.get("delta_per_isoform_scope") == "desired_objectives_not_predicted_effects":
        return {}
    raw = entry.get("delta_per_isoform")
    if not isinstance(raw, dict):
        return {}
    normalized: Dict[str, str] = {}
    for isoform, direction_raw in raw.items():
        isoform_label = str(isoform or "").strip()
        direction = str(direction_raw or "").strip().lower()
        if not isoform_label or direction not in {"increase", "decrease"}:
            continue
        normalized[isoform_label] = direction
    return normalized


def _route_isoform_alignment(entry: Dict[str, Any], structured_goal: Dict[str, Any]) -> Dict[str, Any]:
    expected_site_direction = _routing_context_expected_site_direction(entry, structured_goal)
    candidate_direction = routing_sites._routing_candidate_direction(entry)
    if (
        expected_site_direction in {"increase", "decrease"}
        and candidate_direction in {"increase", "decrease"}
        and candidate_direction != expected_site_direction
    ):
        conflicts = _routing_goal_labels(entry.get("present_in")) or list(_route_delta_per_isoform(entry).keys())
        return {
            "status": "conflicting",
            "matched_isoforms": [],
            "conflicting_isoforms": conflicts,
            "expected_site_direction": expected_site_direction,
        }

    objective_map = _route_isoform_objective_direction_map(structured_goal)
    delta_map = _route_delta_per_isoform(entry)
    matches: List[str] = []
    conflicts: List[str] = []
    for isoform, direction in delta_map.items():
        expected = objective_map.get(_route_isoform_key(isoform))
        if not expected:
            continue
        if direction == expected:
            matches.append(isoform)
        else:
            conflicts.append(isoform)
    if matches and not conflicts:
        status = "aligned"
    elif conflicts:
        status = "conflicting"
    else:
        status = "unknown"
    return {
        "status": status,
        "matched_isoforms": matches,
        "conflicting_isoforms": conflicts,
    }


def _strategy_priority_route_labels(structured_goal: Dict[str, Any]) -> List[str]:
    if not isinstance(structured_goal, dict):
        return []
    strategy_analysis = (
        structured_goal.get("splice_strategy_analysis")
        if isinstance(structured_goal.get("splice_strategy_analysis"), dict)
        else {}
    )
    text = str(strategy_analysis.get("analysis") or "").strip()
    if not text:
        return []
    section = text
    match = re.search(
        r"ranked\s+steric\s+hindrance\s+targets(?P<section>.*?)(?:\n\s*##\s+|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        section = match.group("section")
    labels: List[str] = []
    seen: Set[str] = set()
    for found in re.finditer(r"\b(?:acceptor|donor)@\d+\b", section, flags=re.IGNORECASE):
        label = found.group(0).lower()
        site, position = routing_sites._routing_label_site_parts(label)
        if not site or position is None:
            continue
        canonical = f"{site}@{position}"
        if canonical not in seen:
            seen.add(canonical)
            labels.append(canonical)
    return labels


def _serialize_routing_candidate_for_llm(
    entry: Dict[str, Any],
    *,
    runtime: Any,
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    label = routing_sites._routing_candidate_label(entry, runtime)
    direction = routing_sites._routing_candidate_direction(entry)
    if not label or direction not in {"increase", "decrease"}:
        return None
    payload: Dict[str, Any] = {
        "label": label,
        "direction": direction,
        "site_kind": str(entry.get("site") or entry.get("site_kind") or "").strip().lower() or None,
        "chrom": str(entry.get("chrom") or "").strip() or None,
        "position": routing_sites._routing_entry_position(entry),
        "routing_selection_source": str(entry.get("routing_selection_source") or "").strip() or None,
        **measured_fields(entry),
        "source_delta_direction": str(entry.get("source_delta_direction") or "").strip().lower() or None,
        "net_effect_hint": str(entry.get("net_effect_hint") or "").strip().lower() or None,
        "rationale_hint": str(entry.get("rationale") or "").strip() or None,
        "uniqueness": entry.get("uniqueness"),
        "all_coding": bool(entry.get("all_coding")) if entry.get("all_coding") is not None else None,
        "covers_all_isoforms": bool(entry.get("covers_all_isoforms")) if entry.get("covers_all_isoforms") is not None else None,
        "unique_to_pathogenic": bool(entry.get("unique_to_pathogenic")),
        "unique_to_beneficial": bool(entry.get("unique_to_beneficial")),
        "shared_with_beneficial": bool(entry.get("shared_with_beneficial")),
        "conflict_between_objectives": bool(entry.get("conflict_between_objectives")),
        "beneficial_isoforms": _routing_goal_labels(entry.get("beneficial_isoforms")),
        "pathogenic_isoforms": _routing_goal_labels(entry.get("pathogenic_isoforms")),
        "present_in": _routing_goal_labels(entry.get("present_in")),
        "absent_in": _routing_goal_labels(entry.get("absent_in")),
        "terminal_donor_isoforms": _routing_goal_labels(entry.get("terminal_donor_isoforms")),
        "exon_indices": sorted(routing_sites._routing_entry_exon_indices(entry)),
    }
    delta_per_isoform = _route_delta_per_isoform(entry)
    if delta_per_isoform:
        payload["delta_per_isoform"] = delta_per_isoform
    for key in ("delta_per_isoform_scope", "isoform_abundance_objectives",
                "directional_evidence_status", "directional_evidence_note"):
        if key in entry:
            payload[key] = deepcopy(entry[key])
    alignment = _route_isoform_alignment(entry, structured_goal or {})
    if alignment.get("status") == "conflicting":
        return None
    if alignment.get("status") != "unknown":
        payload["isoform_objective_alignment"] = alignment
    from ..splice_reference_scope import scoped_splice_evidence
    payload = scoped_splice_evidence(payload, entry, structured_goal or {})
    return {key: value for key, value in payload.items() if value not in (None, "", [], {})}


def _build_route_ranker_payload(
    *,
    structured_goal: Dict[str, Any],
    routing_entries: List[Dict[str, Any]],
    runtime: Any,
) -> Dict[str, Any]:
    routing_job = structured_goal.get("routing_job") if isinstance(structured_goal.get("routing_job"), dict) else {}
    splice_site_plan = (
        structured_goal.get("routing_local_splice_site_plan")
        if isinstance(structured_goal.get("routing_local_splice_site_plan"), list)
        else structured_goal.get("splice_site_plan")
    )
    compact_splice_plan: List[Dict[str, Any]] = []
    for entry in splice_site_plan or []:
        if not isinstance(entry, dict):
            continue
        label = routing_sites._routing_candidate_label(entry, runtime)
        direction = routing_sites._routing_candidate_direction(entry)
        from ..splice_reference_scope import scoped_splice_evidence
        compact_splice_plan.append(
            scoped_splice_evidence({
                "label": label or entry.get("label"),
                "site_kind": entry.get("site") or entry.get("site_kind"),
                "direction": direction or entry.get("delta_direction"),
                "present_in": _routing_goal_labels(entry.get("present_in")),
                "absent_in": _routing_goal_labels(entry.get("absent_in")),
                "exon_indices": sorted(routing_sites._routing_entry_exon_indices(entry)),
                "delta_per_isoform": _route_delta_per_isoform(entry),
                "covers_all_isoforms": bool(entry.get("covers_all_isoforms"))
                if entry.get("covers_all_isoforms") is not None
                else None,
            }, entry, structured_goal)
        )
    compact_splice_plan = [
        {key: value for key, value in entry.items() if value not in (None, "", [], {})}
        for entry in compact_splice_plan
        if entry.get("label")
    ]
    objective_entries = []
    for objective in routing_sites._splice_plan_objectives_from_goal(structured_goal):
        if not isinstance(objective, dict):
            continue
        compact_objective = {
            "isoform_label": objective.get("isoform_label"),
            "transcript_id": objective.get("transcript_id"),
            "desired_abundance": objective.get("desired_abundance"),
            "role": objective.get("role"),
        }
        compact_objective = {
            key: value for key, value in compact_objective.items() if value not in (None, "", [], {})
        }
        if compact_objective:
            objective_entries.append(compact_objective)
    isoform_objectives = {
        "increase_isoforms": _routing_goal_labels(structured_goal.get("increase_isoforms")),
        "decrease_isoforms": _routing_goal_labels(structured_goal.get("decrease_isoforms")),
        "target_isoforms": _routing_goal_labels(structured_goal.get("target_isoforms")),
        "avoid_isoforms": _routing_goal_labels(structured_goal.get("avoid_isoforms")),
        "beneficial_isoforms": _routing_goal_labels(structured_goal.get("beneficial_isoforms")),
        "pathogenic_isoforms": _routing_goal_labels(structured_goal.get("pathogenic_isoforms")),
        "objectives": objective_entries,
    }
    strategy_analysis = (
        structured_goal.get("splice_strategy_analysis")
        if isinstance(structured_goal.get("splice_strategy_analysis"), dict)
        else {}
    )
    return {
        "gene_symbol": structured_goal.get("gene_symbol"),
        "gene_id": structured_goal.get("gene_id"),
        **ranker_context(structured_goal, routing_job),
        "intent": structured_goal.get("intent"),
        "isoform_objectives": {key: value for key, value in isoform_objectives.items() if value},
        "splice_site_plan": compact_splice_plan[:24],
        "strategy_analysis_excerpt": _routing_llm_excerpt(strategy_analysis.get("analysis")),
        "candidates": [
            candidate
            for candidate in (
                _serialize_routing_candidate_for_llm(entry, runtime=runtime, structured_goal=structured_goal)
                for entry in routing_entries
            )
            if isinstance(candidate, dict)
        ],
    }


def _aligned_contextual_rescue_ranked_routes(
    *,
    structured_goal: Dict[str, Any],
    routing_entries: List[Dict[str, Any]],
    runtime: Any,
) -> List[Dict[str, Any]]:
    rescued: List[Dict[str, Any]] = []
    for entry in routing_entries:
        if not isinstance(entry, dict):
            continue
        alignment = _route_isoform_alignment(entry, structured_goal)
        if alignment.get("status") != "aligned":
            continue
        source_delta_direction = str(
            entry.get("source_delta_direction") or entry.get("delta_direction") or ""
        ).strip().lower()
        if source_delta_direction != "context" and str(entry.get("routing_selection_source") or "") != "contextual_fallback":
            continue
        label = routing_sites._routing_candidate_label(entry, runtime)
        direction = routing_sites._routing_candidate_direction(entry)
        if not label or direction not in {"increase", "decrease"}:
            continue
        evidence = directional_evidence(entry)
        if not evidence:
            continue
        peak, support = evidence
        matched = ", ".join(str(item) for item in alignment.get("matched_isoforms") or [] if str(item).strip())
        count = "One prediction supports" if support == 1 else f"{support:,} predictions support"
        rationale = f"{count} the planned change (maximum {peak:.4g})."
        if matched:
            rationale += f" Consistent with the plan for {matched}."
        rescued.append(
            {
                "label": label,
                "direction": direction,
                "rationale": rationale[:180],
                "confidence": "medium" if bool(entry.get("covers_all_isoforms")) else "high",
                "_sort_max_delta": peak,
                "_sort_support": support,
            }
        )
    rescued.sort(key=lambda item: (-float(item.get("_sort_max_delta") or 0.0), -int(item.get("_sort_support") or 0), str(item.get("label") or "")))
    ranked: List[Dict[str, Any]] = []
    for rank, item in enumerate(rescued, start=1):
        clean_item = {key: value for key, value in item.items() if not str(key).startswith("_")}
        clean_item["rank"] = rank
        ranked.append(clean_item)
    return ranked


def _routing_job_is_explicit_user_requested(structured_goal: Dict[str, Any]) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    routing_job = structured_goal.get("routing_job")
    if not isinstance(routing_job, dict):
        return False
    policy = program_rules._normalize_steric_targeting_policy(
        routing_job.get("targeting_policy") or routing_job.get("steric_targeting_policy")
    )
    if policy == "explicit_user_region":
        return True
    label_blob = " ".join(
        str(routing_job.get(key) or "")
        for key in ("job_label", "program_id", "job_id")
    ).lower()
    return bool(
        isinstance(structured_goal.get("per_site_window_program_preseed"), dict)
        and any(token in label_blob for token in ("window", "junction", "site", "route", "acceptor", "donor"))
    )


def _explicit_user_requested_rescue_ranked_routes(
    *,
    structured_goal: Dict[str, Any],
    routing_entries: List[Dict[str, Any]],
    excluded_routes: Any,
    runtime: Any,
) -> List[Dict[str, Any]]:
    if not _routing_job_is_explicit_user_requested(structured_goal):
        return []
    routing_job = structured_goal.get("routing_job") if isinstance(structured_goal, dict) else {}
    if not isinstance(routing_job, dict):
        routing_job = {}
    requested_site_kind = str(routing_job.get("site_kind") or "").strip().lower()
    excluded_reason_by_key: Dict[Tuple[str, str], str] = {}
    if isinstance(excluded_routes, list):
        for item in excluded_routes:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "").strip()
            direction = str(item.get("direction") or "").strip().lower()
            reason = str(item.get("reason") or "").strip()
            if label and direction in {"increase", "decrease"} and reason:
                excluded_reason_by_key[(label, direction)] = reason

    rescued: List[Dict[str, Any]] = []
    for entry in routing_entries:
        if not isinstance(entry, dict):
            continue
        label = routing_sites._routing_candidate_label(entry, runtime)
        direction = routing_sites._routing_candidate_direction(entry)
        if not label or direction not in {"increase", "decrease"}:
            continue
        entry_site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
        if requested_site_kind in {"acceptor", "donor"} and entry_site_kind and entry_site_kind != requested_site_kind:
            continue
        metrics = measured_fields(entry)
        reason = metrics.get("measurement_notice") or excluded_reason_by_key.get((label, direction)) or review_note(entry)
        rescued.append(
            {
                "rank": len(rescued) + 1,
                "label": label,
                "direction": direction,
                "rationale": (
                    "Fixed target window retained for per-site audit as a low-confidence route. "
                    + reason
                )[:260],
                "confidence": "low",
                "_sort_directional": metrics.get("observed_directional_max_delta"),
                "_sort_support": metrics.get("observed_directional_support"),
                "_sort_total": metrics.get("measurement_count"),
            }
        )
    rescued.sort(
        key=lambda item: (
            -float(item.get("_sort_directional") or 0.0),
            -int(item.get("_sort_support") or 0),
            -int(item.get("_sort_total") or 0),
            str(item.get("label") or ""),
        )
    )
    ranked: List[Dict[str, Any]] = []
    for rank, item in enumerate(rescued, start=1):
        clean_item = {key: value for key, value in item.items() if not str(key).startswith("_")}
        clean_item["rank"] = rank
        ranked.append(clean_item)
    return ranked


def _explicit_objective_fallback_rescue_ranked_routes(
    *,
    routing_entries: List[Dict[str, Any]],
    runtime: Any,
) -> List[Dict[str, Any]]:
    rescued: List[Dict[str, Any]] = []
    for entry in routing_entries:
        if not isinstance(entry, dict):
            continue
        if not bool(entry.get("explicit_objective_fallback")):
            continue
        label = routing_sites._routing_candidate_label(entry, runtime)
        direction = routing_sites._routing_candidate_direction(entry)
        if not label or direction not in {"increase", "decrease"}:
            continue
        strategy_label = str(entry.get("target_strategy_label") or "").strip()
        rationale = measured_fields(entry).get("measurement_notice") or str(entry.get("ranking_rationale") or "").strip()
        if not rationale:
            rationale = f"Retained the {strategy_label or 'splice'} objective for review. {review_note(entry)}"
        rescued.append(
            {
                "rank": len(rescued) + 1,
                "label": label,
                "direction": direction,
                "rationale": rationale[:260],
                "confidence": "low",
                "_sort_strategy": int(entry.get("strategy_objective_index") or 0),
                "_sort_plan": int(entry.get("strategy_plan_index") or 0),
            }
        )
    rescued.sort(
        key=lambda item: (
            int(item.get("_sort_strategy") or 0),
            int(item.get("_sort_plan") or 0),
            str(item.get("label") or ""),
        )
    )
    ranked: List[Dict[str, Any]] = []
    for rank, item in enumerate(rescued, start=1):
        clean_item = {key: value for key, value in item.items() if not str(key).startswith("_")}
        clean_item["rank"] = rank
        ranked.append(clean_item)
    return ranked


def _omitted_objective_route_entries(
    *,
    structured_goal: Dict[str, Any],
    routing_entries: List[Dict[str, Any]],
    seen_keys: Set[Tuple[str, str]],
    excluded_routes: Any,
    runtime: Any,
) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict) or not isinstance(routing_entries, list):
        return []

    routing_job = structured_goal.get("routing_job") if isinstance(structured_goal.get("routing_job"), dict) else {}
    if not isinstance(routing_job, dict):
        routing_job = {}
    requested_site_kind = routing_sites._routing_job_requested_site_kind(routing_job)
    job_candidate_labels = routing_sites._job_candidate_site_labels(routing_job)
    explicit_user_scope = _routing_job_is_explicit_user_requested(structured_goal)
    objective_map = _route_isoform_objective_direction_map(structured_goal)
    has_mixed_isoform_objectives = {"increase", "decrease"}.issubset(set(objective_map.values()))
    if not explicit_user_scope and not has_mixed_isoform_objectives:
        return []

    excluded_reason_by_key: Dict[Tuple[str, str], str] = {}
    if isinstance(excluded_routes, list):
        for item in excluded_routes:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "").strip()
            direction = str(item.get("direction") or "").strip().lower()
            reason = str(item.get("reason") or "").strip()
            if label and direction in {"increase", "decrease"} and reason:
                excluded_reason_by_key[(label, direction)] = reason

    rescued: List[Dict[str, Any]] = []
    for entry in routing_entries:
        if not isinstance(entry, dict):
            continue
        label = routing_sites._routing_candidate_label(entry, runtime)
        direction = routing_sites._routing_candidate_direction(entry)
        if not label or direction not in {"increase", "decrease"}:
            continue
        key = (label, direction)
        if key in seen_keys:
            continue

        entry_site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
        if requested_site_kind in {"acceptor", "donor"} and entry_site_kind and entry_site_kind != requested_site_kind:
            continue

        alignment = _route_isoform_alignment(entry, structured_goal)
        explicit_candidate = explicit_user_scope or (bool(job_candidate_labels) and label in job_candidate_labels)
        objective_aligned = alignment.get("status") == "aligned"
        if not explicit_candidate and not objective_aligned:
            continue
        if has_mixed_isoform_objectives and not objective_aligned and not explicit_user_scope:
            continue

        evidence = directional_evidence(entry)
        if not evidence:
            continue
        directional, support = evidence

        annotated = dict(entry)
        matched = ", ".join(str(item) for item in alignment.get("matched_isoforms") or [] if str(item).strip())
        reason = excluded_reason_by_key.get(key)
        if reason:
            rationale = f"Retained omitted objective-relevant route for audit; LLM exclusion: {reason}"
        elif matched:
            rationale = f"Retained omitted route because it aligns with requested isoform shifts ({matched})."
        elif explicit_user_scope:
            rationale = "Retained the fixed target window for per-site audit."
        else:
            rationale = "Retained omitted route because it is in the job candidate site set for a mixed isoform objective."
        annotated["ranking_rationale"] = rationale[:260]
        annotated["ranking_confidence"] = str(annotated.get("ranking_confidence") or "low").strip().lower() or "low"
        if annotated["ranking_confidence"] not in {"high", "medium", "low"}:
            annotated["ranking_confidence"] = "low"
        annotated["routing_selection_source"] = str(
            annotated.get("routing_selection_source") or "omitted_objective_route_rescue"
        )
        annotated["_sort_directional"] = directional
        annotated["_sort_support"] = support
        rescued.append(annotated)

    rescued.sort(
        key=lambda entry: (
            -float(entry.get("_sort_directional") or 0.0),
            -int(entry.get("_sort_support") or 0),
            str(routing_sites._routing_candidate_label(entry, runtime) or ""),
            str(routing_sites._routing_candidate_direction(entry) or ""),
        )
    )
    return [
        {key: value for key, value in entry.items() if not str(key).startswith("_sort_")}
        for entry in rescued
    ]


def _rank_routing_entries_with_llm(
    *,
    structured_goal: Dict[str, Any],
    routing_entries: List[Dict[str, Any]],
    debug_dir: str,
) -> Dict[str, Any]:
    runtime = runtime_services._goal_runtime_module()
    ranking_model = runtime_services.get_provider_config().resolve_model(ROUTE_RANKER_MODEL)
    serialized_entries: List[Dict[str, Any]] = []
    entry_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for entry in routing_entries:
        serialized = _serialize_routing_candidate_for_llm(entry, runtime=runtime, structured_goal=structured_goal)
        if not isinstance(serialized, dict):
            continue
        key = (str(serialized.get("label") or "").strip(), str(serialized.get("direction") or "").strip().lower())
        if not key[0] or key[1] not in {"increase", "decrease"} or key in entry_lookup:
            continue
        serialized_entries.append(serialized)
        entry_lookup[key] = dict(entry)
    if not serialized_entries:
        return {"error": "router_llm_ranking_no_serializable_candidates"}

    payload = _build_route_ranker_payload(
        structured_goal=structured_goal,
        routing_entries=[entry_lookup[(entry["label"], entry["direction"])] for entry in serialized_entries],
        runtime=runtime,
    )
    prompt_path = ""
    output_path = ""
    if debug_dir:
        prompt_path = route_files._write_json_artifact(
            os.path.join(debug_dir, "llm_route_ranking_input.json"),
            payload,
        ) or ""
    try:
        llm_result = rank_route_candidates_with_llm(payload)
    except Exception as exc:
        return {
            "error": f"router_llm_ranking_failed: {exc}",
            "prompt_path": prompt_path,
        }
    llm_output = {key: value for key, value in llm_result.items() if not str(key).startswith("_")}
    if debug_dir:
        output_path = route_files._write_json_artifact(
            os.path.join(debug_dir, "llm_route_ranking_output.json"),
            llm_output,
        ) or ""
        responses = llm_result.get("_responses")
        if isinstance(responses, list):
            route_files._write_json_artifact(
                os.path.join(debug_dir, "llm_route_ranking_responses.json"),
                {"responses": responses},
            )

    from ..route_attribution import exclusion_reasons, record_decision
    exclusions = exclusion_reasons(llm_output.get("excluded_routes"))
    raw_ranked = llm_output.get("ranked_routes")
    model_returned_ranking = isinstance(raw_ranked, list) and bool(raw_ranked)
    review_summary = ""
    if not model_returned_ranking:
        rescued_ranked = _aligned_contextual_rescue_ranked_routes(
            structured_goal=structured_goal,
            routing_entries=[entry_lookup[(entry["label"], entry["direction"])] for entry in serialized_entries],
            runtime=runtime,
        )
        if rescued_ranked:
            raw_ranked = rescued_ranked
            review_summary = "MODAL-ASO retained additional options to check against the requested objectives."
            llm_output["contextual_rescue_applied"] = True
        else:
            rescued_ranked = _explicit_user_requested_rescue_ranked_routes(
                structured_goal=structured_goal,
                routing_entries=[entry_lookup[(entry["label"], entry["direction"])] for entry in serialized_entries],
                excluded_routes=llm_output.get("excluded_routes"),
                runtime=runtime,
            )
            if not rescued_ranked:
                rescued_ranked = _explicit_objective_fallback_rescue_ranked_routes(
                    routing_entries=[entry_lookup[(entry["label"], entry["direction"])] for entry in serialized_entries],
                    runtime=runtime,
                )
            if rescued_ranked:
                raw_ranked = rescued_ranked
                review_summary = "MODAL-ASO retained fixed target windows for review with low confidence."
                llm_output["explicit_user_requested_rescue_applied"] = True
        if not rescued_ranked:
            excluded_routes = llm_output.get("excluded_routes")
            if isinstance(excluded_routes, list) and excluded_routes:
                return {
                    "error": "router_no_directional_targets",
                    "ranking_summary": str(llm_output.get("ranking_summary") or "").strip(),
                    "excluded_routes": excluded_routes,
                    "prompt_path": prompt_path,
                    "output_path": output_path,
                }
            return {
                "error": "router_llm_ranking_invalid: ranked_routes_missing",
                "prompt_path": prompt_path,
                "output_path": output_path,
            }

    ranked_items = sorted(
        [
            (idx, item)
            for idx, item in enumerate(raw_ranked)
            if isinstance(item, dict)
        ],
        key=lambda pair: (
            int(pair[1].get("rank")) if str(pair[1].get("rank") or "").strip().isdigit() else 999999,
            pair[0],
        ),
    )
    ordered_entries: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    review_routes = []
    for _, item in ranked_items:
        label = str(item.get("label") or "").strip()
        direction = str(item.get("direction") or "").strip().lower()
        rationale = str(item.get("rationale") or "").strip()
        confidence = str(item.get("confidence") or "").strip().lower()
        key = (label, direction)
        if key in seen or key not in entry_lookup or not rationale:
            continue
        annotated = dict(entry_lookup[key])
        annotated["ranking_rationale"] = rationale
        if confidence in {"high", "medium", "low"}:
            annotated["ranking_confidence"] = confidence
        record_decision(annotated, key, ranked=model_returned_ranking, rank=item.get("rank"),
                        model=ranking_model, exclusions=exclusions)
        if not model_returned_ranking:
            review_routes.append({**item, "model_disposition": annotated["model_disposition"]})
        ordered_entries.append(annotated)
        seen.add(key)

    if not ordered_entries:
        return {
            "error": "router_llm_ranking_invalid: no_ranked_candidates_accepted",
            "prompt_path": prompt_path,
            "output_path": output_path,
        }

    omitted_rescues = _omitted_objective_route_entries(
        structured_goal=structured_goal,
        routing_entries=[entry_lookup[(entry["label"], entry["direction"])] for entry in serialized_entries],
        seen_keys=seen,
        excluded_routes=llm_output.get("excluded_routes"),
        runtime=runtime,
    )
    if omitted_rescues:
        for entry in omitted_rescues:
            label = routing_sites._routing_candidate_label(entry, runtime)
            direction = routing_sites._routing_candidate_direction(entry)
            key = (label, direction)
            if not label or direction not in {"increase", "decrease"} or key in seen:
                continue
            record_decision(entry, key, ranked=False, model=ranking_model, exclusions=exclusions)
            ordered_entries.append(entry)
            review_routes.append({
                "label": label, "direction": direction, "rationale": entry["ranking_rationale"],
                "confidence": entry["ranking_confidence"], "model_disposition": entry["model_disposition"],
            })
            seen.add(key)
        llm_output["omitted_objective_route_rescue_applied"] = True
        llm_output["omitted_objective_route_rescue_count"] = len(omitted_rescues)
    if review_routes and debug_dir:
        output_path = route_files._write_json_artifact(
            os.path.join(debug_dir, "llm_route_ranking_output.json"),
            {**llm_output, "review_routes": review_routes},
        ) or output_path

    strategy_priority = _strategy_priority_route_labels(structured_goal)
    strategy_priority_applied = False
    # The plan predates measured route evidence. Keep it as context, not a
    # silent override of the accepted model ranking and its rationale.

    for entry in ordered_entries:
        entry["ranking_option_count"] = len(serialized_entries)
        raw = str(entry.get("ranking_rationale") or "")
        entry["ranking_rationale"] = response_evidence(entry, raw)
        if entry["ranking_rationale"] != raw:
            entry["ranking_evidence_basis"] = "site_attribution_unverified"

    ranking_summary = response_summary(str(llm_output.get("ranking_summary") or "").strip() or review_summary)
    if strategy_priority_applied:
        ordered = ", ".join(strategy_priority[: min(4, len(strategy_priority))])
        ranking_summary = (
            f"Applied persisted splice-strategy target order ({ordered}) to LLM-accepted route candidates."
        )

    return {
        "ranked_entries": ordered_entries,
        "ranking_summary": ranking_summary,
        "excluded_routes": llm_output.get("excluded_routes") if isinstance(llm_output.get("excluded_routes"), list) else [],
        "ranking_model": ranking_model,
        "strategy_priority_applied": strategy_priority_applied,
        "strategy_priority_order": strategy_priority,
        "prompt_path": prompt_path,
        "output_path": output_path,
    }
