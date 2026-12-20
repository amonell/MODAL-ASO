"""Assemble the report manifest, preserving measurements and branch outcomes."""

import asyncio
import json
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional

from . import jobs as design_jobs, programs as program_rules, runtime as runtime_services
from .runtime import _coerce_bool, _coerce_positive_int
from agents import Runner
from aso_agents.async_utils import run_async_from_sync
from aso_agents.report_explainer import (
    build_fallback_report_explainer, build_report_explainer_context, normalize_report_explainer,
    parse_report_explainer_text, report_explainer_is_valid,
)
from aso_agents.report_explainer_agent import report_explainer_agent
from aso_agents.route_outcomes import primary_viability


def _truncate_report_text(value: Any, max_chars: int = 12000) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20].rstrip() + "\n...[truncated]"


def _site_label_for_report(entry: Any) -> Optional[str]:
    if not isinstance(entry, dict):
        return None
    for key in ("canonical_label", "label", "label_hint"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    position = entry.get("position")
    try:
        if site_kind in {"acceptor", "donor"} and position is not None:
            return f"{site_kind}@{int(position)}"
    except Exception:
        return None
    return None


def _preview_site_labels(entries: Any, max_items: int = 8) -> List[str]:
    labels: List[str] = []
    if not isinstance(entries, list):
        return labels
    for entry in entries:
        label = _site_label_for_report(entry)
        if not label or label in labels:
            continue
        labels.append(label)
        if len(labels) >= max_items:
            break
    return labels


def _compact_structured_goal_for_report(structured_goal: Dict[str, Any]) -> Dict[str, Any]:
    from aso_agents import pipeline_tools as pipeline_api
    if not isinstance(structured_goal, dict):
        return {}
    compact: Dict[str, Any] = {}
    scalar_keys = [
        "gene_symbol",
        "gene_id",
        "species",
        "target_context",
        "intent",
        "desired_effect",
        "target_scope",
        "exon_label",
        "focus_exons_only",
        "transcript_policy",
        "steric_targeting_policy",
        "run_splice_router",
        "run_splice_eval",
        "snapgene_path",
    ]
    for key in scalar_keys:
        value = structured_goal.get(key)
        if value not in (None, "", [], {}):
            compact[key] = value

    isoform_objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(isoform_objectives, list):
        compact["splice_isoform_objectives"] = [
            {
                "isoform_label": item.get("isoform_label"),
                "desired_abundance": item.get("desired_abundance"),
                "role": item.get("role"),
                "rationale": item.get("rationale"),
            }
            for item in isoform_objectives
            if isinstance(item, dict)
        ]

    design_programs = program_rules._design_programs(structured_goal)
    if design_programs:
        compact["design_programs"] = [
            {
                "program_id": program.get("program_id"),
                "label": program.get("label"),
                "modality": program.get("modality"),
                "intent": program.get("intent"),
                "objective": program.get("objective"),
                "desired_delta": program.get("desired_delta"),
                "length": _coerce_positive_int(program.get("length")),
                "chemistry": pipeline_api._normalized_chemistry_label(program.get("chemistry")),
                "chemistry_platform": pipeline_api._chemistry_platform(program.get("chemistry")),
                "chemistry_length": pipeline_api._chemistry_length(program.get("chemistry")),
                "target_region": program.get("target_region"),
                "exon_label": program.get("exon_label"),
                "exon_labels": program.get("exon_labels"),
                "focus_exons_only": program.get("focus_exons_only"),
                "site_kind": program.get("site_kind"),
                "site_context": program.get("site_context"),
                "targeting_policy": program.get("targeting_policy"),
                **({"delegated_site_comparison": deepcopy(program["delegated_site_comparison"])}
                   if program.get("delegated_site_comparison") else {}),
                "run_splice_eval": program.get("run_splice_eval"),
                "run_splice_router": program.get("run_splice_router"),
            }
            for program in design_programs
        ]

    region_constraints = structured_goal.get("region_constraints")
    if isinstance(region_constraints, list) and region_constraints:
        compact["region_constraints"] = [
            {
                key: item.get(key)
                for key in (
                    "constraint_id",
                    "label",
                    "source_type",
                    "operator",
                    "exon_label",
                    "transcript_id",
                    "aso_overlap_requirement",
                    "notes",
                )
                if isinstance(item, dict) and item.get(key) not in (None, "", [], {})
            }
            for item in region_constraints[:20]
            if isinstance(item, dict)
        ]

    alerts = structured_goal.get("pipeline_alerts")
    if isinstance(alerts, list) and alerts:
        compact["pipeline_alerts"] = alerts

    hints = structured_goal.get("site_direction_hints")
    if isinstance(hints, list) and hints:
        compact["site_direction_hints"] = [
            {
                "isoform_label": hint.get("isoform_label"),
                "site_hint": hint.get("site_hint"),
                "desired_delta": hint.get("desired_delta"),
                "exon_label": hint.get("exon_label"),
            }
            for hint in hints[:12]
            if isinstance(hint, dict)
        ]

    splice_site_plan = structured_goal.get("splice_site_plan")
    if isinstance(splice_site_plan, list) and splice_site_plan:
        preview: List[Dict[str, Any]] = []
        for entry in splice_site_plan[:12]:
            if not isinstance(entry, dict):
                continue
            preview_entry = {
                "label": _site_label_for_report(entry),
                "delta_direction": entry.get("delta_direction"),
                "site": entry.get("site"),
                "position": entry.get("position"),
                "chrom": entry.get("chrom"),
            }
            preview_entry = {
                key: value for key, value in preview_entry.items() if value not in (None, "", [], {})
            }
            if preview_entry:
                preview.append(preview_entry)
        compact["splice_site_plan_preview"] = {
            "count": len(splice_site_plan),
            "preview": preview,
        }
    return compact


def _compact_splicing_for_report(splicing: Any) -> Dict[str, Any]:
    if not isinstance(splicing, dict):
        return {}
    compact: Dict[str, Any] = {}
    model = splicing.get("model")
    if isinstance(model, str) and model.strip():
        compact["model"] = model.strip()
    analysis = _truncate_report_text(splicing.get("analysis"), max_chars=12000)
    if analysis:
        compact["analysis"] = analysis
    for key in ("unique_splice_site_count", "additional_site_count"):
        value = splicing.get(key)
        if isinstance(value, int):
            compact[key] = value
    context_payload = splicing.get("context_payload")
    if isinstance(context_payload, dict):
        context_summary: Dict[str, Any] = {
            "unique_splice_site_count": len(context_payload.get("unique_splice_sites") or []),
            "shared_splice_site_count": len(context_payload.get("shared_splice_sites") or []),
            "steric_site_candidate_count": len(context_payload.get("steric_site_candidates") or []),
            "safeguard_candidate_count": len(context_payload.get("safeguard_candidates") or []),
        }
        unique_preview = _preview_site_labels(context_payload.get("unique_splice_sites"), max_items=8)
        shared_preview = _preview_site_labels(context_payload.get("shared_splice_sites"), max_items=8)
        candidate_preview = _preview_site_labels(context_payload.get("steric_site_candidates"), max_items=8)
        safeguard_preview = _preview_site_labels(context_payload.get("safeguard_candidates"), max_items=8)
        if unique_preview:
            context_summary["unique_site_preview"] = unique_preview
        if shared_preview:
            context_summary["shared_site_preview"] = shared_preview
        if candidate_preview:
            context_summary["candidate_preview"] = candidate_preview
        if safeguard_preview:
            context_summary["safeguard_preview"] = safeguard_preview
        compact["context_summary"] = context_summary
    return compact


def _compact_route_goal_for_report(goal: Any) -> Optional[Dict[str, Any]]:
    from ..route_measurements import route_report_fields
    if not isinstance(goal, dict):
        return None
    compact = route_report_fields(goal, include_details=True)
    primary_targets = goal.get("primary_targets")
    if isinstance(primary_targets, list) and primary_targets:
        compact["primary_targets"] = [
            item for item in primary_targets[:8] if isinstance(item, (str, int, float, bool))
        ]
    count_value = goal.get("count")
    try:
        count_int = int(count_value) if count_value is not None else None
    except Exception:
        count_int = None
    if count_int is not None:
        compact["status"] = "no_candidates_found" if count_int <= 0 else "candidates_found"
        if count_int <= 0 and not compact.get("warning"):
            from ..route_checks import empty_route_reason
            compact["warning"] = empty_route_reason(goal) or "No ASOs met all selection requirements for this goal."
    safeguards = goal.get("safeguards_applied")
    if isinstance(safeguards, list):
        compact["safeguard_count"] = len(safeguards)
        preview: List[Dict[str, Any]] = []
        for item in safeguards[:5]:
            if not isinstance(item, dict):
                continue
            preview.append(
                {
                    "label": item.get("label"),
                    "max_abs_delta": item.get("max_abs_delta"),
                    "max_increase": item.get("max_increase"),
                    "max_decrease": item.get("max_decrease"),
                    "note": item.get("note"),
                }
            )
        if preview:
            compact["safeguard_preview"] = preview
    return compact


def _compact_strategy_routing_for_report(strategy_routing: Any) -> Dict[str, Any]:
    if not isinstance(strategy_routing, dict):
        return {}
    compact: Dict[str, Any] = {}
    planner_plan = strategy_routing.get("planner_plan")
    if isinstance(planner_plan, dict):
        compact_plan = {
            key: planner_plan.get(key)
            for key in ("plan_summary", "job_count", "goal_count", "router_max_steps", "max_steps")
            if planner_plan.get(key) not in (None, "", [], {})
        }
        ranking = planner_plan.get("ranking")
        if isinstance(ranking, dict):
            from ..route_attribution import COUNT_FIELDS
            compact_ranking = {
                key: ranking.get(key)
                for key in ("mode", "model", "summary", "candidate_count", *COUNT_FIELDS)
                if ranking.get(key) not in (None, "", [], {})
            }
            if compact_ranking:
                compact_plan["ranking"] = compact_ranking
        if compact_plan:
            compact["planner_plan"] = compact_plan
    jobs = strategy_routing.get("jobs")
    if isinstance(jobs, list):
        compact["job_count"] = len(jobs)
        compact_jobs: List[Dict[str, Any]] = []
        for job in jobs[:100]:
            if not isinstance(job, dict):
                continue
            compact_jobs.append(
                {
                    "job_id": job.get("job_id"),
                    "job_label": job.get("job_label"),
                    "routes_dir": job.get("routes_dir"),
                    "summary_path": job.get("summary_path"),
                    "scored_tiles_path": job.get("scored_tiles_path"),
                    "goal_count": job.get("goal_count"),
                    "selected_tile_count": job.get("selected_tile_count"),
                }
            )
        compact["jobs"] = compact_jobs
    goals = strategy_routing.get("goals")
    if isinstance(goals, list):
        compact["goal_count"] = len(goals)
        compact_goals = [
            compact_goal
            for compact_goal in (_compact_route_goal_for_report(goal) for goal in goals[:120])
            if isinstance(compact_goal, dict)
        ]
        compact["goals"] = compact_goals
        zero_hit_goals = 0
        for goal in compact_goals:
            if str(goal.get("status") or "").strip().lower() == "no_candidates_found":
                zero_hit_goals += 1
        compact["zero_hit_goal_count"] = zero_hit_goals
        compact["nonzero_goal_count"] = max(0, len(compact_goals) - zero_hit_goals)
    output_dir = strategy_routing.get("output_dir")
    if isinstance(output_dir, str) and output_dir.strip():
        compact["output_dir"] = output_dir.strip()
    return compact


def _collect_report_pipeline_alerts(structured_goal: Dict[str, Any], final_payload: Dict[str, Any]) -> List[str]:
    from ..preservation import planning_notices, routing_conflicts
    notices = planning_notices(structured_goal, final_payload)
    alerts: List[str] = []
    for source in (structured_goal, final_payload):
        existing = source.get("pipeline_alerts") if isinstance(source, dict) else None
        if isinstance(existing, list):
            for alert in existing:
                alert_text = str(alert or "").strip()
                alert_text = notices.get(alert_text, alert_text)
                if alert_text and alert_text not in alerts:
                    alerts.append(alert_text)
    for note in routing_conflicts(structured_goal, final_payload, notices=notices):
        if note not in alerts:
            alerts.append(note)
    for modality in ("steric", "gapmer"):
        for job in design_jobs._get_design_jobs(final_payload, modality):
            if not isinstance(job, dict):
                continue
            job_label = str(job.get("label") or job.get("job_id") or modality).strip()
            region_constraints = (job.get("selection_meta") or {}).get("region_constraints")
            applied_constraints = region_constraints.get("applied_constraints") if isinstance(region_constraints, dict) else None
            if not isinstance(applied_constraints, list):
                continue
            for constraint in applied_constraints:
                if not isinstance(constraint, dict):
                    continue
                operator = str(constraint.get("operator") or "").strip().lower()
                if operator != "union":
                    continue
                try:
                    source_row_count = int(constraint.get("source_row_count") or 0)
                except Exception:
                    source_row_count = 0
                if source_row_count != 0:
                    continue
                constraint_label = str(constraint.get("label") or constraint.get("constraint_id") or "union source").strip()
                warning = f"{job_label}: requested union source '{constraint_label}' contributed 0 rows."
                if warning not in alerts:
                    alerts.append(warning)
    strategy_routing = final_payload.get("strategy_routing") if isinstance(final_payload, dict) else None
    goals = strategy_routing.get("goals") if isinstance(strategy_routing, dict) else None
    if isinstance(goals, list):
        for goal in goals:
            if not isinstance(goal, dict):
                continue
            warning_text = str(goal.get("warning") or "").strip()
            if not warning_text:
                continue
            goal_label = str(goal.get("goal_label") or goal.get("primary_label") or "routing goal").strip()
            combined = f"{goal_label}: {warning_text}"
            if combined not in alerts:
                alerts.append(combined)
    return alerts


def _summarize_skipped_design_jobs(jobs: List[Dict[str, Any]], modality: str) -> str:
    skipped_jobs = [job for job in jobs if design_jobs._design_job_is_skipped(job)]
    if not skipped_jobs:
        return ""
    count = len(skipped_jobs)
    verb = "was" if count == 1 else "were"
    noun = f"{modality.lower()} design job" if count == 1 else f"{modality.lower()} design jobs"
    summary = f"{count} {noun} {verb} skipped."
    first_reason = str(skipped_jobs[0].get("reason") or design_jobs._design_job_skip_reason(skipped_jobs[0]) or "").strip()
    if first_reason:
        summary += f" {first_reason}"
    return summary


def _empty_design_branch_status(jobs: List[Dict[str, Any]], *, constraints_exhausted: bool = False) -> str:
    """An absent plan is not evidence that a scientific search was exhausted."""
    reasons = {design_jobs._design_job_empty_reason_code(job) for job in jobs if isinstance(job, dict)}
    if reasons == {"constraints_exhausted"} or (
        constraints_exhausted and reasons <= {"constraints_exhausted", "planning_missing"}
    ):
        return "no_candidates_after_constraints"
    if reasons == {"user_skipped"}:
        return "skipped"
    return "unknown"


def _build_branch_outcomes_for_report(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    outcomes: Dict[str, Dict[str, Any]] = {}

    steric_jobs = design_jobs._get_design_jobs(final_payload, "steric")
    gapmer_jobs = design_jobs._get_design_jobs(final_payload, "gapmer")
    steric_requested = bool(
        steric_jobs
        or program_rules._design_programs(structured_goal, "steric")
        # Match planner precedence: an explicit gapmer-only program does not
        # request steric work merely because legacy run labels/flags remain.
        # Real steric programs and job records above still require accounting.
        or (
            not program_rules._design_programs_are_gapmer_only(structured_goal)
            and (
                str(structured_goal.get("intent") or "").strip().lower() in {"splice_modulation", "binding"}
                or _coerce_bool(final_payload.get("run_splice_eval"))
                or _coerce_bool(final_payload.get("run_splice_router"))
            )
        )
    )
    routing = final_payload.get("strategy_routing", structured_goal.get("strategy_routing"))
    gapmer_requested = bool(gapmer_jobs or program_rules._gapmer_work_required(structured_goal, routing))

    if steric_requested:
        steric_all_empty = bool(steric_jobs) and all(
            not design_jobs._normalize_region_rows(job.get("region_rows")) for job in steric_jobs if isinstance(job, dict)
        )
        steric_skipped_summary = _summarize_skipped_design_jobs(steric_jobs, "steric")
        steric_constraints_exhausted = bool(
            _coerce_bool(final_payload.get("steric_constraints_exhausted"))
            or _coerce_bool(structured_goal.get("steric_constraints_exhausted"))
            or any(
                bool((job.get("selection_meta") or {}).get("constraint_exhausted"))
                for job in steric_jobs
                if isinstance(job, dict)
            )
        )
        viability = primary_viability(routing)
        if steric_all_empty and steric_skipped_summary:
            outcomes["steric"] = {
                "requested": True,
                "status": _empty_design_branch_status(steric_jobs, constraints_exhausted=steric_constraints_exhausted),
                "reason": steric_skipped_summary,
            }
        elif steric_constraints_exhausted and steric_all_empty:
            outcomes["steric"] = {
                "requested": True,
                "status": "no_candidates_after_constraints",
                "reason": "Requested steric region constraints exhausted the steric search space.",
            }
        elif viability is None and program_rules._gapmer_programs_are_conditional_fallback_only(structured_goal):
            outcomes["steric"] = {
                "requested": True, "status": "unknown",
                "reason": "Primary route viability is unresolved. The conditional fallback is pending.",
            }
        elif viability is False:
            from ..route_checks import no_panel_reason
            reason = no_panel_reason(routing)
            if steric_skipped_summary:
                reason = steric_skipped_summary + " " + reason
            outcomes["steric"] = {
                "requested": True,
                "status": "no_candidates_found",
                "reason": reason,
            }
        elif not steric_jobs and not (final_payload.get("tiling_results") or structured_goal.get("tiling_results")):
            outcomes["steric"] = {"requested": True, "status": "unknown", "reason": "No executed steric jobs or output records are present."}
        else:
            outcome = {"requested": True, "status": "outputs_present"}
            if steric_skipped_summary:
                outcome["reason"] = steric_skipped_summary + " Remaining steric jobs still produced outputs."
            outcomes["steric"] = outcome

    if gapmer_requested:
        gapmer_all_empty = bool(gapmer_jobs) and all(
            not design_jobs._normalize_region_rows(job.get("region_rows")) for job in gapmer_jobs if isinstance(job, dict)
        )
        gapmer_skipped_summary = _summarize_skipped_design_jobs(gapmer_jobs, "gapmer")
        gapmer_region_filter = (
            final_payload.get("gapmer_region_filter")
            if isinstance(final_payload.get("gapmer_region_filter"), dict)
            else {}
        )
        gapmer_constraint_exhausted = bool(gapmer_region_filter.get("constraint_exhausted"))
        gapmer_results = (
            final_payload.get("gapmer_tiling_results")
            if isinstance(final_payload.get("gapmer_tiling_results"), dict)
            else {}
        )
        gapmer_results_by_job = (
            final_payload.get("gapmer_tiling_results_by_job")
            if isinstance(final_payload.get("gapmer_tiling_results_by_job"), dict)
            else {}
        )
        gapmer_empty_by_constraints = bool(gapmer_results.get("empty_by_constraints")) or any(
            isinstance(result, dict) and bool(result.get("empty_by_constraints"))
            for result in gapmer_results_by_job.values()
        )
        try:
            gapmer_row_count = int(gapmer_results.get("row_count") or 0)
        except Exception:
            gapmer_row_count = 0
        if gapmer_all_empty and gapmer_skipped_summary:
            outcomes["gapmer"] = {
                "requested": True,
                "status": _empty_design_branch_status(gapmer_jobs, constraints_exhausted=gapmer_constraint_exhausted or gapmer_empty_by_constraints),
                "reason": gapmer_skipped_summary,
            }
        elif (gapmer_constraint_exhausted or gapmer_empty_by_constraints) and gapmer_all_empty:
            outcomes["gapmer"] = {
                "requested": True,
                "status": "no_candidates_after_constraints",
                "reason": "Requested gapmer region constraints exhausted the gapmer search space.",
            }
        elif gapmer_jobs and gapmer_row_count <= 0:
            reason = "Gapmer scoring completed, but no candidate ASOs remained."
            if gapmer_skipped_summary:
                reason = gapmer_skipped_summary + " Remaining gapmer jobs completed scoring, but no candidate ASOs remained."
            outcomes["gapmer"] = {
                "requested": True,
                "status": "no_candidates_found",
                "reason": reason,
            }
        elif not gapmer_jobs and not gapmer_results and not gapmer_results_by_job:
            outcomes["gapmer"] = {"requested": True, "status": "skipped", "reason": "No gapmer branch was executed and no gapmer output records are present; a configured or conditional branch is not a completed design."}
        else:
            outcome = {"requested": True, "status": "outputs_present"}
            if gapmer_skipped_summary:
                outcome["reason"] = gapmer_skipped_summary + " Remaining gapmer jobs still produced outputs."
            outcomes["gapmer"] = outcome

    materialized = final_payload.get("materialized_region_constraints") or structured_goal.get("materialized_region_constraints") or {}
    for modality, outcome in outcomes.items():
        entries = list(materialized.get("global") or [])
        for program in program_rules._design_programs(structured_goal, modality):
            entries.extend((materialized.get("by_program") or {}).get(program.get("program_id")) or [])
        searches = [{"constraint_id": entry.get("constraint_id"), "source_type": entry.get("source_type"),
                     **deepcopy(entry["materialization_summary"])} for entry in entries
                    if isinstance(entry, dict) and isinstance(entry.get("materialization_summary"), dict)
                    and entry["materialization_summary"].get("search_status")]
        if searches:
            outcome["source_searches"] = searches
        failures = [entry.get("materialization_summary") for entry in entries
                    if isinstance(entry, dict) and isinstance(entry.get("materialization_summary"), dict)
                    and (entry["materialization_summary"].get("error")
                         or entry["materialization_summary"].get("status") in {"error", "unresolved", "unavailable"})]
        if failures and outcome.get("status") != "outputs_present":
            outcome.update(status="evidence_unavailable", reason="Requested search constraints could not be resolved.", source_failures=deepcopy(failures))
    rbp_result = final_payload.get("rbp_binding_result") or structured_goal.get("rbp_binding_result") or {}
    if steric_requested and isinstance(rbp_result, dict) and rbp_result.get("error"):
        outcomes["steric"].update(status="evidence_unavailable", reason=str(rbp_result["error"]),
                                  source_search=deepcopy(rbp_result))
    elif steric_requested and rbp_result.get("search_status") == "completed":
        outcomes["steric"]["source_search"] = deepcopy(rbp_result)
    return outcomes


def _compact_job_results_for_report(job_result: Any) -> Dict[str, Any]:
    if not isinstance(job_result, dict):
        return {}
    compact: Dict[str, Any] = {}
    for key, value in job_result.items():
        if key in {"splice_transformer", "strategy_routing"}:
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            if value not in (None, ""):
                compact[key] = value
    splice_transformer = job_result.get("splice_transformer")
    if isinstance(splice_transformer, dict):
        sites = splice_transformer.get("sites")
        compact_splice = {
            "path": splice_transformer.get("path"),
            "evaluated": splice_transformer.get("evaluated"),
        }
        if isinstance(sites, list):
            compact_splice["site_count"] = len(sites)
            preview = [str(site) for site in sites[:12] if str(site).strip()]
            if preview:
                compact_splice["sites_preview"] = preview
        compact["splice_transformer"] = {
            key: value for key, value in compact_splice.items() if value not in (None, "", [], {})
        }
    strategy_routing = job_result.get("strategy_routing")
    if isinstance(strategy_routing, dict):
        compact["strategy_routing"] = _compact_strategy_routing_for_report(strategy_routing)
    return compact


def _compact_design_job_bundles_for_report(final_payload: Dict[str, Any], modality: str) -> List[Dict[str, Any]]:
    from aso_agents import pipeline_tools as pipeline_api
    jobs = design_jobs._get_design_jobs(final_payload, modality)
    results = final_payload.get(program_rules._design_results_key(modality))
    results_by_job = results if isinstance(results, dict) else {}
    compact_jobs: List[Dict[str, Any]] = []
    for job in jobs[:120]:
        if not isinstance(job, dict):
            continue
        job_id = str(job.get("job_id") or "").strip()
        job_result = results_by_job.get(job_id)
        job_status = str(job.get("status") or (job_result or {}).get("status") or "").strip()
        job_reason = str(job.get("reason") or (job_result or {}).get("reason") or "").strip()
        inferred_skip_reason = design_jobs._design_job_skip_reason(job)
        if inferred_skip_reason:
            job_status = "skipped"
            job_reason = inferred_skip_reason
        compact_job = {
            "job_id": job.get("job_id"),
            "program_id": job.get("program_id"),
            "label": job.get("label"),
            "objective": job.get("objective"),
            "intent": job.get("intent"),
            "desired_effect": job.get("desired_effect"),
            "chemistry": job.get("chemistry_label") or pipeline_api._normalized_chemistry_label(job.get("chemistry")),
            "chemistry_platform": job.get("chemistry_platform") or pipeline_api._chemistry_platform(job.get("chemistry")),
            "chemistry_length": job.get("chemistry_length") or pipeline_api._chemistry_length(job.get("chemistry")),
            "target_region": job.get("target_region"),
            "exon_label": job.get("exon_label"),
            "focus_exons_only": job.get("focus_exons_only"),
            "site_kind": job.get("site_kind"),
            "site_context": job.get("site_context"),
            "targeting_policy": job.get("targeting_policy"),
            "tile_overlap_requirement": job.get("tile_overlap_requirement"),
            "region_rows": job.get("region_rows"),
            "tile_filter_rows": job.get("tile_filter_rows"),
            "run_splice_eval": job.get("run_splice_eval"),
            "run_splice_router": job.get("run_splice_router"),
            "output_dir": job.get("output_dir"),
            "region_count": job.get("region_count"),
            "modality": job.get("modality"),
            "status": job_status,
            "reason": job_reason,
        }
        compact_job = {key: value for key, value in compact_job.items() if value not in (None, "", [], {})}
        if isinstance(job_result, dict):
            compact_job["results"] = _compact_job_results_for_report(job_result)
        compact_jobs.append(compact_job)
    return compact_jobs


def _build_report_payload_manifest(
    *,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    run_dir: Optional[str] = None,
) -> Dict[str, Any]:
    from aso_agents import pipeline_tools as pipeline_api
    compact_goal = _compact_structured_goal_for_report(structured_goal)
    effective_parameter_constraints = pipeline_api._merge_parameter_constraints(deepcopy(structured_goal))
    if not effective_parameter_constraints and isinstance(final_payload, dict):
        effective_parameter_constraints = (
            deepcopy(final_payload.get("parameter_constraints"))
            if isinstance(final_payload.get("parameter_constraints"), dict)
            else {}
        )
    splicing = _compact_splicing_for_report(
        structured_goal.get("splice_strategy_analysis") if isinstance(structured_goal, dict) else {}
    )
    strategy_routing = _compact_strategy_routing_for_report(final_payload.get("strategy_routing"))
    branch_outcomes = _build_branch_outcomes_for_report(structured_goal, final_payload)
    pipeline_alerts = _collect_report_pipeline_alerts(structured_goal, final_payload)
    from ..preservation import routing_conflicts
    conflicts = routing_conflicts(structured_goal, final_payload)
    reference_skip = final_payload.get("reference_preflight_skip") if isinstance(final_payload, dict) else None
    if isinstance(reference_skip, dict):
        skipped_species = ", ".join(
            str(item) for item in ((reference_skip.get("preflight") or {}).get("requested_species") or []) if str(item)
        )
        alert = "Reference preflight was skipped by user request"
        if skipped_species:
            alert += f" for species: {skipped_species}"
        if alert not in pipeline_alerts:
            pipeline_alerts.append(alert)
    for branch_name, outcome in branch_outcomes.items():
        if not isinstance(outcome, dict):
            continue
        status = str(outcome.get("status") or "").strip().lower()
        reason = str(outcome.get("reason") or "").strip()
        if status in {"no_candidates_after_constraints", "no_candidates_found"} and reason and reason not in pipeline_alerts:
            pipeline_alerts.append(reason)
    report_payload = {
        "payload_kind": "report_manifest",
        "payload_version": 2,
        "structured_goal": compact_goal,
        "transcript_recommendation": None,
        "bed": final_payload.get("steric_bed"),
        "steric_region_bed": final_payload.get("steric_region_bed"),
        "steric_merge_summary": final_payload.get("steric_merge_summary"),
        "gapmer_region_bed": final_payload.get("gapmer_region_bed"),
        "gapmer_region_filter": final_payload.get("gapmer_region_filter"),
        "materialized_region_constraints_summary": (
            (structured_goal.get("materialized_region_constraints") or {}).get("summary")
            if isinstance(structured_goal, dict)
            and isinstance(structured_goal.get("materialized_region_constraints"), dict)
            else None
        ),
        "pipeline_alerts": pipeline_alerts,
        **({"preservation_conflicts": conflicts} if conflicts else {}),
        "chemistry": final_payload.get("chemistry"),
        "chemistry_profiles": final_payload.get("chemistry_profiles"),
        "splicing": splicing,
        "strategy_routing": strategy_routing,
        "branch_outcomes": branch_outcomes,
        "splicing_eval": (
            (final_payload.get("tiling_results") or {}).get("splice_transformer")
            if isinstance(final_payload, dict)
            else {}
        ),
        "tiling": final_payload.get("tiling_results") or final_payload.get("tiling_config"),
        "steric_jobs": _compact_design_job_bundles_for_report(final_payload, "steric") if isinstance(final_payload, dict) else [],
        "gapmer_tiling": final_payload.get("gapmer_tiling_results") if isinstance(final_payload, dict) else None,
        "gapmer_jobs": _compact_design_job_bundles_for_report(final_payload, "gapmer") if isinstance(final_payload, dict) else [],
        "tiles_json_path": (
            (final_payload.get("tiling_results") or {}).get("json_path")
            if isinstance(final_payload, dict)
            else None
        ),
        "tiles_with_deltas_path": (
            (final_payload.get("tiling_results") or {}).get("scored_tiles_path")
            if isinstance(final_payload, dict)
            else None
        ),
        "filtered_tiles_path": (
            ((final_payload.get("tiling_results") or {}).get("initial_filtering") or {}).get("passed", {}).get("path")
            if isinstance(final_payload, dict)
            else None
        ),
        "gapmer_tiles_path": (
            (final_payload.get("gapmer_tiling_results") or {}).get("scored_tiles_path")
            if isinstance(final_payload, dict)
            else None
        ),
        "gapmer_csv_path": (
            (final_payload.get("gapmer_tiling_results") or {}).get("uniqueness_csv")
            if isinstance(final_payload, dict)
            else None
        ),
        "ranked_tiles_path": None,
        "ranking": final_payload.get("ranking") if isinstance(final_payload, dict) else None,
        "general_rationale": None,
        "filter_constraints": effective_parameter_constraints or None,
        "filtered_count": (
            ((final_payload.get("tiling_results") or {}).get("initial_filtering") or {}).get("passed", {}).get("count")
            if isinstance(final_payload, dict)
            else None
        ),
        "filter_rationale": None,
        "parameter_constraints": effective_parameter_constraints or None,
        "initial_filter_summary": (
            (final_payload.get("tiling_results") or {}).get("initial_filtering")
            if isinstance(final_payload, dict)
            else None
        ),
        "constraint_enforcement": (
            (final_payload.get("tiling_results") or {}).get("constraint_filtering")
            if isinstance(final_payload, dict)
            else None
        ),
        "conserved_exons": (
            (final_payload.get("gene_wide_exons") or {}).get("exons")
            if isinstance(final_payload, dict)
            else None
        ),
        "exon_frequency_map": None,
    }
    from ..reference_provenance import design_reference_provenance
    report_payload["reference_provenance"] = design_reference_provenance(structured_goal, run_dir)
    from ..binding_region_reports import build_binding_region_report, recorded_screening_summary
    report_payload["binding_region_candidate_sets"] = build_binding_region_report(
        structured_goal, final_payload, run_dir, runtime_services._goal_runtime_module()._tile_row_overlap_intervals,
        effective_parameter_constraints)
    report_payload["recorded_screening_summary"] = recorded_screening_summary(structured_goal, final_payload)
    return report_payload


def _report_payload_tool_summary(report_payload: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "payload_kind": report_payload.get("payload_kind"),
        "payload_version": report_payload.get("payload_version"),
        "payload_json_bytes": len(json.dumps(report_payload, ensure_ascii=False)),
        "steric_job_count": len(report_payload.get("steric_jobs") or []),
        "gapmer_job_count": len(report_payload.get("gapmer_jobs") or []),
        "branch_outcomes": deepcopy(report_payload.get("branch_outcomes") or {}),
        "pipeline_alerts": deepcopy(report_payload.get("pipeline_alerts") or []),
    }
    structured_goal = report_payload.get("structured_goal")
    if isinstance(structured_goal, dict):
        for key in ("gene_symbol", "intent", "target_context"):
            value = structured_goal.get(key)
            if value not in (None, "", [], {}):
                summary[key] = value
    routing = report_payload.get("strategy_routing")
    if isinstance(routing, dict):
        for key in ("job_count", "goal_count", "output_dir"):
            value = routing.get(key)
            if value not in (None, "", [], {}):
                summary[f"routing_{key}"] = value
    return summary


def _report_explainer_timeout_sec() -> float:
    raw = str(os.environ.get("AGENTIC_ASO_REPORT_EXPLAINER_TIMEOUT_SEC") or "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return 120.0


async def _run_report_explainer_with_timeout(prompt: str, timeout_sec: float) -> Any:
    return await asyncio.wait_for(
        Runner.run(report_explainer_agent, input=prompt, max_steps=6),
        timeout=timeout_sec,
    )


def _generate_report_explainer(
    *,
    run_dir: str,
    payload: Dict[str, Any],
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    report_payload: Dict[str, Any],
) -> Dict[str, Any]:
    context = build_report_explainer_context(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
        report_payload=report_payload,
    )
    if report_payload.get("payload_kind") == "report_manifest":
        from ..report_explainer import build_recorded_report_explainer
        return {"explainer": build_recorded_report_explainer(context), "context": context,
                "raw_output": "", "generation_error": "", "fallback_used": False,
                "source": "recorded_output_navigation"}
    prompt = (
        "Generate a structured, beginner-friendly explanation JSON for this ASO pipeline run.\n"
        "Use only the provided context.\n\n"
        f"{json.dumps(context, ensure_ascii=False)}"
    )
    raw_output = ""
    generation_error = ""
    timeout_sec = _report_explainer_timeout_sec()
    try:
        task = run_async_from_sync(
            lambda: _run_report_explainer_with_timeout(prompt, timeout_sec)
        )
    except asyncio.TimeoutError:
        task = None
        generation_error = f"report_explainer_generation_timeout: exceeded {timeout_sec:g}s"
    except Exception as exc:
        task = None
        generation_error = f"report_explainer_generation_failed: {exc}"

    if task is not None:
        raw_output = (
            task.final_output
            if isinstance(getattr(task, "final_output", None), str)
            else str(getattr(task, "final_output", ""))
        ).strip()
        parsed = parse_report_explainer_text(raw_output)
    else:
        parsed = None

    explainer = normalize_report_explainer(parsed, context)
    if not generation_error and not parsed:
        generation_error = "report_explainer_invalid_json"
    if not generation_error and not report_explainer_is_valid(explainer):
        generation_error = "report_explainer_invalid_or_incomplete"
    fallback_used = False
    if generation_error or not report_explainer_is_valid(explainer):
        fallback = normalize_report_explainer(build_fallback_report_explainer(context), context)
        if report_explainer_is_valid(fallback):
            explainer = fallback
            fallback_used = True
    return {
        "explainer": explainer,
        "context": context,
        "raw_output": raw_output,
        "generation_error": generation_error,
        "fallback_used": fallback_used,
    }
