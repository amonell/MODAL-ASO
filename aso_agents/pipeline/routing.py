"""Execute individual routing jobs and summarize their outcomes."""

import json
import os
import re
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    checkpoints as checkpoint_store, jobs as design_jobs, route_planning, route_sites as routing_sites,
    runtime as runtime_services, stage as stage_control, state as run_state, tiling as tiling_tools,
)
from .programs import _routing_policy_from_goal
from .route_exports import (
    _attach_route_tabular_exports, _build_routing_job_summary, _copy_routing_artifact,
    _flatten_routing_jobs, _next_pending_routing_job_index, _routing_executor_errors,
    _routing_jobs_from_state, _routing_jobs_totals, _write_json_artifact,
)
from .route_planning import _route_isoform_alignment
from .route_sites import (
    _annotate_route_json_with_site_context, _routing_candidate_direction, _routing_candidate_label,
    _routing_job_paths,
)
from .state import _state_path_to_obj, _write_run_path
from agents import function_tool
from aso_agents.route_request import saved_request
from aso_agents.splice_safeguards import DEFAULT_GUARD_TOLERANCE
from aso_agents.splice_strategy_router_agent import execute_router_plan


def _build_atomic_routing_plan(
    *,
    structured_goal: Dict[str, Any],
    scored_path: str,
    run_dir: str,
    flags: Dict[str, Any],
    output_dir: Optional[str] = None,
    debug_dir: Optional[str] = None,
    plan_label: str = "",
) -> Dict[str, Any]:
    from ..route_attribution import DECISION_FIELDS, attribution, decision_label
    from ..splice_recommendations import resolve_routing_exon_objectives
    exon_objectives = resolve_routing_exon_objectives(structured_goal)
    runtime = runtime_services._goal_runtime_module()
    splice_plan = routing_sites._effective_routing_splice_site_plan(structured_goal)
    if not isinstance(splice_plan, list) or not splice_plan:
        return {"error": "router_missing_splice_site_plan"}
    from ..safeguard_coverage import MeasurementCoverage
    coverage = MeasurementCoverage()
    routing_entries = route_planning._routing_target_entries(
        structured_goal, scored_path=scored_path, measurement_coverage=coverage
    )
    if not routing_entries:
        return {"error": "router_missing_routing_candidates"}

    output_dir = str(output_dir or str(_write_run_path(run_dir, "strategy_routes"))).strip()
    os.makedirs(output_dir, exist_ok=True)
    debug_dir = str(debug_dir or flags.get("router_debug_dir") or "").strip()
    if not debug_dir:
        debug_dir = str(_write_run_path(run_dir, "strategy_router_debug"))
    os.makedirs(debug_dir, exist_ok=True)

    from ..preservation import (partition_primary_routes, preservation_conflict_message,
                               required_routing_safeguards)
    protected_sites, protected_labels = runtime._routing_preservation_context(structured_goal, splice_plan)
    eligible_entries, excluded_preservation_routes = partition_primary_routes(
        routing_entries, protected_sites,
        label_for=lambda entry: _routing_candidate_label(entry, runtime),
        direction_for=_routing_candidate_direction,
    )
    # Ranking reads the measured entries and objectives, never the review of
    # a previous plan. Do not leave a stale review attached if ranking fails.
    structured_goal.pop("safeguard_selection_audit", None)
    requested_binding_limit = runtime._extract_requested_binding_limit(structured_goal)
    requested_gc_min, requested_gc_max = runtime._extract_requested_gc_bounds(structured_goal)
    min_count = max(
        1,
        (
            runtime._coerce_positive_int(structured_goal.get("routing_min_count"))
            or runtime._coerce_positive_int(structured_goal.get("min_asos_per_site"))
            or runtime._coerce_positive_int(structured_goal.get("min_asos_per_route"))
            or 5
        ),
    )
    max_steps = max(1, int(flags.get("router_max_steps", 25) or 25))
    # A suppressed junction cannot be a primary action when its transcript must
    # be preserved. Keep it in the measurements, safeguards and exclusion audit.
    ranking_result = {}
    if eligible_entries:
        ranking_result = route_planning._rank_routing_entries_with_llm(
            structured_goal=structured_goal,
            routing_entries=eligible_entries,
            debug_dir=debug_dir,
        )
    if ranking_result.get("error"):
        return {
            "error": str(ranking_result.get("error")),
            "output_dir": output_dir,
            "debug_dir": debug_dir,
            "scored_tiles_path": scored_path,
            "ranking_prompt_path": ranking_result.get("prompt_path"),
            "ranking_output_path": ranking_result.get("output_path"),
        }
    ranked_entries = ranking_result.get("ranked_entries") if isinstance(ranking_result.get("ranked_entries"), list) else []
    if eligible_entries and not ranked_entries:
        return {"error": "router_llm_ranking_empty", "output_dir": output_dir, "scored_tiles_path": scored_path}

    # Only executed primary routes consume per-route checks. Keep every
    # candidate site available as a safeguard, including excluded primaries.
    # Use a single ordered list for both review and execution so filtering,
    # duplicate directions and the step limit cannot diverge between them.
    planned_targets = []
    seen_targets: Set[Tuple[str, str]] = set()
    for target in ranked_entries:
        if not isinstance(target, dict):
            continue
        primary_label = _routing_candidate_label(target, runtime)
        primary_direction = _routing_candidate_direction(target)
        if not primary_label or primary_direction not in {"increase", "decrease"}:
            continue
        target_key = (primary_label, primary_direction)
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        if primary_direction == "decrease" and primary_label in protected_sites:
            continue
        planned_targets.append((target, primary_label, primary_direction))
        if len(planned_targets) == max_steps:
            break

    safeguard_candidates = structured_goal.get("safeguard_candidates")
    safeguard_candidates_by_target = runtime._build_safeguard_candidates_by_target(
        splice_plan,
        safeguard_candidates if isinstance(safeguard_candidates, list) else [],
        structured_goal=structured_goal,
        measured_site_labels=coverage.labels or runtime._measured_safeguard_site_labels(scored_path),
        measurement_coverage=coverage,
        review_checkpoint_directory=str(_write_run_path(run_dir, 'strategy_router_debug', 'safeguard_review')),
        review_primary_labels={label for _, label, _ in planned_targets},
    )
    steps: List[Dict[str, Any]] = []
    for rank, (target, primary_label, primary_direction) in enumerate(planned_targets, 1):
        safeguards = runtime._default_safeguards_from_candidates(
            safeguard_candidates_by_target.get(primary_label, []),
            default_max_abs_delta=DEFAULT_GUARD_TOLERANCE,
        )
        safeguards = required_routing_safeguards(safeguards, protected_labels)
        primary_targets_json = json.dumps(
            [{"label": primary_label, "direction": primary_direction}],
            ensure_ascii=False,
        )
        strategy_label = str(target.get("target_strategy_label") or "").strip()
        safe_label_source = f"{strategy_label}_{primary_label}" if strategy_label else primary_label
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", safe_label_source).strip("._") or f"target_{rank:02d}"
        output_path = os.path.join(output_dir, f"rank{rank:02d}_{safe_label}.route.json")
        args: Dict[str, Any] = {
            "json_path": scored_path,
            "primary_label": primary_label,
            "primary_direction": primary_direction,
            "primary_labels_json": primary_targets_json,
            "safeguards_json": json.dumps(safeguards, ensure_ascii=False),
            "start_threshold": 0.6,
            "min_threshold": 0.01,
            "step": 0.04,
            "min_count": min_count,
            # The final selector uses off-target and chemistry evidence across
            # the entire route-eligible pool. Do not discard rows at a preview cap.
            "max_results": 0,
            "default_max_abs_delta": DEFAULT_GUARD_TOLERANCE,
            "output_path": output_path,
        }
        if exon_objectives:
            args["exon_objectives_json"] = json.dumps(exon_objectives, ensure_ascii=False)
        if bool(target.get("allow_zero_delta_fallback")):
            args["allow_zero_delta_fallback"] = True
            args.setdefault("max_results", 50)
        if requested_binding_limit is not None:
            args["max_binding_sites"] = int(requested_binding_limit)
        if requested_gc_min is not None:
            args["min_gc"] = float(requested_gc_min)
        if requested_gc_max is not None:
            args["max_gc"] = float(requested_gc_max)

        site_kind = str(target.get("site") or target.get("site_kind") or "").strip().lower()
        primary_effect = (
            f"{primary_direction} {site_kind} usage"
            if site_kind in {"acceptor", "donor"}
            else f"{primary_direction} splice usage"
        )
        goal_meta = {
            "rank": rank,
            "goal_label": f"{primary_direction} {primary_label}",
            "primary_effect": primary_effect,
            "primary_targets": [primary_label],
            "rationale": str(target.get("ranking_rationale") or "").strip(),
            "ranking_option_count": target.get("ranking_option_count"),
            "ranking_evidence_basis": target.get("ranking_evidence_basis"),
            "ranking_confidence": str(target.get("ranking_confidence") or "").strip() or None,
            "ranking_model": target.get("ranking_model"),
            **{field: target.get(field) for field in DECISION_FIELDS},
            "routing_selection_source": str(target.get("routing_selection_source") or "").strip() or None,
            "observed_max_abs_delta": target.get("observed_max_abs_delta"),
            "observed_directional_max_delta": target.get("observed_directional_max_delta"),
            "observed_opposite_max_delta": target.get("observed_opposite_max_delta"),
            "observed_mean_effect": target.get("observed_mean_effect"),
            "observed_support": target.get("observed_support"),
            "measurement_count": target.get("measurement_count"),
            "candidate_count_assessed": target.get("candidate_count_assessed"),
            "observed_directional_support": target.get("observed_directional_support"),
            "observed_opposite_support": target.get("observed_opposite_support"),
            "notes": decision_label(target),
        }
        if strategy_label:
            goal_meta["target_strategy_label"] = strategy_label
        target_strategy_labels = target.get("target_strategy_labels")
        if isinstance(target_strategy_labels, list) and target_strategy_labels:
            goal_meta["target_strategy_labels"] = target_strategy_labels
        target_exon_labels = target.get("target_exon_labels")
        if isinstance(target_exon_labels, list) and target_exon_labels:
            goal_meta["target_exon_labels"] = target_exon_labels
        if bool(target.get("allow_zero_delta_fallback")):
            goal_meta["zero_delta_fallback"] = True
            goal_meta["notes"] = (
                "Low-confidence fallback route retained from explicit user objective; "
                "candidate rows are exploratory and did not meet the requested effect threshold."
            )
        goal_meta = {
            key: value
            for key, value in goal_meta.items()
            if value not in (None, "", [], {})
        }
        steps.append(
            {
                "tool": "auto_threshold_constrained_site_metrics",
                "args": args,
                "goal": goal_meta,
            }
        )
    # A considered route can be scientifically informative without belonging
    # in the recommended design panel. Keep its signed measurements and exact
    # exclusion reason available instead of silently losing secondary routes.
    selected_pairs = {(s["args"]["primary_label"], s["args"]["primary_direction"]) for s in steps}
    exclusion_reasons = {(e.get("label"), e.get("direction")): e.get("reason")
                         for e in ranking_result.get("excluded_routes") or [] if isinstance(e, dict)}
    exclusion_reasons.update({(e["label"], e["direction"]): e["reason"]
                              for e in excluded_preservation_routes})
    audit_decisions = []
    for candidate in routing_entries:
        label = _routing_candidate_label(candidate, runtime)
        direction = _routing_candidate_direction(candidate)
        if not label or direction not in {"increase", "decrease"} or (label, direction) in selected_pairs:
            continue
        alignment = _route_isoform_alignment(candidate, structured_goal)
        reason = exclusion_reasons.get((label, direction))
        if not reason and alignment.get("status") == "conflicting":
            reason = "Site action conflicts with a requested isoform outcome: " + json.dumps(alignment, sort_keys=True)
        if not reason:
            reason = "Considered measured route was not included in the accepted primary route plan."
        audit_decisions.append({"label": label, "direction": direction, "reason": reason,
                                "isoform_objective_alignment": alignment})
    from ..route_audit import write_route_audit
    route_audits = write_route_audit(scored_path, audit_decisions, output_dir)

    if not steps:
        return {"error": "router_no_directional_targets", "output_dir": output_dir, "scored_tiles_path": scored_path,
                "excluded_preservation_routes": excluded_preservation_routes,
                **({"message": preservation_conflict_message(len(excluded_preservation_routes))}
                   if excluded_preservation_routes and not eligible_entries else {}),
                "route_audits": route_audits}

    planner_plan: Dict[str, Any] = {
        "safeguard_selection_audit": deepcopy(structured_goal.get("safeguard_selection_audit")),
        "excluded_preservation_routes": excluded_preservation_routes,
        "route_audits": route_audits,
        "plan_summary": "The plan lists each response to check in execution order.",
        "steps": steps,
        "notes": "Each step records whether the model ranked it or MODAL-ASO added it for review.",
        "max_steps": max_steps,
        "ranking": {
            **attribution([step["goal"] for step in steps]),
            "model": ranking_result.get("ranking_model"),
            "summary": str(ranking_result.get("ranking_summary") or "").strip() or None,
            "candidate_count": len(ranked_entries),
            "prompt_path": ranking_result.get("prompt_path"),
            "output_path": ranking_result.get("output_path"),
        },
    }
    if plan_label:
        planner_plan["plan_label"] = str(plan_label)
    deterministic_plan_path = os.path.join(debug_dir, "deterministic_plan.atomic.json")
    try:
        with open(deterministic_plan_path, "w", encoding="utf-8") as handle:
            json.dump(planner_plan, handle, ensure_ascii=False, indent=2)
    except Exception:
        deterministic_plan_path = ""

    return {
        "planner_plan": planner_plan,
        "output_dir": output_dir,
        "debug_dir": debug_dir,
        "scored_tiles_path": scored_path,
        "deterministic_plan_path": deterministic_plan_path,
        "total_steps": len(steps),
    }


@function_tool
def tool_build_routing_plan(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Build the plan and record which options the model ranked or the software added."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_build_routing_plan",
        stage_name="routing",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="routing",
        invalidation_default_summary="Routing-plan rerun requested; stale routing outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    if not stage_control._resolve_run_splice_router(run_dir) and not stage_control._routing_required_after_splice_eval(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_build_routing_plan",
            run_dir=run_dir,
            status="routing_ready",
            phase="routing_ready",
            snapshot_reason="tool_routing_plan_skipped",
            message="Routing not required for this run; skipping atomic routing plan.",
            extra={"skipped": True},
        )

    markers = stage_control._artifact_markers_for_run(run_dir)
    if markers.get("has_routing") and not force_stage:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_build_routing_plan",
            run_dir=run_dir,
            status="routing_ready",
            phase="routing_ready",
            snapshot_reason="tool_routing_plan_idempotent",
            message="Routing summary already exists; skipping plan build.",
        )

    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    steric_results_by_job = design_jobs._ensure_design_results_map(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
    )
    router_jobs = design_jobs._steric_jobs_requiring_splice_router(final_payload, structured_goal)
    if not router_jobs:
        skip_payload = {
            "skipped": True,
            "reason": "router_no_jobs",
            "message": "No splice-mod steric jobs require routing.",
            "job_count": 0,
        }
        final_payload["strategy_routing_skipped"] = skip_payload
        structured_goal["strategy_routing_skipped"] = skip_payload
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_build_routing_plan",
            run_dir=run_dir,
            status="routing_ready",
            phase="routing_ready",
            snapshot_reason="tool_routing_plan_no_jobs",
            message="No splice-mod steric jobs require routing; skipping atomic routing plan.",
            extra={"skipped": True},
        )

    flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
    aggregate_output_dir = str(_write_run_path(run_dir, "strategy_routes"))
    aggregate_debug_dir = str(_write_run_path(run_dir, "strategy_router_debug"))
    os.makedirs(aggregate_output_dir, exist_ok=True)
    os.makedirs(aggregate_debug_dir, exist_ok=True)

    routing_jobs: List[Dict[str, Any]] = []
    aggregate_plans: List[Dict[str, Any]] = []
    preservation_conflicts: List[str] = []
    for job in router_jobs:
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            continue
        job_result = steric_results_by_job.setdefault(job_id, {})
        job_paths = _routing_job_paths(job, run_dir)
        scored_path = str(
            job_result.get("scored_tiles_path")
            or os.path.join(job_paths["job_root"], "scored_tiles.json")
            or ""
        ).strip()
        if not scored_path or not Path(scored_path).exists():
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_build_routing_plan",
                stage_name="routing",
                phase="tool_routing_plan_failed",
                error_kind="tool_routing_plan_failed",
                error_message="routing_scored_tiles_missing",
                details={"run_dir": run_dir, "job_id": job_id, "scored_tiles_path": scored_path},
            )
        job_goal = routing_sites._goal_for_routing_job(
            structured_goal=structured_goal,
            job=job,
        )
        job_goal["_ranking_request"] = saved_request(run_dir, context)
        planning = _build_atomic_routing_plan(
            structured_goal=job_goal,
            scored_path=scored_path,
            run_dir=run_dir,
            flags=flags,
            output_dir=job_paths["routes_dir"],
            debug_dir=job_paths["debug_dir"],
            plan_label=job_id,
        )
        job_result["safeguard_selection_audit"] = deepcopy(job_goal.get("safeguard_selection_audit"))
        if planning.get("error"):
            if str(planning.get("error")) in {"router_missing_routing_candidates", "router_no_directional_targets"}:
                job_result["strategy_routing"] = {
                    "skipped": True,
                    "reason": str(planning.get("error")),
                    "scored_tiles_path": scored_path,
                }
                for field in ("route_audits", "excluded_preservation_routes", "message"):
                    if planning.get(field):
                        job_result["strategy_routing"][field] = deepcopy(planning[field])
                if planning.get("message") and planning.get("excluded_preservation_routes"):
                    label = str(job.get("label") or job_id).strip()
                    preservation_conflicts.append(f"{label}. {planning['message']}")
                continue
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_build_routing_plan",
                stage_name="routing",
                phase="tool_routing_plan_failed",
                error_kind="tool_routing_plan_failed",
                error_message=str(planning.get("error")),
                details={
                    "run_dir": run_dir,
                    "job_id": job_id,
                    "scored_tiles_path": scored_path,
                    "ranking_prompt_path": planning.get("ranking_prompt_path"),
                    "ranking_output_path": planning.get("ranking_output_path"),
                },
            )
        routing_jobs.append(
            {
                "job_id": job_id,
                "job_label": str(job.get("label") or job_id),
                "modality": "steric",
                "output_dir": planning.get("output_dir"),
                "summary_path": job_paths["summary_path"],
                "debug_dir": planning.get("debug_dir"),
                "scored_tiles_path": planning.get("scored_tiles_path"),
                "planner_plan": planning.get("planner_plan"),
                "total_steps": int(planning.get("total_steps") or 0),
                "next_goal_index": 0,
                "goals": [],
                "step_results": [],
            }
        )
        aggregate_plans.append(
            {
                "job_id": job_id,
                "job_label": str(job.get("label") or job_id),
                "modality": "steric",
                "planner_plan": planning.get("planner_plan"),
                "output_dir": planning.get("output_dir"),
                "summary_path": job_paths["summary_path"],
                "scored_tiles_path": planning.get("scored_tiles_path"),
            }
        )
        job_result["strategy_routes_dir"] = job_paths["routes_dir"]
        job_result["strategy_router_summary_json"] = job_paths["summary_path"]
        job_result.pop("strategy_routing", None)
        job_result.pop("routing_summary", None)
        job_result.pop("route_json_paths", None)
        job_result.pop("route_csv_paths", None)

    if not routing_jobs:
        skip_payload = {
            "skipped": True,
            "reason": "router_no_directional_targets",
            "message": "No intervention site was selected for any of the planned jobs.",
            "job_count": len(router_jobs),
        }
        if preservation_conflicts:
            skip_payload["preservation_conflicts"] = preservation_conflicts
        for source in (final_payload, structured_goal):
            source.pop("strategy_routing_plan", None)
        final_payload["strategy_routing_skipped"] = skip_payload
        structured_goal["strategy_routing_skipped"] = skip_payload
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_build_routing_plan",
            run_dir=run_dir,
            status="routing_ready",
            phase="routing_ready",
            snapshot_reason="tool_routing_plan_no_directional_targets",
            message=" ".join([skip_payload["message"], *preservation_conflicts]),
            extra=deepcopy(skip_payload),
        )

    totals = _routing_jobs_totals(routing_jobs)
    routing_state = {
        "jobs": routing_jobs,
        "job_index": 0,
        "total_jobs": totals["total_jobs"],
        "completed_jobs": 0,
        "output_dir": aggregate_output_dir,
        "debug_dir": aggregate_debug_dir,
        "summary_path": str(_write_run_path(run_dir, "strategy_router_summary.json")),
        "total_steps": totals["total_steps"],
        "next_goal_index": 0,
        "goals": [],
        "step_results": [],
    }
    state["routing"] = routing_state
    from ..ranking_contracts import scoped_strategy_routing_plan
    for source in (final_payload, structured_goal):
        source.pop("strategy_routing_skipped", None)
    final_payload["strategy_routing_plan"] = scoped_strategy_routing_plan({
        "mode": "per_job",
        "jobs": aggregate_plans,
        "job_count": totals["total_jobs"],
        "goal_count": totals["total_steps"],
        **({"preservation_conflicts": preservation_conflicts} if preservation_conflicts else {}),
    })
    structured_goal["strategy_routing_plan"] = final_payload["strategy_routing_plan"]
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "routing_plan_ready"
    state["phase"] = "routing_plan_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_build_routing_plan", "ok")
    run_state._event(state, "routing_plan_ready", f"Atomic routing plan built across {routing_state['total_jobs']} steric jobs and {routing_state['total_steps']} route goals.")
    run_state._save_state(state_path, state, snapshot_reason="tool_routing_plan_complete")
    return {
        "status": "ok",
        "state_path": str(_state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "total_steps": routing_state["total_steps"],
        "total_jobs": routing_state["total_jobs"],
        "planner_plan": final_payload.get("strategy_routing_plan"),
    }


@function_tool
def tool_execute_route_goal(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic routing tool: execute one routing goal from the prepared route plan."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_execute_route_goal",
        stage_name="routing",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="routing",
        invalidation_default_summary="Routing execution rerun requested; stale routing outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    routing_state = state.get("routing") if isinstance(state.get("routing"), dict) else {}
    routing_jobs = _routing_jobs_from_state(routing_state, run_dir)
    totals = _routing_jobs_totals(routing_jobs)
    total_steps = totals["total_steps"]
    pending_job_index = _next_pending_routing_job_index(
        routing_jobs,
        start_index=int(routing_state.get("job_index") or 0),
    )
    if total_steps <= 0 or not routing_jobs:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_execute_route_goal",
            stage_name="routing",
            phase="tool_routing_execute_failed",
            error_kind="tool_routing_execute_failed",
            error_message="routing_plan_missing_or_empty",
            details={"run_dir": run_dir},
            fatal=True,
        )

    if pending_job_index is None:
        flat_goals, flat_steps = _flatten_routing_jobs(routing_jobs)
        routing_state["jobs"] = routing_jobs
        routing_state["job_index"] = len(routing_jobs)
        routing_state["completed_jobs"] = totals["completed_jobs"]
        routing_state["total_jobs"] = totals["total_jobs"]
        routing_state["goals"] = flat_goals
        routing_state["step_results"] = flat_steps
        routing_state["next_goal_index"] = totals["completed_steps"]
        routing_state["total_steps"] = total_steps
        state["routing"] = routing_state
        state["status"] = "routing_exec_ready"
        state["phase"] = "routing_exec_ready"
        state["last_error"] = None
        state["artifacts"] = run_state._discover_core_artifacts(run_dir)
        run_state._mark_last_tool(state, "tool_execute_route_goal", "ok")
        run_state._event(state, "routing_exec_ready", "All routing goals were already executed.")
        run_state._save_state(state_path, state, snapshot_reason="tool_routing_execute_idempotent")
        return {
            "status": "ok",
            "state_path": str(_state_path_to_obj(state_path)),
            "run_dir": run_dir,
            "goal_index": totals["completed_steps"],
            "complete": True,
        }

    job_state = routing_jobs[pending_job_index]
    planner_plan = job_state.get("planner_plan") if isinstance(job_state.get("planner_plan"), dict) else {}
    steps = planner_plan.get("steps") if isinstance(planner_plan.get("steps"), list) else []
    job_total_steps = int(job_state.get("total_steps") or len(steps) or 0)
    next_goal_index = int(job_state.get("next_goal_index") or 0)
    if job_total_steps <= 0 or next_goal_index >= len(steps):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_execute_route_goal",
            stage_name="routing",
            phase="tool_routing_execute_failed",
            error_kind="tool_routing_execute_failed",
            error_message="routing_job_plan_missing_or_empty",
            details={"run_dir": run_dir, "job_id": str(job_state.get("job_id") or "")},
            fatal=True,
        )

    step = steps[next_goal_index]
    output_dir = str(job_state.get("output_dir") or str(_write_run_path(run_dir, "strategy_routes"))).strip()
    scored_tiles_path = str(job_state.get("scored_tiles_path") or "").strip()
    if not scored_tiles_path:
        tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
        scored_tiles_path = str(tiling_results.get("scored_tiles_path") or "").strip()
    if not scored_tiles_path or not Path(scored_tiles_path).exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_execute_route_goal",
            stage_name="routing",
            phase="tool_routing_execute_failed",
            error_kind="tool_routing_execute_failed",
            error_message="routing_scored_tiles_missing",
            details={"run_dir": run_dir, "scored_tiles_path": scored_tiles_path},
        )

    runtime = None
    try:
        runtime = runtime_services._goal_runtime_module()
        label_aliases = runtime._build_strategy_label_aliases(structured_goal)
    except Exception:
        label_aliases = {}
    debug_dir_base = str(job_state.get("debug_dir") or str(_write_run_path(run_dir, "strategy_router_debug"))).strip()
    debug_dir = os.path.join(debug_dir_base, f"goal_{next_goal_index+1:02d}")
    try:
        os.makedirs(debug_dir, exist_ok=True)
    except Exception:
        debug_dir = None
    single_plan = {
        "plan_summary": f"Atomic routing execution goal {next_goal_index+1}",
        "steps": [step],
        "notes": "single-step execution",
    }
    execution = execute_router_plan(
        single_plan,
        scored_tiles_path=scored_tiles_path,
        output_dir=output_dir,
        label_aliases=label_aliases if isinstance(label_aliases, dict) else None,
        debug_dir=debug_dir,
    )
    if not isinstance(execution, dict) or execution.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
                tool_name="tool_execute_route_goal",
                stage_name="routing",
                phase="tool_routing_execute_failed",
                error_kind="tool_routing_execute_failed",
                error_message=str((execution or {}).get("error") or "routing_goal_execution_failed"),
                details={
                    "run_dir": run_dir,
                    "job_id": str(job_state.get("job_id") or ""),
                    "goal_index": next_goal_index,
                    "executor_errors": (execution or {}).get("executor_errors") if isinstance(execution, dict) else None,
                },
            )

    goal_entries = execution.get("goals") if isinstance(execution.get("goals"), list) else []
    if runtime is not None:
        for goal_entry in goal_entries:
            if not isinstance(goal_entry, dict):
                continue
            output_path = str(goal_entry.get("output_path") or "").strip()
            if not output_path:
                continue
            _annotate_route_json_with_site_context(
                json_path=output_path,
                structured_goal=structured_goal,
            )
        _attach_route_tabular_exports(runtime=runtime, goals=goal_entries)
    exec_steps = execution.get("steps") if isinstance(execution.get("steps"), list) else []

    job_id = str(job_state.get("job_id") or "").strip()
    job_label = str(job_state.get("job_label") or job_id).strip() or job_id
    for goal_entry in goal_entries:
        if not isinstance(goal_entry, dict):
            continue
        goal_entry.setdefault("job_id", job_id)
        goal_entry.setdefault("job_label", job_label)
        goal_entry.setdefault("job_output_dir", output_dir)
        goal_entry.setdefault("job_summary_path", str(job_state.get("summary_path") or ""))
    for step_entry in exec_steps:
        if not isinstance(step_entry, dict):
            continue
        step_entry.setdefault("job_id", job_id)
        step_entry.setdefault("job_label", job_label)
        result = step_entry.get("result")
        if isinstance(result, dict):
            result.setdefault("job_id", job_id)
            result.setdefault("job_label", job_label)
            matching_output = str(result.get("output_path") or "").strip()
            if matching_output:
                for goal_entry in goal_entries:
                    if not isinstance(goal_entry, dict):
                        continue
                    if str(goal_entry.get("output_path") or "").strip() != matching_output:
                        continue
                    for field in ("csv_path", "excel_path", "csv_error"):
                        if goal_entry.get(field):
                            result[field] = goal_entry.get(field)
                    break

    job_goals = job_state.get("goals") if isinstance(job_state.get("goals"), list) else []
    job_steps = job_state.get("step_results") if isinstance(job_state.get("step_results"), list) else []
    if goal_entries:
        job_goals.extend(goal_entries)
    if exec_steps:
        job_steps.extend(exec_steps)
    next_goal_index += 1
    job_state["goals"] = job_goals
    job_state["step_results"] = job_steps
    job_state["next_goal_index"] = next_goal_index
    job_state["total_steps"] = job_total_steps
    routing_jobs[pending_job_index] = job_state

    flat_goals, flat_steps = _flatten_routing_jobs(routing_jobs)
    totals = _routing_jobs_totals(routing_jobs)
    next_pending_idx = _next_pending_routing_job_index(routing_jobs, start_index=pending_job_index)
    routing_state["jobs"] = routing_jobs
    routing_state["job_index"] = next_pending_idx if next_pending_idx is not None else len(routing_jobs)
    routing_state["completed_jobs"] = totals["completed_jobs"]
    routing_state["total_jobs"] = totals["total_jobs"]
    routing_state["goals"] = flat_goals
    routing_state["step_results"] = flat_steps
    routing_state["next_goal_index"] = totals["completed_steps"]
    routing_state["total_steps"] = totals["total_steps"]
    state["routing"] = routing_state
    final_payload["strategy_routing_progress"] = {
        "total_steps": totals["total_steps"],
        "next_goal_index": totals["completed_steps"],
        "completed_goals": len(flat_goals),
        "total_jobs": totals["total_jobs"],
        "completed_jobs": totals["completed_jobs"],
    }
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "routing_exec_ready"
    state["phase"] = "routing_exec_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_execute_route_goal", "ok")
    run_state._event(
        state,
        "routing_exec_ready",
        f"Executed routing goal {next_goal_index}/{job_total_steps} for {job_id or 'routing_job'} ({totals['completed_steps']}/{totals['total_steps']} total).",
    )
    run_state._save_state(state_path, state, snapshot_reason="tool_routing_execute_step")
    return {
        "status": "ok",
        "state_path": str(_state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "job_id": job_id,
        "goal_index": next_goal_index - 1,
        "job_next_goal_index": next_goal_index,
        "job_total_steps": job_total_steps,
        "next_goal_index": totals["completed_steps"],
        "total_steps": totals["total_steps"],
        "complete": next_pending_idx is None,
        "goal_result": goal_entries[0] if goal_entries else None,
    }


@function_tool
def tool_summarize_routes(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic routing tool: summarize all route-goal outputs and persist router summary artifact."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_summarize_routes",
        stage_name="routing",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="routing",
        invalidation_default_summary="Routing summary rerun requested; stale routing outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    routing_state = state.get("routing") if isinstance(state.get("routing"), dict) else {}
    routing_jobs = _routing_jobs_from_state(routing_state, run_dir)
    totals = _routing_jobs_totals(routing_jobs)
    total_steps = totals["total_steps"]
    next_goal_index = totals["completed_steps"]
    if total_steps <= 0 or not routing_jobs:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_summarize_routes",
            stage_name="routing",
            phase="tool_routing_summary_failed",
            error_kind="tool_routing_summary_failed",
            error_message="routing_plan_missing_or_empty",
            details={"run_dir": run_dir},
            fatal=True,
        )
    if _next_pending_routing_job_index(routing_jobs, start_index=int(routing_state.get("job_index") or 0)) is not None:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_summarize_routes",
            stage_name="routing",
            phase="tool_routing_summary_failed",
            error_kind="tool_routing_summary_failed",
            error_message="routing_execution_incomplete",
            details={"run_dir": run_dir, "next_goal_index": next_goal_index, "total_steps": total_steps},
        )

    flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
    steric_results_by_job = design_jobs._ensure_design_results_map(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
    )
    aggregate_routes_dir = run_state._run_path(run_dir, "strategy_routes")
    aggregate_debug_dir = run_state._run_path(run_dir, "strategy_router_debug")
    if aggregate_routes_dir.exists():
        shutil.rmtree(aggregate_routes_dir)
    aggregate_routes_dir.mkdir(parents=True, exist_ok=True)
    aggregate_debug_dir.mkdir(parents=True, exist_ok=True)

    copied_artifacts: Dict[str, str] = {}
    aggregate_job_summaries: List[Dict[str, Any]] = []
    aggregate_goals: List[Dict[str, Any]] = []
    aggregate_steps: List[Dict[str, Any]] = []
    strategy_routing_by_job: Dict[str, Dict[str, Any]] = {}
    manifest_jobs: List[Dict[str, Any]] = []

    def _translate_path(
        raw_path: Any,
        prefix: str,
        modality: str,
    ) -> Optional[str]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        source = str(Path(raw_path).expanduser())
        cached = copied_artifacts.get(source)
        if cached:
            return cached
        copied = _copy_routing_artifact(
            source,
            aggregate_routes_dir,
            prefix,
            modality=modality,
        )
        if copied:
            copied_artifacts[source] = copied
        return copied

    for job_state in routing_jobs:
        job_summary = _build_routing_job_summary(job_state=job_state, flags=flags)
        job_id = str(job_summary.get("job_id") or "").strip() or "routing_job"
        job_label = str(job_summary.get("job_label") or job_id).strip() or job_id
        job_modality = str(job_summary.get("modality") or "steric").strip().lower()
        job_summary["modality"] = job_modality
        summary_path = str(job_state.get("summary_path") or _routing_job_paths({"job_id": job_id, "output_dir": job_state.get("output_dir")}, run_dir)["summary_path"]).strip()
        try:
            _write_json_artifact(summary_path, job_summary)
        except Exception as exc:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_summarize_routes",
                stage_name="routing",
                phase="tool_routing_summary_failed",
                error_kind="tool_routing_summary_failed",
                error_message=f"write_summary_failed: {exc}",
                details={"run_dir": run_dir, "summary_path": summary_path, "job_id": job_id},
            )

        route_json_paths: List[str] = []
        route_csv_paths: List[str] = []
        route_excel_paths: List[str] = []
        selected_tile_count = 0
        nonzero_goal_count = 0
        for goal in job_summary.get("goals") or []:
            if not isinstance(goal, dict):
                continue
            goal_output = str(goal.get("output_path") or "").strip()
            if goal_output:
                route_json_paths.append(goal_output)
            goal_csv = str(goal.get("csv_path") or "").strip()
            if goal_csv:
                route_csv_paths.append(goal_csv)
            goal_excel = str(goal.get("excel_path") or "").strip()
            if goal_excel:
                route_excel_paths.append(goal_excel)
            goal_count = int(goal.get("count") or 0)
            selected_tile_count += goal_count
            if goal_count > 0:
                nonzero_goal_count += 1

            aggregate_goal = json.loads(json.dumps(goal, ensure_ascii=False))
            aggregate_goal.setdefault("job_id", job_id)
            aggregate_goal.setdefault("job_label", job_label)
            aggregate_goal["modality"] = job_modality
            for field in ("output_path", "csv_path", "excel_path"):
                translated = _translate_path(
                    aggregate_goal.get(field),
                    job_id,
                    job_modality,
                )
                if translated:
                    aggregate_goal[field] = translated
            aggregate_goals.append(aggregate_goal)

        for step in job_summary.get("steps") or []:
            if not isinstance(step, dict):
                continue
            aggregate_step = json.loads(json.dumps(step, ensure_ascii=False))
            aggregate_step.setdefault("job_id", job_id)
            aggregate_step.setdefault("job_label", job_label)
            aggregate_step["modality"] = job_modality
            result = aggregate_step.get("result")
            if isinstance(result, dict):
                result.setdefault("job_id", job_id)
                result.setdefault("job_label", job_label)
                result["modality"] = job_modality
                for field in ("output_path", "csv_path", "excel_path"):
                    translated = _translate_path(
                        result.get(field),
                        job_id,
                        job_modality,
                    )
                    if translated:
                        result[field] = translated
            goal_meta = aggregate_step.get("goal_meta")
            if isinstance(goal_meta, dict):
                goal_meta.setdefault("job_id", job_id)
                goal_meta.setdefault("job_label", job_label)
                goal_meta["modality"] = job_modality
                for field in ("output_path", "csv_path", "excel_path"):
                    translated = _translate_path(
                        goal_meta.get(field),
                        job_id,
                        job_modality,
                    )
                    if translated:
                        goal_meta[field] = translated
            aggregate_steps.append(aggregate_step)

        job_result = steric_results_by_job.setdefault(job_id, {})
        job_result["job_id"] = job_id
        job_result["label"] = job_label
        job_result["output_dir"] = str(job_state.get("output_dir") or job_result.get("output_dir") or "")
        job_result["strategy_routes_dir"] = str(job_summary.get("output_dir") or "")
        job_result["strategy_router_summary_json"] = summary_path
        job_result["strategy_routing"] = job_summary
        job_result["routing_summary"] = {
            "job_id": job_id,
            "job_label": job_label,
            "goal_count": len(job_summary.get("goals") or []),
            "nonzero_goal_count": nonzero_goal_count,
            "selected_tile_count": selected_tile_count,
            "route_json_paths": route_json_paths,
            "route_csv_paths": route_csv_paths,
            "route_excel_paths": route_excel_paths,
        }
        job_result["route_json_paths"] = route_json_paths
        if route_csv_paths:
            job_result["route_csv_paths"] = route_csv_paths
        else:
            job_result.pop("route_csv_paths", None)
        if route_excel_paths:
            job_result["route_excel_paths"] = route_excel_paths
        else:
            job_result.pop("route_excel_paths", None)

        strategy_routing_by_job[job_id] = job_summary
        aggregate_job_summaries.append(job_summary)
        from ..safeguard_coverage import shared_review_summary
        manifest_jobs.append(
            {
                "job_id": job_id,
                "job_label": job_label,
                "modality": job_modality,
                "routes_dir": str(job_summary.get("output_dir") or ""),
                "summary_path": summary_path,
                "scored_tiles_path": str(job_summary.get("scored_tiles_path") or ""),
                "goal_count": len(job_summary.get("goals") or []),
                "selected_tile_count": selected_tile_count,
                **shared_review_summary(job_result.get("safeguard_selection_audit")),
            }
        )

    for rank_idx, goal in enumerate(aggregate_goals, start=1):
        if isinstance(goal, dict):
            goal["rank"] = rank_idx

    from ..route_attribution import summary_metadata
    aggregate_summary: Dict[str, Any] = {
        "jobs": manifest_jobs,
        "steps": aggregate_steps,
        "goals": aggregate_goals,
        "planner_plan": final_payload.get("strategy_routing_plan"),
        "output_dir": str(aggregate_routes_dir),
        "job_output_dirs": [entry.get("routes_dir") for entry in manifest_jobs if entry.get("routes_dir")],
        "scored_tiles_path": str(((final_payload.get("tiling_results") or {}).get("scored_tiles_path") or "")),
        "max_steps": int(flags.get("router_max_steps", 25) or 25),
        "meta": {
            "deterministic_router": False,
            "atomic_routing": True,
            "per_job": True,
            "job_count": len(manifest_jobs),
            **summary_metadata(aggregate_goals),
        },
    }
    routing_policy = _routing_policy_from_goal(structured_goal, aggregate_summary)
    if routing_policy:
        aggregate_summary["routing_policy"] = routing_policy
    aggregate_errors = _routing_executor_errors(aggregate_steps)
    if aggregate_errors:
        aggregate_summary["executor_errors"] = aggregate_errors
        aggregate_summary["error"] = "executor_step_errors"

    manifest_path = _write_json_artifact(str(aggregate_routes_dir / "job_route_dirs.json"), {"jobs": manifest_jobs})
    if manifest_path:
        aggregate_summary["manifest_path"] = manifest_path

    summary_path = run_state._run_path(run_dir, "strategy_router_summary.json")
    try:
        summary_path.write_text(json.dumps(aggregate_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_summarize_routes",
            stage_name="routing",
            phase="tool_routing_summary_failed",
            error_kind="tool_routing_summary_failed",
            error_message=f"write_summary_failed: {exc}",
            details={"run_dir": run_dir, "summary_path": str(summary_path)},
        )

    routing_state["jobs"] = routing_jobs
    routing_state["job_index"] = len(routing_jobs)
    routing_state["completed_jobs"] = totals["completed_jobs"]
    routing_state["total_jobs"] = totals["total_jobs"]
    routing_state["goals"] = aggregate_goals
    routing_state["step_results"] = aggregate_steps
    routing_state["next_goal_index"] = totals["completed_steps"]
    routing_state["total_steps"] = totals["total_steps"]
    routing_state["output_dir"] = str(aggregate_routes_dir)
    routing_state["summary_path"] = str(summary_path)
    state["routing"] = routing_state

    final_payload["strategy_routing_by_job"] = strategy_routing_by_job
    structured_goal["strategy_routing_by_job"] = strategy_routing_by_job
    final_payload["strategy_routing"] = aggregate_summary
    structured_goal["strategy_routing"] = aggregate_summary
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "routing_ready"
    state["phase"] = "routing_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_summarize_routes", "ok")
    run_state._event(state, "routing_ready", f"Atomic routing summary persisted for {len(manifest_jobs)} steric jobs and {len(aggregate_goals)} route goals.")
    run_state._save_state(state_path, state, snapshot_reason="tool_routing_summary_complete")
    return {
        "status": "ok",
        "state_path": str(_state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "strategy_router_summary_json": str(summary_path),
        "goals_count": len(aggregate_goals),
        "job_count": len(manifest_jobs),
    }
