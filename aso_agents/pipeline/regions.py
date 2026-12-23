"""Build the regions requested by the accepted design plan."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Set

from . import (
    answers as caller_answers, checkpoints as checkpoint_store, chemistry as chemistry_profiles,
    design_goals as goal_preparation, exploratory, jobs as design_jobs, orthologs as ortholog_selection,
    programs as program_rules, references as reference_checks, report_tools, runtime as runtime_services,
    stage as stage_control, state as run_state, task_graph as task_dependencies, tasks as task_results,
    tiling as tiling_tools,
)
from .runtime import _coerce_bool
from agents import function_tool
from aso_agents.goal_values import (
    has_splice_objective_signal as _has_splice_objective_signal,
    register_pipeline_alert as _register_pipeline_alert,
)
from aso_agents.tile_table import write_tile_table
from aso_agents.tiling_agent import emit_pipeline_config


@function_tool
def tool_materialize_region_constraints(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic region-planning tool: materialize reusable region-constraint sources before steric/gapmer region assembly."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_materialize_region_constraints",
        stage_name="region_assembly",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="region_assembly",
        invalidation_default_summary="Region-constraint rerun requested; downstream region outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    if not isinstance(structured_goal, dict) or not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_materialize_region_constraints",
            stage_name="region_assembly",
            phase="tool_region_constraints_failed",
            error_kind="tool_region_constraints_failed",
            error_message="structured_goal_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    if goal_preparation._restore_design_objective_preseed_to_payload(
        structured_goal,
        final_payload,
        state.get("design_objective_preseed"),
    ):
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    from ..attached_regions import bind_attached_transcript_intervals
    attached_goal, attachment_binding = bind_attached_transcript_intervals(structured_goal)
    if attachment_binding["bound_programs"]:
        structured_goal = attached_goal
        final_payload["design_programs"] = deepcopy(structured_goal["design_programs"])
        final_payload["structured_goal"] = deepcopy(structured_goal)
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    # A scoped native preseed can restore candidate-slot programs after the
    # intake normalizer ran. Reconcile them before region/job materialization,
    # while distinct typed scopes and externally referenced IDs remain guarded
    # by the same normalizer used for ordinary intake.
    if not structured_goal.get("materialized_region_constraints") and not structured_goal.get("gapmer_design_jobs"):
        runtime_for_programs = runtime_services._goal_runtime_module()
        normalize_programs = getattr(runtime_for_programs, "_normalize_design_programs_in_goal", None)
        if callable(normalize_programs):
            before_programs = deepcopy(structured_goal.get("design_programs"))
            normalize_programs(structured_goal)
            if structured_goal.get("design_programs") != before_programs:
                final_payload["design_programs"] = deepcopy(structured_goal.get("design_programs"))
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    if structured_goal.get("isoform_transcripts"):
        clarification = report_tools._prepare_exon_identity_for_execution(state_path, run_dir, payload, structured_goal, final_payload)
        if clarification:
            return clarification

    from ..design_review import current
    if reviewer := current():
        reviewer.plan(run_dir, structured_goal)

    existing_summary = (
        (structured_goal.get("materialized_region_constraints") or {}).get("summary")
        if isinstance(structured_goal.get("materialized_region_constraints"), dict)
        else {}
    )
    if isinstance(existing_summary, dict) and existing_summary and not force_stage:
        review_result = reference_checks._review_materialized_target_consistency(
            state=state,
            state_path=state_path,
            run_dir=run_dir,
            payload=payload,
            structured_goal=structured_goal,
            final_payload=final_payload,
        )
        if isinstance(review_result, dict):
            return review_result
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_materialize_region_constraints",
            run_dir=run_dir,
            status="region_constraints_ready",
            phase="region_constraints_ready",
            snapshot_reason="tool_region_constraints_idempotent",
            message="Region constraints already materialized; skipping rerun.",
            extra={"region_constraints": existing_summary},
        )

    runtime = runtime_services._goal_runtime_module()
    materialize = getattr(runtime, "_materialize_region_constraints", None)
    if not callable(materialize):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_materialize_region_constraints",
            stage_name="region_assembly",
            phase="tool_region_constraints_failed",
            error_kind="tool_region_constraints_failed",
            error_message="runtime_region_constraint_materializer_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )

    try:
        constraint_summary = materialize(structured_goal, final_payload, run_dir)
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_materialize_region_constraints",
            stage_name="region_assembly",
            phase="tool_region_constraints_failed",
            error_kind="tool_region_constraints_failed",
            error_message=f"region_constraint_materialization_failed: {exc}",
            details={"run_dir": run_dir},
        )

    if not isinstance(constraint_summary, dict):
        constraint_summary = {"status": "unknown"}

    materialized = structured_goal.get("materialized_region_constraints")
    if isinstance(materialized, dict):
        final_payload["materialized_region_constraints"] = deepcopy(materialized)

    review_result = reference_checks._review_materialized_target_consistency(
        state=state,
        state_path=state_path,
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
    )
    if isinstance(review_result, dict):
        return review_result

    clarification_builder = getattr(runtime, "_site_constraint_coordinate_clarification_payload", None)
    if callable(clarification_builder):
        try:
            clarification_payload = clarification_builder(structured_goal)
        except Exception:
            clarification_payload = None
        if isinstance(clarification_payload, dict):
            question = str(clarification_payload.get("question") or "").strip()
            if question:
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
                return caller_answers._record_clarification(
                    from_execution=True,
                    state_path=state_path,
                    questions=[question],
                    reason=str(
                        clarification_payload.get("reason")
                        or "The requested site could not be localized from the available structured inputs."
                    ).strip(),
                    clarification_kind="goal_intake",
                    restart_stage="intake",
                    context=str(clarification_payload.get("context") or "").strip(),
                    why_this_matters=(
                        "Without exact site coordinates, the pipeline cannot build a trustworthy BED constraint for "
                        "intersection and may otherwise broaden the search space incorrectly."
                    ),
                    recommendation=(
                        "Provide exact coordinates for the intended site/element so the agent can create a BED file "
                        "and intersect ASO tiles against it."
                    ),
                )

    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_materialize_region_constraints",
        status="region_constraints_ready",
        phase="region_constraints_ready",
        message="Region constraints materialized.",
        snapshot_reason="tool_region_constraints_complete",
        extra={"region_constraints": constraint_summary},
    )


@function_tool
def tool_derive_exploratory_steric_regions(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic region-planning tool: derive default exploratory steric windows when the structured goal keeps targeting broad."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_derive_exploratory_steric_regions",
        stage_name="region_assembly",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="region_assembly",
        invalidation_default_summary="Steric targeting rerun requested; downstream region outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))

    if not stage_control._resolve_intent_steric(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_derive_exploratory_steric_regions",
            run_dir=run_dir,
            status="steric_targeting_ready",
            phase="steric_targeting_ready",
            snapshot_reason="tool_steric_targeting_skipped",
            message="Steric branch not required for this run; skipping exploratory steric targeting.",
            extra={"skipped": True},
        )

    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    if not isinstance(structured_goal, dict) or not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_derive_exploratory_steric_regions",
            stage_name="region_assembly",
            phase="tool_steric_targeting_failed",
            error_kind="tool_steric_targeting_failed",
            error_message="structured_goal_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    if goal_preparation._restore_design_objective_preseed_to_payload(
        structured_goal,
        final_payload,
        state.get("design_objective_preseed"),
    ):
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    runtime = runtime_services._goal_runtime_module()
    if _has_splice_objective_signal(structured_goal):
        site_entries, _source_name = exploratory._collect_exploratory_splice_site_entries(structured_goal)
        isoform_transcripts = (
            structured_goal.get("isoform_transcripts")
            if isinstance(structured_goal.get("isoform_transcripts"), dict)
            else {}
        )
        if not site_entries or not isoform_transcripts:
            if not isoform_transcripts:
                structured_goal.pop("isoform_resolution_locked", None)
                final_payload.pop("isoform_resolution_locked", None)
            resolve_isoforms = getattr(runtime, "_resolve_isoform_transcripts", None)
            if callable(resolve_isoforms):
                try:
                    resolution = resolve_isoforms(
                        structured_goal,
                        final_payload,
                        allow_interactive=False,
                        user_request=str(state.get("request") or ""),
                    )
                except Exception as exc:
                    return checkpoint_store._tool_failure(
                        state=state,
                        state_path=state_path,
                        tool_name="tool_derive_exploratory_steric_regions",
                        stage_name="region_assembly",
                        phase="tool_steric_targeting_failed",
                        error_kind="tool_steric_targeting_failed",
                        error_message=f"isoform_context_resolution_failed: {exc}",
                        details=run_state._ensembl_resolution_failure_details(exc, run_dir),
                    )
                if isinstance(resolution, dict):
                    for key, value in resolution.items():
                        structured_goal[key] = value
                        final_payload[key] = value
                    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    exploration_plan_existing = (
        final_payload.get("steric_exploration_plan")
        if isinstance(final_payload.get("steric_exploration_plan"), dict)
        else {}
    )
    if exploration_plan_existing and not force_stage:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_derive_exploratory_steric_regions",
            run_dir=run_dir,
            status="steric_targeting_ready",
            phase="steric_targeting_ready",
            snapshot_reason="tool_steric_targeting_idempotent",
            message="Steric targeting plan already exists; skipping rerun.",
            extra={
                "steric_exploration_plan": exploration_plan_existing,
                "derived_programs": int(exploration_plan_existing.get("derived_program_count") or 0),
            },
        )

    raw_programs = structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else None
    updated_programs: List[Dict[str, Any]] = []
    derived_program_count = 0
    derivations: List[Dict[str, Any]] = []
    unresolved_named_routes: List[Dict[str, Any]] = []
    derivation_triggered = False
    steric_program_seen = False
    isoform_conversion_policy = program_rules._splice_modulation_isoform_conversion_policy(
        structured_goal,
        raw_programs if isinstance(raw_programs, list) else None,
    )

    if isinstance(raw_programs, list):
        for program in raw_programs:
            if not isinstance(program, dict):
                continue
            program_copy = deepcopy(program)
            if program_rules._program_modality(program_copy) != "steric":
                updated_programs.append(program_copy)
                continue
            steric_program_seen = True
            policy = program_rules._steric_targeting_policy(program_copy, fallback_goal=structured_goal)
            if (
                not policy
                and not program_rules._steric_program_has_explicit_region_fields(program_copy)
                and design_jobs._design_request_requires_splice_eval(program_copy, fallback_goal=structured_goal)
            ):
                policy = "default_exploratory"
                program_copy["targeting_policy"] = policy
            if policy == "default_exploratory":
                from ..delegated_site_choice import saved_delegation
                derived_programs, derivation_meta = exploratory._derive_exploratory_steric_programs(
                    structured_goal=structured_goal,
                    base_program=program_copy,
                    delegated_site_choice=saved_delegation(payload, raw_programs),
                )
                if derived_programs:
                    updated_programs.extend(derived_programs)
                    derived_program_count += len(derived_programs)
                    derivation_triggered = True
                    derivations.append(
                        {
                            **derivation_meta,
                            "source_program_id": str(program_copy.get("program_id") or "").strip() or None,
                        }
                    )
                    continue
                if derivation_meta.get("status") == "unresolved_named_route_scope":
                    unresolved_named_routes.append(deepcopy(derivation_meta))
            updated_programs.append(program_copy)

    top_level_policy = program_rules._steric_targeting_policy(None, fallback_goal=structured_goal)
    explicit_top_level_target = bool(
        stage_control._normalize_target_region(structured_goal.get("target_region"))
        or (isinstance(structured_goal.get("explicit_splice_targets"), list) and structured_goal.get("explicit_splice_targets"))
    )
    top_level_default_exploration = bool(
        not steric_program_seen
        and (
            top_level_policy == "default_exploratory"
            or (not explicit_top_level_target and stage_control._resolve_run_splice_eval(run_dir))
        )
    )
    if top_level_default_exploration:
        derived_programs, derivation_meta = exploratory._derive_exploratory_steric_programs(
            structured_goal=structured_goal,
            base_program=None,
        )
        if derived_programs:
            updated_programs.extend(derived_programs)
            derived_program_count += len(derived_programs)
            derivation_triggered = True
            derivations.append(derivation_meta)

    explicit_user_steric_scope = any(
        isinstance(program, dict)
        and program_rules._program_modality(program) == "steric"
        and (
            program_rules._steric_program_has_explicit_region_fields(program)
            or program_rules._steric_targeting_policy(program, fallback_goal=structured_goal) == "explicit_user_region"
        )
        for program in updated_programs
    )

    if isoform_conversion_policy.get("enabled"):
        if not any(
            isinstance(program, dict)
            and program_rules._program_modality(program) == "steric"
            and not program_rules._program_is_exploratory_steric(program)
            for program in updated_programs
        ):
            synthesized_program = program_rules._synthesize_top_level_explicit_steric_program(structured_goal)
            if synthesized_program is not None:
                updated_programs.append(synthesized_program)
                derivation_triggered = True
                explicit_user_steric_scope = True
        if (
            not explicit_user_steric_scope
            and not any(program_rules._program_is_exploratory_steric(program) for program in updated_programs)
        ):
            derived_programs, derivation_meta = exploratory._derive_exploratory_steric_programs(
                structured_goal=structured_goal,
                base_program=None,
            )
            if derived_programs:
                updated_programs.extend(derived_programs)
                derived_program_count += len(derived_programs)
                derivation_triggered = True
                derivations.append(
                    {
                        **derivation_meta,
                        "forced_by_isoform_conversion": True,
                        "priority": isoform_conversion_policy.get("priority"),
                    }
                )
        if updated_programs:
            exploratory_programs = [
                program for program in updated_programs if isinstance(program, dict) and program_rules._program_is_exploratory_steric(program)
            ]
            non_exploratory_programs = [
                program for program in updated_programs if isinstance(program, dict) and not program_rules._program_is_exploratory_steric(program)
            ]
            if exploratory_programs and non_exploratory_programs:
                if isoform_conversion_policy.get("priority") == "primary":
                    updated_programs = exploratory_programs + non_exploratory_programs
                else:
                    updated_programs = non_exploratory_programs + exploratory_programs

    if derivation_triggered:
        structured_goal["design_programs"] = updated_programs
        final_payload["design_programs"] = deepcopy(updated_programs)
        design_jobs._propagate_materialized_constraints_to_derived_programs(
            structured_goal=structured_goal,
            final_payload=final_payload,
            programs=updated_programs,
        )
        structured_goal["steric_exploration_plan"] = {
            "status": "derived",
            "derived_program_count": derived_program_count,
            "derivations": derivations,
        }
        if isoform_conversion_policy.get("enabled"):
            structured_goal["steric_exploration_plan"]["isoform_conversion_policy"] = deepcopy(isoform_conversion_policy)
        from ..exploratory_variant import variant_window_check, variant_window_note
        variant_coverage = variant_window_check(structured_goal)
        if variant_coverage:
            from ..runtime_warnings import emit_warning
            structured_goal["steric_exploration_plan"]["variant_coverage"] = variant_coverage
            for message in variant_window_note(structured_goal):
                emit_warning(message, category="Variant coverage")
        final_payload["steric_exploration_plan"] = deepcopy(structured_goal["steric_exploration_plan"])
        if any(item.get("anchor_review") for item in derivations):
            from ..exploratory_protection import coverage_note
            from ..runtime_warnings import emit_warning
            for message in coverage_note(structured_goal):
                emit_warning(message, category="Preservation checks")
    else:
        reason = "explicit_user_regions"
        if not stage_control._resolve_run_splice_eval(run_dir):
            reason = "splice_exploration_not_required"
        elif not explicit_top_level_target and not raw_programs:
            reason = "splice_site_candidates_unavailable"
        plan = {
            "status": "skipped",
            "reason": reason,
            "derived_program_count": 0,
        }
        if isoform_conversion_policy.get("enabled"):
            plan["isoform_conversion_policy"] = deepcopy(isoform_conversion_policy)
        structured_goal["steric_exploration_plan"] = plan
        final_payload["steric_exploration_plan"] = deepcopy(plan)
        if isinstance(raw_programs, list):
            structured_goal["design_programs"] = updated_programs
            final_payload["design_programs"] = deepcopy(updated_programs)

    gapmer_plan = program_rules._ensure_splice_switch_gapmer_programs(structured_goal, final_payload)
    if gapmer_plan.get("enabled"):
        exploration_plan = (
            structured_goal.get("steric_exploration_plan")
            if isinstance(structured_goal.get("steric_exploration_plan"), dict)
            else {}
        )
        if exploration_plan:
            exploration_plan["splice_switch_gapmer_plan"] = deepcopy(gapmer_plan)
            structured_goal["steric_exploration_plan"] = exploration_plan
            final_payload["steric_exploration_plan"] = deepcopy(exploration_plan)

    routed_programs = (
        structured_goal.get("design_programs")
        if isinstance(structured_goal.get("design_programs"), list)
        else updated_programs
    )
    route_collisions = exploratory._opposing_named_splice_route_collisions(
        structured_goal,
        routed_programs,
    )
    if unresolved_named_routes or route_collisions:
        route_integrity_review = {
            "status": "needs_clarification",
            "unresolved_named_routes": deepcopy(unresolved_named_routes),
            "opposing_route_anchor_collisions": deepcopy(route_collisions),
        }
        structured_goal["splice_route_integrity_review"] = deepcopy(
            route_integrity_review
        )
        final_payload["splice_route_integrity_review"] = deepcopy(
            route_integrity_review
        )
        exploration_plan = (
            structured_goal.get("steric_exploration_plan")
            if isinstance(structured_goal.get("steric_exploration_plan"), dict)
            else {}
        )
        exploration_plan["status"] = "needs_clarification"
        exploration_plan["route_integrity_review"] = deepcopy(route_integrity_review)
        structured_goal["steric_exploration_plan"] = exploration_plan
        final_payload["steric_exploration_plan"] = deepcopy(exploration_plan)
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

        current_task = task_results._current_task_payload(state)
        task_id = str(
            state.get("current_task_id") or current_task.get("task_id") or ""
        ).strip()
        if not task_id:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_derive_exploratory_steric_regions",
                stage_name="region_assembly",
                phase="tool_steric_targeting_failed",
                error_kind="splice_route_integrity_failed",
                error_message=(
                    "current design task is unavailable for splice-route clarification"
                ),
                details={"run_dir": run_dir},
            )

        from ..route_clarification import describe_mapping_problem

        return task_results._block_v2_task_for_clarification(
            state=state,
            state_path=state_path,
            tool_name="tool_derive_exploratory_steric_regions",
            run_dir=run_dir,
            task_id=task_id,
            missing_fields=[
                "context.structured_goal.splice_isoform_objectives",
                "context.structured_goal.design_programs",
            ],
            artifacts={"splice_route_integrity_review": route_integrity_review},
            clarification_kind="isoform_transcript_scope",
            restart_stage="intake",
            **describe_mapping_problem(unresolved_named_routes, route_collisions),
        )

    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_derive_exploratory_steric_regions",
        status="steric_targeting_ready",
        phase="steric_targeting_ready",
        message="Steric targeting plan prepared.",
        snapshot_reason="tool_steric_targeting_complete",
        extra={
            "steric_exploration_plan": final_payload.get("steric_exploration_plan"),
            "derived_programs": derived_program_count,
        },
    )


@function_tool
def tool_build_steric_regions(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic region tool: build steric target regions and persist steric BED artifacts."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_build_steric_regions",
        stage_name="region_assembly",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="region_assembly",
        invalidation_default_summary="Steric-region rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    if not stage_control._resolve_intent_steric(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_build_steric_regions",
            run_dir=run_dir,
            status="steric_regions_ready",
            phase="steric_regions_ready",
            snapshot_reason="tool_steric_regions_skipped",
            message="Steric branch not required for this run; skipping region build.",
            extra={"skipped": True},
        )
    markers = stage_control._artifact_markers_for_run(run_dir)
    if markers.get("has_steric_rows") and not force_stage:
        existing_context = tiling_tools._load_goal_context_from_run_dir(run_dir)
        existing_final_payload = existing_context["final_payload"]
        existing_structured_goal = existing_context["structured_goal"]
        existing_jobs = design_jobs._get_design_jobs(existing_final_payload, "steric")
        expected_programs = program_rules._design_programs(existing_structured_goal, "steric")
        existing_preflight = (
            existing_final_payload.get("cross_species_preflight")
            if isinstance(existing_final_payload.get("cross_species_preflight"), dict)
            else {}
        )
        cross_species_preflight_complete = str(existing_preflight.get("status") or "").strip().lower() in {
            "complete",
            "user_resolved_ortholog_selection",
            "verified_no_ortholog",
        }
        can_skip_existing = (
            not ortholog_selection._cross_species_required(None, existing_structured_goal)
            or cross_species_preflight_complete
        )
        if can_skip_existing and existing_jobs and (not expected_programs or len(existing_jobs) >= len(expected_programs)):
            return stage_control._finish_stage_idempotent(
                state=state,
                state_path=state_path,
                tool_name="tool_build_steric_regions",
                run_dir=run_dir,
                status="steric_regions_ready",
                phase="steric_regions_ready",
                snapshot_reason="tool_steric_regions_idempotent",
                message="Steric regions already exist; skipping rerun.",
            )

    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    if not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_steric_regions",
            stage_name="region_assembly",
            phase="tool_steric_regions_failed",
            error_kind="tool_steric_regions_failed",
            error_message="structured_goal_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    if goal_preparation._restore_design_objective_preseed_to_payload(
        structured_goal,
        final_payload,
        state.get("design_objective_preseed"),
    ):
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    runtime = runtime_services._goal_runtime_module()
    if ortholog_selection._cross_species_required(None, structured_goal):
        requested_species_fn = getattr(runtime, "_cross_species_requested_species", None)
        target_resolver = getattr(runtime, "_resolve_cross_species_gene_targets", None)
        requested_species = requested_species_fn(structured_goal) if callable(requested_species_fn) else []
        if not callable(target_resolver) or len(requested_species) <= 1:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_build_steric_regions",
                stage_name="region_assembly",
                phase="tool_steric_regions_failed",
                error_kind="tool_steric_regions_failed",
                error_message="cross_species_target_resolver_unavailable",
                details={"run_dir": run_dir, "requested_species": requested_species},
            )
        targets = target_resolver(structured_goal, requested_species)
        structured_goal["cross_species_targets"] = deepcopy(targets)
        final_payload["cross_species_targets"] = deepcopy(targets)
        ambiguous_targets = ortholog_selection._cross_species_ambiguous_ortholog_targets(targets)
        if ambiguous_targets:
            structured_goal["pending_cross_species_ortholog_confirmations"] = deepcopy(ambiguous_targets)
            final_payload["pending_cross_species_ortholog_confirmations"] = deepcopy(ambiguous_targets)
            preflight = {
                "status": "ortholog_selection_required",
                "requested_species": requested_species,
                "ambiguous_ortholog_species": [
                    str(item.get("species") or "").strip()
                    for item in ambiguous_targets
                    if str(item.get("species") or "").strip()
                ],
                "targets": deepcopy(targets),
                "pending_cross_species_ortholog_confirmations": deepcopy(ambiguous_targets),
            }
            structured_goal["cross_species_preflight"] = deepcopy(preflight)
            final_payload["cross_species_preflight"] = deepcopy(preflight)
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            clarification_payload = ortholog_selection._cross_species_ortholog_clarification_payload(
                structured_goal,
                ambiguous_targets,
            )
            task_id = str(state.get("current_task_id") or "").strip()
            return task_results._block_v2_task_for_clarification(
                state=state,
                state_path=state_path,
                tool_name="tool_build_steric_regions",
                run_dir=run_dir,
                task_id=task_id or "design_new_asos",
                questions=clarification_payload["questions"],
                reason=clarification_payload["reason"],
                missing_fields=["cross_species_ortholog_selection"],
                artifacts={"cross_species_preflight": preflight},
                clarification_kind=clarification_payload["kind"],
                restart_stage=clarification_payload["restart_stage"],
                context=clarification_payload["context"],
                why_this_matters=clarification_payload["why_this_matters"],
                recommendation=clarification_payload["recommendation"],
                suggested_answers=clarification_payload["suggested_answers"],
            )
        resolution_errors = {
            species_key: str(target.get("error") or "target_resolution_failed")
            for species_key, target in targets.items()
            if isinstance(target, dict) and str(target.get("status") or "").strip().lower() == "error"
        }
        if resolution_errors:
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_build_steric_regions",
                stage_name="region_assembly",
                phase="tool_steric_regions_failed",
                error_kind="tool_steric_regions_failed",
                error_message="cross_species_target_resolution_failed",
                details={"run_dir": run_dir, "species_errors": resolution_errors},
            )
        no_ortholog_species = [
            species_key
            for species_key, target in targets.items()
            if isinstance(target, dict) and str(target.get("status") or "").strip().lower() == "no_ortholog"
        ]
        preflight = {
            "status": "verified_no_ortholog" if no_ortholog_species else "complete",
            "requested_species": requested_species,
            "verified_no_ortholog_species": no_ortholog_species,
            "targets": deepcopy(targets),
        }
        structured_goal["cross_species_preflight"] = deepcopy(preflight)
        final_payload["cross_species_preflight"] = deepcopy(preflight)
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    ensure_isoforms = getattr(runtime, "_ensure_isoform_transcripts_for_target_region", None)
    if callable(ensure_isoforms):
        try:
            ensure_isoforms(structured_goal, final_payload)
        except TypeError:
            try:
                ensure_isoforms(structured_goal)
            except Exception:
                pass
        except Exception:
            pass
    design_jobs._refresh_empty_exon_region_constraints(
        runtime=runtime,
        structured_goal=structured_goal,
        final_payload=final_payload,
        run_dir=run_dir,
    )
    make_rows = getattr(runtime, "_make_steric_bed_rows", None)
    if not callable(make_rows):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_steric_regions",
            stage_name="region_assembly",
            phase="tool_steric_regions_failed",
            error_kind="tool_steric_regions_failed",
            error_message="runtime_make_steric_bed_rows_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    aggregate_row_error = ""
    try:
        steric_rows = make_rows(structured_goal)
    except Exception as exc:
        steric_rows = []
        aggregate_row_error = str(exc)
    steric_rows = design_jobs._normalize_region_rows(steric_rows)

    steric_design_programs = program_rules._design_programs(structured_goal, "steric")
    build_steric_program_rows = getattr(runtime, "_build_steric_program_region_rows", None)
    steric_jobs_override: List[Dict[str, Any]] = []
    aggregate_program_rows: List[List[Any]] = []
    aggregate_constraint_meta: Dict[str, Any] = {}
    if steric_design_programs:
        for idx, program in enumerate(steric_design_programs, start=1):
            program_rows: List[List[Any]] = []
            program_meta: Dict[str, Any] = {}
            inline_region_rows = program.get("region_rows") if isinstance(program.get("region_rows"), list) else []
            if inline_region_rows:
                program_rows = inline_region_rows
                program_meta = {"sources": ["inline_region_rows"]}
            if callable(build_steric_program_rows):
                try:
                    built = build_steric_program_rows(structured_goal, program)
                except Exception:
                    built = None
                if not program_rows:
                    if isinstance(built, tuple):
                        if len(built) >= 1 and isinstance(built[0], list):
                            program_rows = built[0]
                        if len(built) >= 2 and isinstance(built[1], dict):
                            program_meta = built[1]
                elif isinstance(built, dict):
                    if isinstance(built.get("rows"), list):
                        program_rows = built.get("rows") or []
                    if isinstance(built.get("meta"), dict):
                        program_meta = built.get("meta") or {}
            if program_meta.get('error'):
                return checkpoint_store._tool_failure(
                    state=state, state_path=state_path, tool_name='tool_build_steric_regions',
                    stage_name='region_assembly', phase='tool_steric_regions_failed',
                    error_kind='tool_steric_regions_failed', error_message=program_meta['error'],
                    details={'program_id':program.get('program_id'), 'selection_meta':program_meta}, fatal=True)
            constrained_program_rows, constraint_meta = design_jobs._apply_shared_region_constraints(
                runtime=runtime,
                structured_goal=structured_goal,
                base_rows=program_rows,
                output_space="genomic",
                program=program,
                base_overlap_requirement=program_meta.get("tile_overlap_requirement") or "",
            )
            if constraint_meta.get("error"):
                return checkpoint_store._tool_failure(
                    state=state, state_path=state_path, tool_name="tool_build_steric_regions",
                    stage_name="region_assembly", phase="tool_steric_regions_failed",
                    error_kind="tool_steric_regions_failed", error_message=constraint_meta["error"],
                    details={"program_id": program.get("program_id"), "region_constraints": constraint_meta},
                    fatal=True,
                )
            if constraint_meta:
                program_meta = dict(program_meta)
                program_meta["region_constraints"] = constraint_meta
            label = str(program.get("label") or program.get("objective") or program.get("program_id") or f"steric_goal_{idx:02d}").strip()
            safe_region_label = exploratory._slugify_job_id(
                str(program.get("program_id") or label or f"steric_goal_{idx:02d}"),
                "steric_region",
            )
            normalized_program_rows = design_jobs._sanitize_region_rows_for_tiling(
                constrained_program_rows,
                prefix="steric_region",
                label_override=safe_region_label,
            )
            normalized_program_rows = design_jobs._dedupe_region_rows(normalized_program_rows)
            constraint_applied = bool((constraint_meta or {}).get("constraint_count"))
            allow_full_copy = False
            if not normalized_program_rows and not constraint_applied and len(steric_design_programs) == 1 and steric_rows:
                normalized_program_rows = design_jobs._sanitize_region_rows_for_tiling(
                    steric_rows,
                    prefix="steric_region",
                    label_override=safe_region_label,
                )
                normalized_program_rows = design_jobs._dedupe_region_rows(normalized_program_rows)
            elif not normalized_program_rows and not constraint_applied:
                allow_full_copy = True
                program_meta = dict(program_meta)
                program_meta["fallback"] = "full_copy"
            elif not normalized_program_rows and constraint_applied:
                program_meta = dict(program_meta)
                program_meta["constraint_exhausted"] = True
            if normalized_program_rows:
                aggregate_program_rows.extend(normalized_program_rows)
            job_tile_filter_rows = design_jobs._normalize_region_rows((constraint_meta or {}).get("tile_filter_rows"))
            if not job_tile_filter_rows and normalized_program_rows:
                job_tile_filter_rows = list(normalized_program_rows)
            job_tile_overlap_requirement = (
                str((constraint_meta or {}).get("tile_overlap_requirement") or "").strip().lower()
                or str(program_meta.get('tile_overlap_requirement') or '').strip().lower()
                or str(program.get("aso_overlap_requirement") or structured_goal.get("aso_overlap_requirement") or "").strip().lower()
                or "any_overlap"
            )
            job_override = deepcopy(program)
            job_override.update(
                {
                    "job_id": str(program.get("program_id") or "").strip() or f"steric_goal_{idx:02d}",
                    "program_id": program.get("program_id"),
                    "label": label,
                    "objective": program.get("objective"),
                    "intent": program.get("intent"),
                    "desired_effect": program.get("desired_effect"),
                    "target_region": program.get("target_region"),
                    "run_splice_eval": _coerce_bool(program.get("run_splice_eval")),
                    "run_splice_router": _coerce_bool(program.get("run_splice_router")),
                    "site_kind": program.get("site_kind"),
                    "site_context": program.get("site_context"),
                    "targeting_policy": program_rules._normalize_steric_targeting_policy(
                        program.get("targeting_policy") or program.get("steric_targeting_policy")
                    ),
                    "candidate_sites": (
                        list(program.get("candidate_sites"))
                        if isinstance(program.get("candidate_sites"), list)
                        else []
                    ),
                    "routing_candidate_sites": (
                        list(program.get("routing_candidate_sites"))
                        if isinstance(program.get("routing_candidate_sites"), list)
                        else []
                    ),
                    "window_summaries": (
                        list(program.get("window_summaries"))
                        if isinstance(program.get("window_summaries"), list)
                        else []
                    ),
                    "notes": program.get("notes"),
                    "selection_meta": program_meta,
                    "tile_filter_rows": job_tile_filter_rows,
                    "tile_overlap_requirement": job_tile_overlap_requirement,
                    "region_rows": normalized_program_rows,
                    "allow_full_copy": allow_full_copy,
                }
            )
            steric_jobs_override.append(job_override)
        steric_jobs_override = design_jobs._collapse_redundant_steric_jobs(steric_jobs_override)
        aggregate_program_rows = [
            row
            for job in steric_jobs_override
            for row in design_jobs._normalize_region_rows(job.get("region_rows"))
        ]

    # When design-program steric jobs are present, their rows define the
    # executable steric search space. Falling back to aggregate steric rows
    # here would silently broaden a constrained or exhausted
    # program-level request into an unconstrained exploratory run.
    aggregate_base_rows = aggregate_program_rows if steric_design_programs else steric_rows
    if not steric_design_programs:
        aggregate_base_rows, aggregate_constraint_meta = design_jobs._apply_shared_region_constraints(
            runtime=runtime,
            structured_goal=structured_goal,
            base_rows=aggregate_base_rows,
            output_space="genomic",
            program=None,
        )
    aggregate_steric_rows = design_jobs._dedupe_region_rows(
        design_jobs._sanitize_region_rows_for_tiling(
            aggregate_base_rows,
            prefix="steric_region",
        )
    )
    if not aggregate_steric_rows:
        exhausted_by_constraints = bool(
            steric_jobs_override
            and any(
                isinstance((job.get("selection_meta") or {}).get("region_constraints"), dict)
                and int(((job.get("selection_meta") or {}).get("region_constraints") or {}).get("constraint_count") or 0) > 0
                for job in steric_jobs_override
                if isinstance(job, dict)
            )
        )
        if exhausted_by_constraints:
            alert = "Steric region constraints exhausted the requested steric search space; no steric regions remain."
            structured_goal["steric_constraints_exhausted"] = True
            final_payload["steric_constraints_exhausted"] = True
            structured_goal["steric_region_bed"] = {"rows": []}
            final_payload["steric_region_bed"] = {"rows": []}
            structured_goal["steric_bed"] = {"rows": []}
            final_payload["steric_bed"] = {"rows": []}
            design_jobs._ensure_design_jobs_metadata(
                run_dir=run_dir,
                structured_goal=structured_goal,
                final_payload=final_payload,
                modality="steric",
                rows=[],
                jobs_override=steric_jobs_override or None,
                allow_empty=True,
                empty_label="all_steric_targets",
            )
            chemistry_profiles._ensure_program_chemistry_profiles(
                structured_goal=structured_goal,
                final_payload=final_payload,
                modality="steric",
            )
            _register_pipeline_alert(structured_goal, final_payload, alert)
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return stage_control._promote_atomic_status(
                state_path=state_path,
                tool_name="tool_build_steric_regions",
                status="steric_regions_ready",
                phase="steric_regions_ready",
                message="Steric constraints exhausted the available search space; continuing without steric regions.",
                snapshot_reason="tool_steric_regions_constraint_exhausted",
                extra={"steric_rows": 0, "constraints_exhausted": True},
            )
        if _has_splice_objective_signal(structured_goal) and steric_design_programs:
            task_id = str(state.get("current_task_id") or "").strip()
            if not task_id:
                request_envelope = state.get("request_envelope") if isinstance(state.get("request_envelope"), dict) else {}
                for task in request_envelope.get("tasks") or []:
                    if not isinstance(task, dict):
                        continue
                    if task_dependencies._normalize_task_type_value(task.get("task_type")) == "design_new_asos":
                        task_id = str(task.get("task_id") or "").strip()
                        if task_id:
                            break
            return task_results._block_v2_task_for_clarification(
                state=state,
                state_path=state_path,
                tool_name="tool_build_steric_regions",
                run_dir=run_dir,
                task_id=task_id or "design_new_asos",
                questions=[
                    "I could not derive splice-site target coordinates for this steric splice-design request. Please provide a transcript/isoform ID or explicit genomic coordinates for the target exon or splice junction."
                ],
                reason="splice_site_coordinates_missing",
                missing_fields=["splice_site_coordinates_missing"],
                clarification_kind="target_region",
                restart_stage="resolution",
                context="Steric splice-switching ASO design needs concrete target windows before tiling can run.",
            )
        details: Dict[str, Any] = {"run_dir": run_dir}
        if aggregate_row_error:
            details["aggregate_row_error"] = aggregate_row_error
        if steric_design_programs:
            details["steric_design_program_count"] = len(steric_design_programs)
        if aggregate_constraint_meta:
            details["region_constraints"] = aggregate_constraint_meta
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_steric_regions",
            stage_name="region_assembly",
            phase="tool_steric_regions_failed",
            error_kind="tool_steric_regions_failed",
            error_message="steric_regions_missing",
            details=details,
        )
    structured_goal["steric_region_bed"] = {"rows": aggregate_steric_rows}
    final_payload["steric_region_bed"] = {"rows": aggregate_steric_rows}
    structured_goal["steric_bed"] = {"rows": aggregate_steric_rows}
    final_payload["steric_bed"] = {"rows": aggregate_steric_rows}
    structured_goal.pop("steric_constraints_exhausted", None)
    final_payload.pop("steric_constraints_exhausted", None)
    if aggregate_constraint_meta:
        structured_goal["steric_region_constraints"] = aggregate_constraint_meta
        final_payload["steric_region_constraints"] = deepcopy(aggregate_constraint_meta)
    design_jobs._ensure_design_jobs_metadata(
        run_dir=run_dir,
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
        rows=aggregate_steric_rows,
        jobs_override=steric_jobs_override or None,
        allow_empty=False,
        empty_label="all_steric_targets",
    )
    chemistry_profiles._ensure_program_chemistry_profiles(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
    )
    write_steric_bed = getattr(runtime, "_write_steric_bed", None)
    if callable(write_steric_bed):
        try:
            write_steric_bed(aggregate_steric_rows, run_dir)
        except Exception:
            pass

    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_build_steric_regions",
        status="steric_regions_ready",
        phase="steric_regions_ready",
        message="Steric regions assembled.",
        snapshot_reason="tool_steric_regions_complete",
        extra={"steric_rows": len(aggregate_steric_rows)},
    )


@function_tool
def tool_build_gapmer_regions(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic region tool: build and persist cDNA-mapped gapmer region filters."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_build_gapmer_regions",
        stage_name="region_assembly",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="region_assembly",
        invalidation_default_summary="Gapmer region rerun requested; downstream outputs invalidated.",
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
    program_rules._ensure_splice_switch_gapmer_programs(structured_goal, final_payload)
    stale_skip_summary = design_jobs._mark_unresolved_splice_switch_gapmer_jobs_skipped(structured_goal, final_payload)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    if not stage_control._resolve_intent_knockdown(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_build_gapmer_regions",
            run_dir=run_dir,
            status="gapmer_regions_ready",
            phase="gapmer_regions_ready",
            snapshot_reason="tool_gapmer_regions_skipped",
            message="Gapmer branch not required for this run; skipping region build.",
            extra={"skipped": True, **stale_skip_summary},
        )
    runtime = runtime_services._goal_runtime_module()
    if ortholog_selection._cross_species_required(None, structured_goal):
        requested_species_fn = getattr(runtime, "_cross_species_requested_species", None)
        target_resolver = getattr(runtime, "_resolve_cross_species_gene_targets", None)
        requested_species = requested_species_fn(structured_goal) if callable(requested_species_fn) else []
        if callable(target_resolver) and requested_species:
            targets = target_resolver(structured_goal, requested_species)
            structured_goal["cross_species_targets"] = deepcopy(targets)
            final_payload["cross_species_targets"] = deepcopy(targets)
            ambiguous_targets = ortholog_selection._cross_species_ambiguous_ortholog_targets(targets)
            if ambiguous_targets:
                structured_goal["pending_cross_species_ortholog_confirmations"] = deepcopy(ambiguous_targets)
                final_payload["pending_cross_species_ortholog_confirmations"] = deepcopy(ambiguous_targets)
                preflight = {
                    "status": "ortholog_selection_required",
                    "requested_species": requested_species,
                    "ambiguous_ortholog_species": [
                        str(item.get("species") or "").strip()
                        for item in ambiguous_targets
                        if str(item.get("species") or "").strip()
                    ],
                    "targets": deepcopy(targets),
                    "pending_cross_species_ortholog_confirmations": deepcopy(ambiguous_targets),
                }
                structured_goal["cross_species_preflight"] = deepcopy(preflight)
                final_payload["cross_species_preflight"] = deepcopy(preflight)
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
                clarification_payload = ortholog_selection._cross_species_ortholog_clarification_payload(
                    structured_goal,
                    ambiguous_targets,
                )
                task_id = str(state.get("current_task_id") or "").strip()
                if not task_id:
                    request_envelope = state.get("request_envelope") if isinstance(state.get("request_envelope"), dict) else {}
                    for task in request_envelope.get("tasks") or []:
                        if not isinstance(task, dict):
                            continue
                        if task_dependencies._normalize_task_type_value(task.get("task_type")) == "design_new_asos":
                            task_id = str(task.get("task_id") or "").strip()
                            if task_id:
                                break
                return task_results._block_v2_task_for_clarification(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_build_gapmer_regions",
                    run_dir=run_dir,
                    task_id=task_id or "design_new_asos",
                    questions=clarification_payload["questions"],
                    reason=clarification_payload["reason"],
                    missing_fields=["cross_species_ortholog_selection"],
                    artifacts={"cross_species_preflight": preflight},
                    clarification_kind=clarification_payload["kind"],
                    restart_stage=clarification_payload["restart_stage"],
                    context=clarification_payload["context"],
                    why_this_matters=clarification_payload["why_this_matters"],
                    recommendation=clarification_payload["recommendation"],
                    suggested_answers=clarification_payload["suggested_answers"],
                )
            resolution_errors = {
                species_key: str(target.get("error") or "target_resolution_failed")
                for species_key, target in targets.items()
                if isinstance(target, dict) and str(target.get("status") or "").strip().lower() == "error"
            }
            if resolution_errors:
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_build_gapmer_regions",
                    stage_name="region_assembly",
                    phase="tool_gapmer_regions_failed",
                    error_kind="tool_gapmer_regions_failed",
                    error_message="cross_species_target_resolution_failed",
                    details={"run_dir": run_dir, "species_errors": resolution_errors},
                )
            no_ortholog_species = [
                species_key
                for species_key, target in targets.items()
                if isinstance(target, dict) and str(target.get("status") or "").strip().lower() == "no_ortholog"
            ]
            if no_ortholog_species:
                programs = program_rules._effective_gapmer_design_programs(structured_goal)
                jobs_override = [
                    {
                        "job_id": str(program.get("program_id") or f"gapmer_no_ortholog_{idx:02d}"),
                        "program_id": program.get("program_id"),
                        "label": str(program.get("label") or program.get("objective") or "gapmer target"),
                        "modality": "gapmer",
                        "region_rows": [],
                        "empty_reason_code": "verified_no_ortholog",
                        "status": "skipped",
                        "skipped": True,
                        "reason": (
                            "No orthologous target gene was found by Ensembl homology resolution in: "
                            + ", ".join(no_ortholog_species)
                        ),
                        "selection_meta": {
                            "selection_source": "cross_species_preflight",
                            "verified_no_ortholog_species": no_ortholog_species,
                        },
                    }
                    for idx, program in enumerate(programs, start=1)
                ]
                if not jobs_override:
                    jobs_override = [
                        {
                            "job_id": "gapmer_no_ortholog",
                            "label": "Cross-species gapmer target",
                            "modality": "gapmer",
                            "region_rows": [],
                            "empty_reason_code": "verified_no_ortholog",
                            "status": "skipped",
                            "skipped": True,
                            "reason": (
                                "No orthologous target gene was found by Ensembl homology resolution in: "
                                + ", ".join(no_ortholog_species)
                            ),
                            "selection_meta": {"selection_source": "cross_species_preflight"},
                        }
                    ]
                design_jobs._ensure_design_jobs_metadata(
                    run_dir=run_dir,
                    structured_goal=structured_goal,
                    final_payload=final_payload,
                    modality="gapmer",
                    rows=[],
                    jobs_override=jobs_override,
                    allow_empty=True,
                    empty_label="cross_species_no_ortholog",
                )
                preflight = {
                    "status": "verified_no_ortholog",
                    "requested_species": requested_species,
                    "verified_no_ortholog_species": no_ortholog_species,
                    "targets": deepcopy(targets),
                }
                structured_goal["cross_species_preflight"] = deepcopy(preflight)
                final_payload["cross_species_preflight"] = deepcopy(preflight)
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
                return stage_control._promote_atomic_status(
                    state_path=state_path,
                    tool_name="tool_build_gapmer_regions",
                    status="gapmer_regions_ready",
                    phase="gapmer_regions_ready",
                    message="Cross-species gapmer design has no orthologous target gene.",
                    snapshot_reason="tool_gapmer_regions_no_ortholog",
                    extra=preflight,
                )
    ensure_isoforms = getattr(runtime, "_ensure_isoform_transcripts_for_knockdown", None)
    isoform_resolution_error = ""
    if callable(ensure_isoforms):
        try:
            ensure_isoforms(structured_goal)
        except Exception as exc:
            isoform_resolution_error = f"{exc.__class__.__name__}: {exc}"
    ensure_declared = getattr(runtime, "_ensure_isoform_transcripts_for_target_region", None)
    if not isoform_resolution_error and callable(ensure_declared):
        try:
            ensure_declared(structured_goal, final_payload)
        except Exception as exc:
            isoform_resolution_error = f"{exc.__class__.__name__}: {exc}"
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if isoform_resolution_error:
        final_payload["knockdown_isoform_catalog"] = deepcopy(
            structured_goal.get("knockdown_isoform_catalog")
            if isinstance(structured_goal.get("knockdown_isoform_catalog"), dict)
            else {}
        )
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_gapmer_regions",
            stage_name="region_assembly",
            phase="tool_gapmer_regions_failed",
            error_kind="tool_gapmer_regions_failed",
            error_message="isoform_transcripts_incomplete",
            details={
                "run_dir": run_dir,
                "isoform_resolution_error": isoform_resolution_error,
                "loaded_transcript_count": len(isoform_transcripts) if isinstance(isoform_transcripts, dict) else 0,
                "retryable_external_service": True,
                "external_service": "ensembl",
            },
        )
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_gapmer_regions",
            stage_name="region_assembly",
            phase="tool_gapmer_regions_failed",
            error_kind="tool_gapmer_regions_failed",
            error_message="isoform_transcripts_missing",
            details={
                "run_dir": run_dir,
                "isoform_resolution_error": isoform_resolution_error or None,
            },
        )

    clarification = report_tools._prepare_exon_identity_for_execution(state_path, run_dir, payload, structured_goal, final_payload)
    if clarification:
        return clarification

    all_transcripts_full = structured_goal.get("all_transcripts_full")
    if not isinstance(all_transcripts_full, dict) or not all_transcripts_full:
        loader = getattr(runtime, "_load_all_transcripts_for_gene", None)
        if callable(loader):
            try:
                loaded = loader(structured_goal)
            except Exception:
                loaded = None
            if isinstance(loaded, dict) and loaded:
                all_transcripts_full = loaded
                structured_goal["all_transcripts_full"] = loaded
                final_payload["all_transcripts_full"] = list(loaded.keys())
    selector = getattr(runtime, "_select_primary_transcript", None)
    if not callable(selector):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_gapmer_regions",
            stage_name="region_assembly",
            phase="tool_gapmer_regions_failed",
            error_kind="tool_gapmer_regions_failed",
            error_message="primary_transcript_selector_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    transcript_id, iso_label_primary = selector(structured_goal, all_transcripts_full)
    design_jobs._refresh_empty_exon_region_constraints(
        runtime=runtime,
        structured_goal=structured_goal,
        final_payload=final_payload,
        run_dir=run_dir,
        isoform_transcripts=isoform_transcripts,
        iso_label_primary=iso_label_primary,
    )
    collector = getattr(runtime, "_collect_gapmer_region_rows", None)
    if not callable(collector):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_gapmer_regions",
            stage_name="region_assembly",
            phase="tool_gapmer_regions_failed",
            error_kind="tool_gapmer_regions_failed",
            error_message="gapmer_region_collector_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    gapmer_region_rows, gapmer_region_meta = collector(structured_goal, isoform_transcripts, iso_label_primary)
    if not isinstance(gapmer_region_rows, list):
        gapmer_region_rows = []
    if not isinstance(gapmer_region_meta, dict):
        gapmer_region_meta = {}
    gapmer_design_programs = program_rules._effective_gapmer_design_programs(structured_goal)
    gapmer_only = (
        not program_rules._design_programs(structured_goal, "steric")
        and str(structured_goal.get("intent") or "").strip().lower() == "knockdown"
        and _coerce_bool(structured_goal.get("run_splice_router")) is False
        and _coerce_bool(structured_goal.get("run_splice_eval")) is False
    )
    if gapmer_only and not gapmer_design_programs:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_build_gapmer_regions",
            stage_name="region_assembly",
            phase="tool_gapmer_regions_failed",
            error_kind="tool_gapmer_regions_failed",
            error_message="executable_gapmer_design_program_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    gapmer_jobs_override: List[Dict[str, Any]] = []
    build_gapmer_program_rows = getattr(runtime, "_build_gapmer_program_region_rows", None)
    aggregate_program_rows: List[List[Any]] = []
    aggregate_sources: Set[str] = set()
    aggregate_constraint_meta: Dict[str, Any] = {}
    if gapmer_design_programs:
        for idx, program in enumerate(gapmer_design_programs, start=1):
            program_rows: List[List[Any]] = []
            program_meta: Dict[str, Any] = {}
            if callable(build_gapmer_program_rows):
                try:
                    built = build_gapmer_program_rows(structured_goal, isoform_transcripts, iso_label_primary, program)
                except Exception:
                    built = None
                if isinstance(built, tuple):
                    if len(built) >= 1 and isinstance(built[0], list):
                        program_rows = built[0]
                    if len(built) >= 2 and isinstance(built[1], dict):
                        program_meta = built[1]
                elif isinstance(built, dict):
                    if isinstance(built.get("rows"), list):
                        program_rows = built.get("rows") or []
                    if isinstance(built.get("meta"), dict):
                        program_meta = built.get("meta") or {}
            if program_meta.get("error"):
                return checkpoint_store._tool_failure(
                    state=state, state_path=state_path, tool_name="tool_build_gapmer_regions",
                    stage_name="region_assembly", phase="tool_gapmer_regions_failed",
                    error_kind="tool_gapmer_regions_failed", error_message=str(program_meta["error"]),
                    details={"run_dir": run_dir, "program_id": program.get("program_id"),
                             "junction_resolution": program_meta},
                )
            constrained_program_rows, constraint_meta = design_jobs._apply_shared_region_constraints(
                runtime=runtime,
                structured_goal=structured_goal,
                base_rows=program_rows,
                output_space="cdna",
                program=program,
                base_overlap_requirement=program_meta.get("tile_overlap_requirement") or "",
            )
            if constraint_meta.get("error"):
                return checkpoint_store._tool_failure(
                    state=state, state_path=state_path, tool_name="tool_build_gapmer_regions",
                    stage_name="region_assembly", phase="tool_gapmer_regions_failed",
                    error_kind="tool_gapmer_regions_failed", error_message=constraint_meta["error"],
                    details={"program_id": program.get("program_id"), "region_constraints": constraint_meta},
                )
            if constraint_meta:
                program_meta = dict(program_meta)
                program_meta["region_constraints"] = constraint_meta
            normalized_program_rows = design_jobs._normalize_region_rows(constrained_program_rows)
            constraint_applied = bool((constraint_meta or {}).get("constraint_count"))
            if not normalized_program_rows and not constraint_applied and len(gapmer_design_programs) == 1 and gapmer_region_rows:
                normalized_program_rows = design_jobs._normalize_region_rows(gapmer_region_rows)
                if gapmer_region_meta:
                    program_meta = dict(gapmer_region_meta)
            if normalized_program_rows:
                aggregate_program_rows.extend(normalized_program_rows)
            sources = program_meta.get("sources")
            if isinstance(sources, list):
                aggregate_sources.update(str(item) for item in sources if str(item).strip())
            label = str(program.get("label") or program.get("objective") or program.get("program_id") or f"gapmer_goal_{idx:02d}").strip()
            job_tile_filter_rows = (
                list((constraint_meta or {}).get("tile_filter_rows"))
                if isinstance((constraint_meta or {}).get("tile_filter_rows"), list)
                else []
            )
            if not job_tile_filter_rows and normalized_program_rows:
                job_tile_filter_rows = list(normalized_program_rows)
            job_tile_overlap_requirement = (
                str((constraint_meta or {}).get("tile_overlap_requirement") or "").strip().lower()
                or str(program_meta.get("tile_overlap_requirement") or "").strip().lower()
                or "any_overlap"
            )
            gapmer_jobs_override.append(
                {
                    "job_id": str(program.get("program_id") or "").strip() or f"gapmer_goal_{idx:02d}",
                    "program_id": program.get("program_id"),
                    "label": label,
                    "objective": program.get("objective"),
                    "intent": program.get("intent"),
                    "isoform_label": program.get("isoform_label"),
                    "target_region": program.get("target_region"),
                    "notes": program.get("notes"),
                    "selection_meta": {
                        **program_meta,
                        "program_id": program.get("program_id"),
                        "selection_source": program.get("selection_source"),
                        "isoform_label": program.get("isoform_label"),
                        "gapmer_uniqueness_mode": program.get("gapmer_uniqueness_mode"),
                        "gapmer_target_role": program.get("gapmer_target_role"),
                    },
                    "tile_filter_rows": (
                        job_tile_filter_rows
                    ),
                    "tile_overlap_requirement": job_tile_overlap_requirement,
                    "region_rows": normalized_program_rows,
                }
            )
    else:
        gapmer_region_rows, aggregate_constraint_meta = design_jobs._apply_shared_region_constraints(
            runtime=runtime,
            structured_goal=structured_goal,
            base_rows=gapmer_region_rows,
            output_space="cdna",
            program=None,
        )
    materialized_constraints = (
        structured_goal.get("materialized_region_constraints")
        if isinstance(structured_goal.get("materialized_region_constraints"), dict)
        else {}
    )
    global_constraints_present = bool(
        isinstance(materialized_constraints.get("global"), list)
        and materialized_constraints.get("global")
    )
    by_program_constraints = (
        materialized_constraints.get("by_program")
        if isinstance(materialized_constraints.get("by_program"), dict)
        else {}
    )
    gapmer_program_ids = {
        str(program.get("program_id") or "").strip()
        for program in gapmer_design_programs
        if isinstance(program, dict) and str(program.get("program_id") or "").strip()
    }
    gapmer_program_constraints_present = any(program_id in by_program_constraints for program_id in gapmer_program_ids)
    gapmer_constraint_requested = bool(global_constraints_present or gapmer_program_constraints_present)
    gapmer_region_required = bool(gapmer_region_meta.get("sources") or gapmer_constraint_requested)
    register_pipeline_alert = getattr(runtime, "_register_pipeline_alert", None)
    if gapmer_region_meta.get("sources"):
        structured_goal["gapmer_region_filter"] = gapmer_region_meta
        final_payload["gapmer_region_filter"] = gapmer_region_meta
        if gapmer_region_rows:
            structured_goal["gapmer_region_bed"] = {"rows": gapmer_region_rows}
            final_payload["gapmer_region_bed"] = {"rows": gapmer_region_rows}
    if gapmer_jobs_override:
        if aggregate_sources:
            aggregate_meta = dict(gapmer_region_meta) if gapmer_region_meta else {}
            aggregate_meta["sources"] = sorted(aggregate_sources)
            aggregate_meta["design_programs"] = [job.get("program_id") or job.get("label") for job in gapmer_jobs_override]
            final_payload["gapmer_region_filter"] = aggregate_meta
            structured_goal["gapmer_region_filter"] = aggregate_meta
        if aggregate_program_rows:
            final_payload["gapmer_region_bed"] = {"rows": aggregate_program_rows}
            structured_goal["gapmer_region_bed"] = {"rows": aggregate_program_rows}
    elif aggregate_constraint_meta:
        structured_goal["gapmer_region_filter"] = aggregate_constraint_meta
        final_payload["gapmer_region_filter"] = deepcopy(aggregate_constraint_meta)
        if gapmer_region_rows:
            structured_goal["gapmer_region_bed"] = {"rows": gapmer_region_rows}
            final_payload["gapmer_region_bed"] = {"rows": gapmer_region_rows}
    design_jobs._ensure_design_jobs_metadata(
        run_dir=run_dir,
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="gapmer",
        rows=aggregate_program_rows if gapmer_jobs_override else gapmer_region_rows,
        jobs_override=gapmer_jobs_override or None,
        allow_empty=True,
        empty_label=str(iso_label_primary or transcript_id or "full_transcript"),
    )
    chemistry_profiles._ensure_program_chemistry_profiles(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="gapmer",
    )
    final_payload["gapmer_primary_transcript_id"] = transcript_id
    final_payload["gapmer_primary_iso_label"] = iso_label_primary
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    effective_gapmer_region_rows = aggregate_program_rows if gapmer_jobs_override else gapmer_region_rows
    if gapmer_region_required and not effective_gapmer_region_rows:
        if isinstance(structured_goal.get("gapmer_region_filter"), dict):
            structured_goal["gapmer_region_filter"]["constraint_exhausted"] = True
        if isinstance(final_payload.get("gapmer_region_filter"), dict):
            final_payload["gapmer_region_filter"]["constraint_exhausted"] = True
        if callable(register_pipeline_alert):
            try:
                register_pipeline_alert(
                    structured_goal,
                    final_payload,
                    "Gapmer region constraints produced zero candidate regions; the gapmer branch will emit no tiles.",
                )
            except Exception:
                pass
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_build_gapmer_regions",
        status="gapmer_regions_ready",
        phase="gapmer_regions_ready",
        message="Gapmer regions assembled.",
        snapshot_reason="tool_gapmer_regions_complete",
        extra={
            "gapmer_region_rows": len(effective_gapmer_region_rows or []),
            "gapmer_region_required": gapmer_region_required,
            "primary_isoform": iso_label_primary,
        },
    )


def _build_steric_chemistry_groups(
    *,
    run_dir: str,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    bed_rows: List[List[Any]],
) -> List[Dict[str, Any]]:
    chemistry_profiles._ensure_program_chemistry_profiles(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
    )
    normalized_bed_rows = design_jobs._normalize_region_rows(bed_rows)
    jobs = design_jobs._get_design_jobs(final_payload, "steric")
    groups: Dict[str, Dict[str, Any]] = {}
    default_payload = chemistry_profiles._canonicalize_chemistry_payload(structured_goal.get("chemistry"), source_hint="goal_configured")
    if not default_payload:
        default_payload = chemistry_profiles._fallback_chemistry_payload("steric", structured_goal)

    for job in jobs:
        if design_jobs._design_job_is_skipped(job):
            continue
        payload = chemistry_profiles._canonicalize_chemistry_payload(job.get("chemistry")) or default_payload
        chemistry_profiles._assign_job_chemistry(job, payload)
        group_id = str(job.get("chemistry_group_id") or chemistry_profiles._chemistry_group_id(payload)).strip() or "steric_chemistry"
        group = groups.setdefault(
            group_id,
            {
                "group_id": group_id,
                "chemistry": deepcopy(payload),
                "chemistry_label": chemistry_profiles._normalized_chemistry_label(payload),
                "chemistry_platform": chemistry_profiles._chemistry_platform(payload),
                "chemistry_length": chemistry_profiles._chemistry_length(payload),
                "job_ids": [],
                "program_ids": [],
                "bed_rows": [],
                "output_dir": str(run_state._write_run_path(run_dir, "tiling", group_id)),
            },
        )
        job_id = str(job.get("job_id") or "").strip()
        if job_id and job_id not in group["job_ids"]:
            group["job_ids"].append(job_id)
        program_id = str(job.get("program_id") or "").strip()
        if program_id and program_id not in group["program_ids"]:
            group["program_ids"].append(program_id)
        region_rows = design_jobs._normalize_region_rows(job.get("region_rows"))
        if region_rows:
            group["bed_rows"].extend(region_rows)

    if not groups:
        group_id = chemistry_profiles._chemistry_group_id(default_payload) or "steric_chemistry"
        groups[group_id] = {
            "group_id": group_id,
            "chemistry": deepcopy(default_payload),
            "chemistry_label": chemistry_profiles._normalized_chemistry_label(default_payload),
            "chemistry_platform": chemistry_profiles._chemistry_platform(default_payload),
            "chemistry_length": chemistry_profiles._chemistry_length(default_payload),
            "job_ids": [],
            "program_ids": [],
            "bed_rows": list(normalized_bed_rows),
            "output_dir": str(run_state._write_run_path(run_dir, "tiling", group_id)),
        }

    group_list = list(groups.values())
    for group in group_list:
        group["bed_rows"] = design_jobs._dedupe_region_rows(group.get("bed_rows") or [])
        if not group["bed_rows"]:
            group["bed_rows"] = list(normalized_bed_rows)
    return group_list


def _annotate_tiles_json_rows(
    *,
    source_json_path: str,
    output_path: str,
    annotations: Dict[str, Any],
) -> Dict[str, Any]:
    source_path = Path(str(source_json_path or "")).expanduser()
    output_obj = Path(str(output_path or "")).expanduser()
    if not source_path.exists():
        return {"error": f"source_tiles_missing: {source_path}"}
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"tiles_json_read_failed: {exc}"}
    if not isinstance(payload, dict):
        return {"error": "tiles_json_invalid"}
    rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
    schema = payload.get("schema") if isinstance(payload.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}

    def _schema_type(value: Any) -> str:
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        return "string"

    normalized_annotations = {key: value for key, value in (annotations or {}).items() if value not in (None, "", [], {})}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key, value in normalized_annotations.items():
            row[key] = value
    for key, value in normalized_annotations.items():
        columns[key] = _schema_type(value)
    schema["columns"] = columns
    payload["schema"] = schema
    output_obj.parent.mkdir(parents=True, exist_ok=True)
    write_tile_table(output_obj, payload)
    return {"path": str(output_obj), "row_count": len([row for row in rows if isinstance(row, dict)])}


def _emit_steric_group_tiling_configs(
    *,
    run_dir: str,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    bed_rows: List[List[Any]],
) -> Dict[str, Any]:
    groups = _build_steric_chemistry_groups(
        run_dir=run_dir,
        structured_goal=structured_goal,
        final_payload=final_payload,
        bed_rows=bed_rows,
    )
    if not groups:
        return {"error": "steric_chemistry_groups_missing"}
    sample_name = str(structured_goal.get("gene_symbol") or "QUERY1")
    config_entries: List[Dict[str, Any]] = []
    for group in groups:
        try:
            tiling_config = emit_pipeline_config(
                structured_goal_json=json.dumps(structured_goal, ensure_ascii=False),
                bed_json=json.dumps({"rows": group.get("bed_rows") or []}, ensure_ascii=False),
                chemistry_json=json.dumps(group.get("chemistry") or {}, ensure_ascii=False),
                sample_name=sample_name,
                output_dir=str(group.get("output_dir") or str(run_state._write_run_path(run_dir, "tiling", group.get("group_id") or "chemistry"))),
            )
        except Exception as exc:
            return {"error": f"emit_pipeline_config_failed: {exc}", "group_id": group.get("group_id")}
        if not isinstance(tiling_config, dict):
            return {"error": "tiling_config_invalid", "group_id": group.get("group_id")}
        config_entries.append(
            {
                "group_id": group.get("group_id"),
                "output_dir": group.get("output_dir"),
                "bed_row_count": len(group.get("bed_rows") or []),
                "job_ids": list(group.get("job_ids") or []),
                "program_ids": list(group.get("program_ids") or []),
                "chemistry": deepcopy(group.get("chemistry") or {}),
                "chemistry_label": group.get("chemistry_label"),
                "chemistry_platform": group.get("chemistry_platform"),
                "chemistry_length": group.get("chemistry_length"),
                "config": tiling_config,
            }
        )
    if len(config_entries) == 1:
        summary = deepcopy(config_entries[0].get("config") or {})
    else:
        summary = {
            "mode": "chemistry_grouped",
            "group_count": len(config_entries),
            "output_dir": str(run_state._write_run_path(run_dir, "tiling")),
            "groups": [
                {
                    "group_id": entry.get("group_id"),
                    "chemistry": entry.get("chemistry_label"),
                    "platform": entry.get("chemistry_platform"),
                    "length": entry.get("chemistry_length"),
                    "bed_row_count": entry.get("bed_row_count"),
                    "job_ids": entry.get("job_ids"),
                    "program_ids": entry.get("program_ids"),
                    "config_path": ((entry.get("config") or {}).get("config_path") if isinstance(entry.get("config"), dict) else None),
                }
                for entry in config_entries
            ],
        }
    return {
        "groups": groups,
        "configs": config_entries,
        "summary": summary,
    }
