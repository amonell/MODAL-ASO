"""Run tiling, uniqueness and constraint stages for gapmer jobs."""

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

from . import (
    checkpoints as checkpoint_store, chemistry as chemistry_profiles, jobs as design_jobs,
    runtime as runtime_services, stage as stage_control, tiling as tiling_tools,
)
from .gapmer_evidence import (
    _aggregate_cross_species_job_evidence, _aggregate_empty_gapmer_job_constraint_reports,
    _apply_gapmer_constraints_to_result, _resolve_gapmer_atomic_context, _score_gapmer_tiles_json,
)
from .jobs import (
    _active_design_jobs, _design_program_for_job, _design_results_cover, _export_job_tile_views,
    _filter_tiles_json_to_output, _get_design_jobs, _mark_unresolved_splice_switch_gapmer_jobs_skipped,
    _merge_design_job_jsons, _resolve_gapmer_job_iso_label, _tiles_json_row_count,
    _write_empty_tiles_json,
)
from .orthologs import _cross_species_required
from .programs import _ensure_splice_switch_gapmer_programs
from .recommendations import _structured_candidate_limit
from .state import _write_run_path
from agents import function_tool
from aso_agents.report_rows import _optional_int


def _ensure_gapmer_region_jobs(run_dir, structured_goal, final_payload, iso_label_primary, transcript_id):
    gapmer_region_bed = (
        final_payload.get("gapmer_region_bed")
        if isinstance(final_payload.get("gapmer_region_bed"), dict)
        else {}
    )
    gapmer_region_rows = (
        gapmer_region_bed.get("rows")
        if isinstance(gapmer_region_bed.get("rows"), list)
        else []
    )
    if not _get_design_jobs(final_payload, "gapmer"):
        design_jobs._ensure_design_jobs_metadata(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="gapmer",
            rows=gapmer_region_rows,
            allow_empty=True,
            empty_label=str(iso_label_primary or transcript_id or "full_transcript"),
        )
    return gapmer_region_rows


@function_tool
def tool_run_gapmer_tiling(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic gapmer tool: generate base gapmer tiling outputs for knockdown runs."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_run_gapmer_tiling",
        stage_name="gapmer_tiling",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="gapmer_tiling",
        invalidation_default_summary="Gapmer tiling rerun requested; downstream outputs invalidated.",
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
    tiling_tools._materialize_atomic_homopolymer_constraints(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
    )
    if not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_gapmer_tiling",
            stage_name="gapmer_tiling",
            phase="tool_gapmer_tiling_failed",
            error_kind="tool_gapmer_tiling_failed",
            error_message="structured_goal_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )

    _ensure_splice_switch_gapmer_programs(structured_goal, final_payload)
    stale_skip_summary = _mark_unresolved_splice_switch_gapmer_jobs_skipped(structured_goal, final_payload)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    if not stage_control._resolve_intent_knockdown(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_run_gapmer_tiling",
            run_dir=run_dir,
            status="gapmer_tiling_ready",
            phase="gapmer_tiling_ready",
            snapshot_reason="tool_gapmer_tiling_skipped",
            message="Gapmer branch not required for this run; skipping atomic gapmer tiling.",
            extra={"skipped": True, **stale_skip_summary},
        )

    markers = stage_control._artifact_markers_for_run(run_dir)
    if markers.get("has_gapmer_tiling") and not force_stage:
        existing_gapmer_jobs = _get_design_jobs(final_payload, "gapmer")
        if existing_gapmer_jobs and _design_results_cover(final_payload, "gapmer", "json_path"):
            return stage_control._finish_stage_idempotent(
                state=state,
                state_path=state_path,
                tool_name="tool_run_gapmer_tiling",
                run_dir=run_dir,
                status="gapmer_tiling_ready",
                phase="gapmer_tiling_ready",
                snapshot_reason="tool_gapmer_tiling_idempotent",
                message="Gapmer tiling outputs already exist; skipping rerun.",
            )

    runtime = runtime_services._goal_runtime_module()
    gapmer_context = _resolve_gapmer_atomic_context(
        structured_goal=structured_goal,
        final_payload=final_payload,
        runtime=runtime,
    )
    if gapmer_context.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_gapmer_tiling",
            stage_name="gapmer_tiling",
            phase="tool_gapmer_tiling_failed",
            error_kind="tool_gapmer_tiling_failed",
            error_message=str(gapmer_context.get("error")),
            details={"run_dir": run_dir},
            fatal=True,
        )

    isoform_transcripts = gapmer_context["isoform_transcripts"]
    all_transcripts_full = gapmer_context["all_transcripts_full"]
    iso_label_primary = gapmer_context["iso_label_primary"]
    transcript_id = gapmer_context.get("transcript_id")

    builder = getattr(runtime, "_build_cdna_gapmer_tiles", None)
    if not callable(builder):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_gapmer_tiling",
            stage_name="gapmer_tiling",
            phase="tool_gapmer_tiling_failed",
            error_kind="tool_gapmer_tiling_failed",
            error_message="gapmer_builder_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )
    gapmer_region_rows = _ensure_gapmer_region_jobs(
        run_dir, structured_goal, final_payload, iso_label_primary, transcript_id,
    )
    gapmer_jobs = _active_design_jobs(final_payload, "gapmer")
    if not gapmer_jobs:
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_run_gapmer_tiling",
            run_dir=run_dir,
            status="gapmer_tiling_ready",
            phase="gapmer_tiling_ready",
            snapshot_reason="tool_gapmer_tiling_no_active_jobs",
            message="No active gapmer jobs remain; skipping atomic gapmer tiling.",
            extra={"skipped": True, **stale_skip_summary},
        )
    gapmer_results_by_job = design_jobs._ensure_design_results_map(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="gapmer",
    )
    chemistry_profiles._ensure_program_chemistry_profiles(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="gapmer",
    )
    design_program_goal_copy = getattr(runtime, "_design_program_goal_copy", None)
    for job in gapmer_jobs:
        if not isinstance(job, dict):
            continue
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            continue
        job_output_dir = str(job.get("output_dir") or str(_write_run_path(run_dir, "gapmer_jobs", job_id))).strip()
        job_region_rows = job.get("region_rows") if isinstance(job.get("region_rows"), list) else []
        if not job_region_rows:
            empty_subset = _write_empty_tiles_json(
                output_path=os.path.join(job_output_dir, "tiles.json"),
                note="No gapmer candidate regions remained after applying requested region constraints.",
            )
            job_result = gapmer_results_by_job.setdefault(job_id, {})
            job_result["job_id"] = job_id
            job_result["label"] = str(job.get("label") or job_id)
            job_result["output_dir"] = job_output_dir
            job_result["modality"] = "gapmer"
            job_result["json_path"] = empty_subset.get("path")
            job_result["json_path_row_count"] = 0
            job_result["empty_by_constraints"] = True
            continue
        job_iso_label = _resolve_gapmer_job_iso_label(
            job=job,
            structured_goal=structured_goal,
            isoform_transcripts=isoform_transcripts,
            fallback_iso_label=iso_label_primary,
            runtime=runtime,
        )
        if not job_iso_label:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_gapmer_tiling",
                stage_name="gapmer_tiling",
                phase="tool_gapmer_tiling_failed",
                error_kind="tool_gapmer_tiling_failed",
                error_message="gapmer_job_isoform_unresolved",
                details={"run_dir": run_dir, "job_id": job_id},
            )
        program = _design_program_for_job(structured_goal, "gapmer", job)
        if callable(design_program_goal_copy) and isinstance(program, dict):
            try:
                job_goal = design_program_goal_copy(structured_goal, program)
            except Exception:
                job_goal = deepcopy(structured_goal)
        else:
            job_goal = deepcopy(structured_goal)
        if isinstance(job.get("chemistry"), dict):
            job_goal["chemistry"] = deepcopy(job.get("chemistry"))
        job_goal.pop("design_programs", None)
        job_results = builder(
            job_goal,
            isoform_transcripts,
            job_iso_label,
            all_transcripts_full if isinstance(all_transcripts_full, dict) else None,
            job_output_dir,
        )
        if not isinstance(job_results, dict) or job_results.get("error"):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_gapmer_tiling",
                stage_name="gapmer_tiling",
                phase="tool_gapmer_tiling_failed",
                error_kind="tool_gapmer_tiling_failed",
                error_message=str((job_results or {}).get("error") or "gapmer_tiling_failed"),
                details={"run_dir": run_dir, "job_id": job_id, "isoform_label": job_iso_label},
            )
        source_json_path = str(job_results.get("json_path") or "").strip()
        if not source_json_path or not Path(source_json_path).exists():
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_gapmer_tiling",
                stage_name="gapmer_tiling",
                phase="tool_gapmer_tiling_failed",
                error_kind="tool_gapmer_tiling_failed",
                error_message=f"gapmer_tiles_json_missing: {source_json_path or '<unset>'}",
                details={"run_dir": run_dir, "job_id": job_id, "isoform_label": job_iso_label, "json_path": source_json_path},
            )
        subset_result = _filter_tiles_json_to_output(
            source_json_path=source_json_path,
            region_rows=job.get("tile_filter_rows") if isinstance(job.get("tile_filter_rows"), list) else job_region_rows,
            output_path=os.path.join(job_output_dir, "tiles.json"),
            allow_full_copy=bool(job.get("allow_full_copy")) or not job_region_rows,
            tile_overlap_requirement=str(job.get("tile_overlap_requirement") or "any_overlap").strip().lower() or "any_overlap",
            constraint_filters=((job.get("selection_meta") or {}).get("region_constraints") or {}).get("tile_constraint_filters"),
            mature_binding_scope=(((job.get("selection_meta") or {}).get("region_constraints") or {}).get("mature_rna") or {}).get("shared_binding"),
            structured_goal=structured_goal,
        )
        if subset_result.get("error"):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_gapmer_tiling",
                stage_name="gapmer_tiling",
                phase="tool_gapmer_tiling_failed",
                error_kind="tool_gapmer_tiling_failed",
                error_message=str(subset_result.get("error") or "gapmer_job_subset_failed"),
                details={
                    "run_dir": run_dir,
                    "job_id": job_id,
                    "isoform_label": job_iso_label,
                    "source_json_path": source_json_path,
                },
            )
        job_result = gapmer_results_by_job.setdefault(job_id, {})
        for key, value in job_results.items():
            if key != "json_path":
                job_result[key] = value
        job_result["job_id"] = job_id
        job_result["label"] = str(job.get("label") or job_id)
        job_result["output_dir"] = job_output_dir
        job_result["modality"] = "gapmer"
        job_result["isoform_label"] = job_iso_label
        from ..execution_references import executed_reference
        job_result["executed_reference"] = executed_reference(job, job_iso_label, isoform_transcripts[job_iso_label])
        job_result["json_path"] = subset_result.get("path")
        job_result["json_path_row_count"] = int(subset_result.get("row_count") or 0)
        from .. import design_review
        if reviewer := design_review.current():
            job_result.pop("json_path_unfiltered", None)
            count = reviewer.gapmers(job_result["json_path"], isoform_transcripts[job_iso_label],
                                     job_goal.get("chemistry"), source_json_path)
            job_result["row_count"] = job_result["json_path_row_count"] = count
        elif source_json_path and source_json_path != subset_result.get("path"):
            job_result["json_path_unfiltered"] = source_json_path

    merged_gapmer_json = _merge_design_job_jsons(
        final_payload=final_payload,
        modality="gapmer",
        result_key="json_path",
        output_path=str(_write_run_path(run_dir, "gapmer_tiling", "tiles.json")),
        notes="Merged gapmer tiles across design jobs.",
    )
    if merged_gapmer_json.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_gapmer_tiling",
            stage_name="gapmer_tiling",
            phase="tool_gapmer_tiling_failed",
            error_kind="tool_gapmer_tiling_failed",
            error_message="gapmer_job_export_incomplete",
            details={"run_dir": run_dir, "merge_error": merged_gapmer_json.get("error")},
        )
    from ..execution_references import merged_executed_references
    reference_summary = merged_executed_references(gapmer_jobs, gapmer_results_by_job)
    gapmer_results = {
        "json_path": str(merged_gapmer_json.get("path") or ""),
        "output_dir": str(_write_run_path(run_dir, "gapmer_tiling")),
        "row_count": int(merged_gapmer_json.get("row_count") or 0),
        "mode": "gapmer_cdna_merged",
        "job_count": len(gapmer_jobs),
        **reference_summary,
    }

    build_gapmer_bed_rows = getattr(runtime, "_build_gapmer_bed_rows", None)
    intersect_bed_rows = getattr(runtime, "_intersect_bed_rows", None)
    if callable(build_gapmer_bed_rows):
        gapmer_bed_rows = []
        for executed_label in dict.fromkeys(record["isoform_label"] for record in reference_summary["executed_references"]):
            gapmer_bed_rows.extend(build_gapmer_bed_rows(
                isoform_transcripts, executed_label,
                frequency_transcripts=all_transcripts_full if isinstance(all_transcripts_full, dict) else None,
            ) or [])
        if (
            isinstance(gapmer_bed_rows, list)
            and gapmer_bed_rows
            and gapmer_region_rows
            and callable(intersect_bed_rows)
        ):
            gapmer_bed_rows = intersect_bed_rows(gapmer_bed_rows, gapmer_region_rows)
        if isinstance(gapmer_bed_rows, list) and gapmer_bed_rows:
            final_payload["gapmer_bed"] = {"rows": gapmer_bed_rows}
            structured_goal["gapmer_bed"] = {"rows": gapmer_bed_rows}

    final_payload["gapmer_primary_transcript_id"] = reference_summary["transcript_id"]
    final_payload["gapmer_primary_iso_label"] = reference_summary["primary_isoform"]
    final_payload["gapmer_tiling_results"] = gapmer_results
    structured_goal["gapmer_tiling_results"] = gapmer_results
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_run_gapmer_tiling",
        status="gapmer_tiling_ready",
        phase="gapmer_tiling_ready",
        message="Atomic gapmer tiling completed.",
        snapshot_reason="tool_gapmer_tiling_complete",
        extra={
            "json_path": gapmer_results.get("json_path"),
            "row_count": gapmer_results.get("row_count"),
            "primary_isoform": reference_summary["primary_isoform"],
            "reference_scope": reference_summary["reference_scope"],
        },
    )


@function_tool
def tool_score_gapmer_uniqueness(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic gapmer tool: score uniqueness and export ranked gapmer outputs."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_score_gapmer_uniqueness",
        stage_name="gapmer_scoring",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="gapmer_scoring",
        invalidation_default_summary="Gapmer uniqueness rerun requested; downstream outputs invalidated.",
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
    tiling_tools._materialize_atomic_homopolymer_constraints(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
    )
    if not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_uniqueness_failed",
            error_kind="tool_gapmer_uniqueness_failed",
            error_message="structured_goal_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )

    _ensure_splice_switch_gapmer_programs(structured_goal, final_payload)
    stale_skip_summary = _mark_unresolved_splice_switch_gapmer_jobs_skipped(structured_goal, final_payload)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    if not stage_control._resolve_intent_knockdown(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            run_dir=run_dir,
            status="gapmer_uniqueness_ready",
            phase="gapmer_uniqueness_ready",
            snapshot_reason="tool_gapmer_uniqueness_skipped",
            message="Gapmer branch not required for this run; skipping uniqueness scoring.",
            extra={"skipped": True, **stale_skip_summary},
        )

    gapmer_results = (
        final_payload.get("gapmer_tiling_results")
        if isinstance(final_payload.get("gapmer_tiling_results"), dict)
        else {}
    )
    existing_scored_path = str(gapmer_results.get("scored_tiles_path") or "").strip()
    if (
        existing_scored_path
        and Path(existing_scored_path).exists()
        and not force_stage
            and _active_design_jobs(final_payload, "gapmer")
            and _design_results_cover(final_payload, "gapmer", "scored_tiles_path")
    ):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            run_dir=run_dir,
            status="gapmer_uniqueness_ready",
            phase="gapmer_uniqueness_ready",
            snapshot_reason="tool_gapmer_uniqueness_idempotent",
            message="Gapmer uniqueness outputs already exist; skipping rerun.",
            extra={"scored_tiles_path": existing_scored_path},
        )

    runtime = runtime_services._goal_runtime_module()
    gapmer_context = _resolve_gapmer_atomic_context(
        structured_goal=structured_goal,
        final_payload=final_payload,
        runtime=runtime,
    )
    if gapmer_context.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_uniqueness_failed",
            error_kind="tool_gapmer_uniqueness_failed",
            error_message=str(gapmer_context.get("error")),
            details={"run_dir": run_dir},
            fatal=True,
        )
    isoform_transcripts = gapmer_context["isoform_transcripts"]
    all_transcripts_full = gapmer_context["all_transcripts_full"]
    iso_label_primary = gapmer_context["iso_label_primary"]
    transcript_id = gapmer_context.get("transcript_id")

    _ensure_gapmer_region_jobs(
        run_dir, structured_goal, final_payload, iso_label_primary, transcript_id,
    )
    active_gapmer_jobs = _active_design_jobs(final_payload, "gapmer")
    if not active_gapmer_jobs:
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            run_dir=run_dir,
            status="gapmer_uniqueness_ready",
            phase="gapmer_uniqueness_ready",
            snapshot_reason="tool_gapmer_uniqueness_no_active_jobs",
            message="No active gapmer jobs remain; skipping uniqueness scoring.",
            extra={"skipped": True, **stale_skip_summary},
        )
    gapmer_json_path = str(gapmer_results.get("json_path") or "").strip()
    if (
        gapmer_json_path
        and Path(gapmer_json_path).exists()
        and not _design_results_cover(final_payload, "gapmer", "json_path")
    ):
        _export_job_tile_views(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="gapmer",
            source_json_path=gapmer_json_path,
            result_key="json_path",
            output_name="tiles.json",
            allow_full_copy_for_empty=True,
        )
    if not _design_results_cover(final_payload, "gapmer", "json_path"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_uniqueness_failed",
            error_kind="tool_gapmer_uniqueness_failed",
            error_message="gapmer_job_tiles_json_missing",
            details={"run_dir": run_dir},
        )

    gapmer_results_by_job = design_jobs._ensure_design_results_map(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="gapmer",
    )
    for job in active_gapmer_jobs:
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            continue
        job_result = gapmer_results_by_job.get(job_id)
        if not isinstance(job_result, dict):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_score_gapmer_uniqueness",
                stage_name="gapmer_scoring",
                phase="tool_gapmer_uniqueness_failed",
                error_kind="tool_gapmer_uniqueness_failed",
                error_message="gapmer_job_tiles_json_missing",
                details={"run_dir": run_dir, "job_id": job_id},
            )
        job_json_path = str(job_result.get("json_path") or "").strip()
        if not job_json_path or not Path(job_json_path).exists():
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_score_gapmer_uniqueness",
                stage_name="gapmer_scoring",
                phase="tool_gapmer_uniqueness_failed",
                error_kind="tool_gapmer_uniqueness_failed",
                error_message=f"gapmer_job_tiles_json_missing: {job_json_path or '<unset>'}",
                details={"run_dir": run_dir, "job_id": job_id, "json_path": job_json_path},
            )
        if int(job_result.get("json_path_row_count") or _tiles_json_row_count(job_json_path)) == 0:
            empty_scored = _write_empty_tiles_json(
                output_path=os.path.join(str(job_result.get("output_dir") or os.path.dirname(job_json_path)), "gapmer_scored_uniqueness.json"),
                source_json_path=job_json_path,
                note="No gapmer tiles were available for uniqueness scoring after region-constraint filtering.",
                table="gapmer_scored_uniqueness",
            )
            job_result["scored_tiles_path"] = empty_scored.get("path")
            job_result["row_count"] = 0
            job_result["uniqueness_csv"] = None
            gapmer_results_by_job[job_id] = job_result
            continue
        job_iso_label = _resolve_gapmer_job_iso_label(
            job=job,
            structured_goal=structured_goal,
            isoform_transcripts=isoform_transcripts,
            fallback_iso_label=iso_label_primary,
            runtime=runtime,
        )
        job_score = _score_gapmer_tiles_json(
            gapmer_results=job_result,
            structured_goal=structured_goal,
            runtime=runtime,
            isoform_transcripts=isoform_transcripts,
            all_transcripts_full=all_transcripts_full,
            iso_label_primary=job_iso_label,
        )
        if job_score.get("error"):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_score_gapmer_uniqueness",
                stage_name="gapmer_scoring",
                phase="tool_gapmer_uniqueness_failed",
                error_kind="tool_gapmer_uniqueness_failed",
                error_message=str(job_score.get("error")),
                details={
                    "run_dir": run_dir,
                    "job_id": job_id,
                    "cross_species_annotation": job_score.get("cross_species_annotation"),
                },
            )
        job_scored_results = job_score.get("gapmer_results")
        if isinstance(job_scored_results, dict):
            job_scored_results["isoform_label"] = job_iso_label
            gapmer_results_by_job[job_id] = job_scored_results

    merged_scored = _merge_design_job_jsons(
        final_payload=final_payload,
        modality="gapmer",
        result_key="scored_tiles_path",
        output_path=str(_write_run_path(run_dir, "gapmer_tiling", "gapmer_scored_uniqueness.json")),
        notes="Merged gapmer uniqueness-scored tiles across design jobs.",
    )
    if merged_scored.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_uniqueness_failed",
            error_kind="tool_gapmer_uniqueness_failed",
            error_message="gapmer_job_scoring_incomplete",
            details={"run_dir": run_dir, "merge_error": merged_scored.get("error")},
        )
    gapmer_results["scored_tiles_path"] = str(merged_scored.get("path") or "")
    gapmer_results["row_count"] = int(merged_scored.get("row_count") or gapmer_results.get("row_count") or 0)
    export_uniqueness_csv = getattr(runtime, "_export_gapmer_uniqueness_csv", None)
    if callable(export_uniqueness_csv) and gapmer_results.get("scored_tiles_path") and int(gapmer_results.get("row_count") or 0) > 0:
        merged_csv = export_uniqueness_csv(
            str(gapmer_results.get("scored_tiles_path") or ""),
            str(_write_run_path(run_dir, "gapmer_tiling", "gapmer_uniqueness_ranked.csv")),
        )
        if merged_csv:
            gapmer_results["uniqueness_csv"] = merged_csv

    final_payload["gapmer_tiling_results"] = gapmer_results
    structured_goal["gapmer_tiling_results"] = gapmer_results
    if not _design_results_cover(final_payload, "gapmer", "scored_tiles_path"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_gapmer_uniqueness",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_uniqueness_failed",
            error_kind="tool_gapmer_uniqueness_failed",
            error_message="gapmer_job_scoring_incomplete",
            details={"run_dir": run_dir},
        )
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_score_gapmer_uniqueness",
        status="gapmer_uniqueness_ready",
        phase="gapmer_uniqueness_ready",
        message="Gapmer uniqueness scoring completed.",
        snapshot_reason="tool_gapmer_uniqueness_complete",
        extra={
            "scored_tiles_path": gapmer_results.get("scored_tiles_path"),
            "uniqueness_csv": gapmer_results.get("uniqueness_csv"),
        },
    )


@function_tool
def tool_apply_gapmer_constraints(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic gapmer tool: apply post-uniqueness constraints and finalize gapmer scoring outputs."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_apply_gapmer_constraints",
        stage_name="gapmer_scoring",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="gapmer_scoring",
        invalidation_default_summary="Gapmer constraint rerun requested; downstream outputs invalidated.",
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
    _ensure_splice_switch_gapmer_programs(structured_goal, final_payload)
    stale_skip_summary = _mark_unresolved_splice_switch_gapmer_jobs_skipped(structured_goal, final_payload)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    if not stage_control._resolve_intent_knockdown(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            run_dir=run_dir,
            status="gapmer_scoring_ready",
            phase="gapmer_scoring_ready",
            snapshot_reason="tool_gapmer_constraints_skipped",
            message="Gapmer branch not required for this run; skipping constraint application.",
            extra={"skipped": True, **stale_skip_summary},
        )
    active_gapmer_jobs = _active_design_jobs(final_payload, "gapmer")
    if _get_design_jobs(final_payload, "gapmer") and not active_gapmer_jobs:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            run_dir=run_dir,
            status="gapmer_scoring_ready",
            phase="gapmer_scoring_ready",
            snapshot_reason="tool_gapmer_constraints_no_active_jobs",
            message="No active gapmer jobs remain; skipping constraint application.",
            extra={"skipped": True, **stale_skip_summary},
        )
    gapmer_results = (
        final_payload.get("gapmer_tiling_results")
        if isinstance(final_payload.get("gapmer_tiling_results"), dict)
        else {}
    )
    if not isinstance(gapmer_results, dict) or not gapmer_results:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_constraints_failed",
            error_kind="tool_gapmer_constraints_failed",
            error_message="gapmer_results_missing",
            details={"run_dir": run_dir},
        )

    constraint_filtering = (
        gapmer_results.get("constraint_filtering")
        if isinstance(gapmer_results.get("constraint_filtering"), dict)
        else {}
    )
    required_evidence_filtering = (
        gapmer_results.get("required_evidence_filtering")
        if isinstance(gapmer_results.get("required_evidence_filtering"), dict)
        else {}
    )
    required_evidence_ready = (
        not _cross_species_required(None, structured_goal)
        or required_evidence_filtering.get("status") == "complete"
    )
    candidate_limit = _structured_candidate_limit(structured_goal)
    existing_candidate_selection = (
        gapmer_results.get("candidate_selection")
        if isinstance(gapmer_results.get("candidate_selection"), dict)
        else {}
    )
    candidate_selection_ready = (
        candidate_limit is None
        or (structured_goal.get("candidate_role_selection") is not None
            and existing_candidate_selection.get("status") == "deferred"
            and existing_candidate_selection.get("contract") == structured_goal["candidate_role_selection"])
        or (
            str(existing_candidate_selection.get("status") or "").strip().lower() == "complete"
            and _optional_int(existing_candidate_selection.get("candidate_limit")) == candidate_limit
        )
    )
    output_path = str(constraint_filtering.get("output_path") or "").strip()
    if (
        output_path
        and Path(output_path).exists()
        and not force_stage
        and required_evidence_ready
        and candidate_selection_ready
        and _active_design_jobs(final_payload, "gapmer")
        and _design_results_cover(final_payload, "gapmer", "constraint_output_path")
    ):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            run_dir=run_dir,
            status="gapmer_scoring_ready",
            phase="gapmer_scoring_ready",
            snapshot_reason="tool_gapmer_constraints_idempotent",
            message="Gapmer constraint outputs already exist; skipping rerun.",
            extra={"constraint_filtering": constraint_filtering},
        )

    scored_tiles_path = str(gapmer_results.get("scored_tiles_path") or "").strip()
    if not scored_tiles_path or not Path(scored_tiles_path).exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_constraints_failed",
            error_kind="tool_gapmer_constraints_failed",
            error_message="gapmer_scored_tiles_missing",
            details={"run_dir": run_dir},
        )

    gapmer_region_bed = (
        final_payload.get("gapmer_region_bed")
        if isinstance(final_payload.get("gapmer_region_bed"), dict)
        else {}
    )
    gapmer_region_rows = (
        gapmer_region_bed.get("rows")
        if isinstance(gapmer_region_bed.get("rows"), list)
        else []
    )
    if not _get_design_jobs(final_payload, "gapmer"):
        design_jobs._ensure_design_jobs_metadata(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="gapmer",
            rows=gapmer_region_rows,
            allow_empty=True,
            empty_label=str(
                final_payload.get("gapmer_primary_iso_label")
                or final_payload.get("gapmer_primary_transcript_id")
                or "full_transcript"
            ),
        )
        active_gapmer_jobs = _active_design_jobs(final_payload, "gapmer")
    if not active_gapmer_jobs:
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            run_dir=run_dir,
            status="gapmer_scoring_ready",
            phase="gapmer_scoring_ready",
            snapshot_reason="tool_gapmer_constraints_no_active_jobs",
            message="No active gapmer jobs remain; skipping constraint application.",
            extra={"skipped": True, **stale_skip_summary},
        )
    if (
        scored_tiles_path
        and Path(scored_tiles_path).exists()
        and not _design_results_cover(final_payload, "gapmer", "scored_tiles_path")
    ):
        _export_job_tile_views(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="gapmer",
            source_json_path=scored_tiles_path,
            result_key="scored_tiles_path",
            output_name="gapmer_scored_uniqueness.json",
            allow_full_copy_for_empty=True,
        )
    if not _design_results_cover(final_payload, "gapmer", "scored_tiles_path"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_constraints_failed",
            error_kind="tool_gapmer_constraints_failed",
            error_message="gapmer_job_scored_tiles_missing",
            details={"run_dir": run_dir},
        )

    runtime = runtime_services._goal_runtime_module()
    aggregate_constraint = _apply_gapmer_constraints_to_result(
        gapmer_results=gapmer_results,
        structured_goal=structured_goal,
        runtime=runtime,
        # Apply requested counts once, after candidate assessment at delivery.
        # Earlier truncation would hide alternatives from off-target triage.
        apply_candidate_limit=False,
    )
    if aggregate_constraint.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_constraints_failed",
            error_kind="tool_gapmer_constraints_failed",
            error_message=str(aggregate_constraint.get("error")),
            details={"run_dir": run_dir},
        )
    gapmer_results = (
        aggregate_constraint.get("gapmer_results")
        if isinstance(aggregate_constraint.get("gapmer_results"), dict)
        else gapmer_results
    )
    filter_report = (
        aggregate_constraint.get("constraint_filtering")
        if isinstance(aggregate_constraint.get("constraint_filtering"), dict)
        else gapmer_results.get("constraint_filtering")
    )

    gapmer_results_by_job = design_jobs._ensure_design_results_map(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="gapmer",
    )
    job_constraint_reports: List[Dict[str, Any]] = []
    for job in active_gapmer_jobs:
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            continue
        job_result = gapmer_results_by_job.get(job_id)
        if not isinstance(job_result, dict):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_apply_gapmer_constraints",
                stage_name="gapmer_scoring",
                phase="tool_gapmer_constraints_failed",
                error_kind="tool_gapmer_constraints_failed",
                error_message="gapmer_job_scored_tiles_missing",
                details={"run_dir": run_dir, "job_id": job_id},
            )
        job_constraint = _apply_gapmer_constraints_to_result(
            gapmer_results=job_result,
            structured_goal=structured_goal,
            runtime=runtime,
            program_scope=_design_program_for_job(structured_goal, "gapmer", job),
        )
        if job_constraint.get("error"):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_apply_gapmer_constraints",
                stage_name="gapmer_scoring",
                phase="tool_gapmer_constraints_failed",
                error_kind="tool_gapmer_constraints_failed",
                error_message=str(job_constraint.get("error")),
                details={"run_dir": run_dir, "job_id": job_id},
            )
        job_constrained_results = job_constraint.get("gapmer_results")
        if isinstance(job_constrained_results, dict):
            gapmer_results_by_job[job_id] = job_constrained_results
            job_filtering = job_constrained_results.get("constraint_filtering")
            if isinstance(job_filtering, dict):
                job_constraint_reports.append(job_filtering)

    if not (isinstance(filter_report, dict) and filter_report.get("applied")):
        aggregate_output_path = str(
            gapmer_results.get("constraint_output_path")
            or gapmer_results.get("scored_tiles_path")
            or ""
        ).strip()
        aggregate_job_filtering = _aggregate_empty_gapmer_job_constraint_reports(
            job_constraint_reports,
            output_path=aggregate_output_path,
        )
        if isinstance(aggregate_job_filtering, dict):
            gapmer_results["constraint_filtering"] = aggregate_job_filtering
            if aggregate_output_path:
                gapmer_results["constraint_output_path"] = aggregate_output_path
            filter_report = aggregate_job_filtering

    if _cross_species_required(None, structured_goal):
        _aggregate_cross_species_job_evidence(gapmer_results, gapmer_results_by_job)
    final_payload["gapmer_tiling_results"] = gapmer_results
    structured_goal["gapmer_tiling_results"] = gapmer_results
    if not _design_results_cover(final_payload, "gapmer", "constraint_output_path"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_apply_gapmer_constraints",
            stage_name="gapmer_scoring",
            phase="tool_gapmer_constraints_failed",
            error_kind="tool_gapmer_constraints_failed",
            error_message="gapmer_job_constraints_incomplete",
            details={"run_dir": run_dir},
        )

    export_uniqueness_csv = getattr(runtime, "_export_gapmer_uniqueness_csv", None)
    final_scored_path = str(gapmer_results.get("constraint_output_path") or "").strip()
    final_csv_path = str(_write_run_path(run_dir, "gapmer_tiling", "gapmer_uniqueness_ranked.csv"))
    if callable(export_uniqueness_csv) and final_scored_path:
        exported_csv = export_uniqueness_csv(final_scored_path, final_csv_path)
        if exported_csv:
            gapmer_results["uniqueness_csv"] = exported_csv
        else:
            try:
                Path(final_csv_path).unlink(missing_ok=True)
            except OSError:
                pass
            gapmer_results.pop("uniqueness_csv", None)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_apply_gapmer_constraints",
        status="gapmer_scoring_ready",
        phase="gapmer_scoring_ready",
        message=(
            "Gapmer constraints applied."
            if isinstance(filter_report, dict) and filter_report.get("applied")
            else "No additional gapmer constraints requested."
        ),
        snapshot_reason=(
            "tool_gapmer_constraints_complete"
            if isinstance(filter_report, dict) and filter_report.get("applied")
            else "tool_gapmer_constraints_none"
        ),
        extra={"constraint_filtering": filter_report},
    )
