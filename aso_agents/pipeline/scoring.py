"""Annotate expression, uniqueness and required scoring inputs."""

import json
import math
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from . import (
    checkpoints as checkpoint_store, expression as expression_worker, jobs as design_jobs,
    orthologs as ortholog_selection, recommendations as panel_review, route_sites as routing_sites,
    runtime as runtime_services, stage as stage_control, state as run_state, target_questions,
    tiling as tiling_tools,
)
from agents import function_tool
from aso_agents.repeat_risk import (
    annotate_repeat_risk_for_tiles_json, summarize_repeat_risk_for_tiles_json,
)
from aso_agents.splicing_agent import evaluate_splice_shifts_on_tiles
from aso_agents.tile_table import write_tile_table


@function_tool
def tool_annotate_offtarget_expression(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic steric tool: annotate off-target expression on initially filtered tiles."""
    from . import gapmer_evidence
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_annotate_offtarget_expression",
        stage_name="steric_scoring",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="steric_expression",
        invalidation_default_summary="Off-target expression rerun requested; downstream outputs invalidated.",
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
    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
    initial_filtering = tiling_results.get("initial_filtering") if isinstance(tiling_results.get("initial_filtering"), dict) else {}
    existing_expr = initial_filtering.get("off_target_expression") if isinstance(initial_filtering.get("off_target_expression"), dict) else {}
    existing_multi_species = (
        tiling_results.get("off_target_mapping")
        if isinstance(tiling_results.get("off_target_mapping"), dict)
        else {}
    )
    passed = initial_filtering.get("passed") if isinstance(initial_filtering.get("passed"), dict) else {}
    initial_tiles_path = str(passed.get("path") or "").strip()
    cross_species_required = ortholog_selection._cross_species_required(None, structured_goal)
    existing_evidence_complete = (
        not cross_species_required
        or existing_multi_species.get("complete") is True
    )
    if existing_expr and existing_evidence_complete and not force_stage:
        if initial_tiles_path and Path(initial_tiles_path).exists():
            sync_summary = design_jobs._sync_offtarget_expression_to_design_result_tiles(
                source_json_path=initial_tiles_path,
                structured_goal=structured_goal,
                final_payload=final_payload,
                modality="steric",
                result_key="filtered_tiles_path",
            )
            initial_filtering["off_target_expression_job_sync"] = sync_summary
            tiling_results["initial_filtering"] = initial_filtering
            final_payload["tiling_results"] = tiling_results
            structured_goal["tiling_results"] = tiling_results
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_annotate_offtarget_expression",
            run_dir=run_dir,
            status="steric_expression_ready",
            phase="steric_expression_ready",
            snapshot_reason="tool_offtarget_expression_idempotent",
            message="Off-target expression annotation already exists; skipping rerun.",
            extra={"off_target_expression": existing_expr},
        )

    if not initial_tiles_path or not Path(initial_tiles_path).exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_annotate_offtarget_expression",
            stage_name="steric_scoring",
            phase="tool_offtarget_expression_failed",
            error_kind="tool_offtarget_expression_failed",
            error_message="initial_filtering_passed_path_missing",
            details={"run_dir": run_dir},
        )

    if cross_species_required and design_jobs._tiles_json_row_count(initial_tiles_path) > 0:
        runtime = runtime_services._goal_runtime_module()
        annotate_offtargets = getattr(runtime, "_annotate_gapmer_off_targets", None)
        parameter_constraints = tiling_tools._merge_parameter_constraints(structured_goal)
        multi_species_summary = gapmer_evidence._annotate_gapmer_offtargets_by_species(
            initial_tiles_path=initial_tiles_path,
            structured_goal=structured_goal,
            parameter_constraints=parameter_constraints,
            annotate_offtargets=annotate_offtargets,
        )
        tiling_results["off_target_mapping"] = deepcopy(multi_species_summary)
        initial_filtering["off_target_mapping"] = deepcopy(multi_species_summary)
        if multi_species_summary.get("complete") is not True:
            initial_filtering["off_target_expression"] = {
                "error": "multi_species_off_target_context_incomplete",
                "status_by_species": deepcopy(multi_species_summary.get("status_by_species") or {}),
            }
            tiling_results["initial_filtering"] = initial_filtering
            final_payload["tiling_results"] = tiling_results
            structured_goal["tiling_results"] = tiling_results
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_annotate_offtarget_expression",
                stage_name="steric_scoring",
                phase="tool_offtarget_expression_failed",
                error_kind="tool_offtarget_expression_failed",
                error_message="multi_species_off_target_context_incomplete",
                details={"run_dir": run_dir, "off_target_mapping": multi_species_summary},
            )
        expression_summary = {
            "status": "complete",
            "mode": "multi_species",
            "requested_species": list(multi_species_summary.get("requested_species") or []),
            "status_by_species": deepcopy(multi_species_summary.get("status_by_species") or {}),
            "expression_by_species": deepcopy(multi_species_summary.get("expression_by_species") or {}),
        }
    elif cross_species_required:
        requested_species = panel_review._requested_species_from_contexts(None, structured_goal)
        no_candidate_status = {species_key: "not_run_no_candidates" for species_key in requested_species}
        multi_species_summary = {
            "complete": True,
            "reason": "no_cross_species_eligible_candidates",
            "requested_species": requested_species,
            "status_by_species": no_candidate_status,
        }
        tiling_results["off_target_mapping"] = deepcopy(multi_species_summary)
        initial_filtering["off_target_mapping"] = deepcopy(multi_species_summary)
        expression_summary = {
            "status": "complete",
            "mode": "multi_species",
            "reason": "no_cross_species_eligible_candidates",
            "status_by_species": no_candidate_status,
        }
    else:
        expression_summary = expression_worker._run_offtarget_expression_with_timeout(
            initial_filter_json_path=initial_tiles_path,
            structured_goal=structured_goal,
        )

        if not isinstance(expression_summary, dict):
            expression_summary = {"error": "off_target_expression_invalid"}

    initial_filtering["off_target_expression"] = expression_summary
    if initial_tiles_path and Path(initial_tiles_path).exists():
        initial_filtering["off_target_expression_job_sync"] = design_jobs._sync_offtarget_expression_to_design_result_tiles(
            source_json_path=initial_tiles_path,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
            result_key="filtered_tiles_path",
        )
    tiling_results["initial_filtering"] = initial_filtering
    final_payload["tiling_results"] = tiling_results
    structured_goal["tiling_results"] = tiling_results
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "steric_expression_ready"
    state["phase"] = "steric_expression_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_annotate_offtarget_expression", "ok")
    error_text = str(expression_summary.get("error") or "").strip()
    level = "error" if error_text else "info"
    message = (
        f"Off-target expression annotation did not complete: {error_text}"
        if error_text
        else "Off-target expression annotation completed."
    )
    run_state._event(state, "steric_expression_ready", message, level=level)
    run_state._save_state(state_path, state, snapshot_reason="tool_offtarget_expression_complete")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "off_target_expression": expression_summary,
    }


@function_tool
def tool_score_steric_uniqueness(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic steric tool: compute steric isoform uniqueness scoring outputs."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_score_steric_uniqueness",
        stage_name="steric_scoring",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="steric_uniqueness",
        invalidation_default_summary="Steric uniqueness rerun requested; downstream outputs invalidated.",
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
    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
    uniqueness_jobs = design_jobs._steric_jobs_requiring_uniqueness(final_payload, structured_goal)
    splice_jobs = design_jobs._steric_jobs_requiring_splice_eval(final_payload, structured_goal)
    if splice_jobs:
        stage_control._clear_steric_uniqueness_outputs(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            jobs=splice_jobs,
            clear_aggregate=True,
        )
        final_payload["tiling_results"] = tiling_results
        structured_goal["tiling_results"] = tiling_results
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    next_status, next_phase = stage_control._next_status_after_steric_uniqueness(run_dir)

    if not uniqueness_jobs:
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            run_dir=run_dir,
            status=next_status,
            phase=next_phase,
            snapshot_reason="tool_steric_uniqueness_skipped",
            message="No steric jobs in this run require uniqueness scoring; skipping tool.",
            extra={"skipped": True},
        )

    uniq_path = str(tiling_results.get("uniqueness_scored_path") or "").strip()
    if (
        splice_jobs
        and not force_stage
        and design_jobs._design_results_cover_for_jobs(final_payload, "steric", "uniqueness_scored_path", uniqueness_jobs)
    ):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            run_dir=run_dir,
            status=next_status,
            phase=next_phase,
            snapshot_reason="tool_steric_uniqueness_idempotent",
            message="Steric uniqueness outputs already exist for binding-only steric jobs; skipping rerun.",
        )
    if uniq_path and Path(uniq_path).exists() and not force_stage and not splice_jobs:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            run_dir=run_dir,
            status="steric_scoring_ready",
            phase="steric_scoring_ready",
            snapshot_reason="tool_steric_uniqueness_idempotent",
            message="Steric uniqueness outputs already exist; skipping rerun.",
            extra={"uniqueness_scored_path": uniq_path},
        )

    initial_filtering = tiling_results.get("initial_filtering") if isinstance(tiling_results.get("initial_filtering"), dict) else {}
    passed = initial_filtering.get("passed") if isinstance(initial_filtering.get("passed"), dict) else {}
    initial_tiles_path = str(passed.get("path") or "").strip()
    if not initial_tiles_path or not Path(initial_tiles_path).exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            stage_name="steric_scoring",
            phase="tool_steric_uniqueness_failed",
            error_kind="tool_steric_uniqueness_failed",
            error_message="initial_filtering_passed_path_missing",
            details={"run_dir": run_dir},
        )

    try:
        with open(initial_tiles_path, "r", encoding="utf-8") as handle:
            initial_tiles_payload = json.load(handle)
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            stage_name="steric_scoring",
            phase="tool_steric_uniqueness_failed",
            error_kind="tool_steric_uniqueness_failed",
            error_message=f"initial_tiles_load_failed: {exc}",
            details={"run_dir": run_dir, "initial_tiles_path": initial_tiles_path},
        )

    if design_jobs._tiles_json_row_count(initial_tiles_path) == 0:
        empty_uniqueness_path = os.path.join(
            os.path.dirname(initial_tiles_path),
            "steric_scored_uniqueness.json",
        )
        design_jobs._write_empty_tiles_json(
            output_path=empty_uniqueness_path,
            source_json_path=initial_tiles_path,
            note="No candidates passed the required pre-uniqueness filters.",
        )
        steric_results_by_job = design_jobs._ensure_design_results_map(
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
        )
        for job in uniqueness_jobs:
            job_id = str(job.get("job_id") or "").strip()
            if not job_id:
                continue
            job_result = steric_results_by_job.setdefault(job_id, {})
            output_dir = str(
                job.get("output_dir")
                or job_result.get("output_dir")
                or os.path.join(run_dir, "steric_jobs", job_id)
            )
            job_path = os.path.join(output_dir, "steric_scored_uniqueness.json")
            design_jobs._write_empty_tiles_json(
                output_path=job_path,
                source_json_path=initial_tiles_path,
                note="No candidates passed the required pre-uniqueness filters.",
            )
            job_result.update(
                {
                    "job_id": job_id,
                    "label": str(job.get("label") or job_id),
                    "output_dir": output_dir,
                    "uniqueness_scored_path": job_path,
                    "uniqueness_summary": {
                        "status": "complete",
                        "evaluated": 0,
                        "reason": "no_candidates_after_required_filters",
                    },
                }
            )
        tiling_results["uniqueness_scored_path"] = empty_uniqueness_path
        tiling_results["uniqueness_summary"] = {
            "status": "complete",
            "evaluated": 0,
            "reason": "no_candidates_after_required_filters",
        }
        final_payload["steric_tiling_results_by_job"] = steric_results_by_job
        structured_goal["steric_tiling_results_by_job"] = deepcopy(steric_results_by_job)
        final_payload["tiling_results"] = tiling_results
        structured_goal["tiling_results"] = tiling_results
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            run_dir=run_dir,
            status=next_status,
            phase=next_phase,
            snapshot_reason="tool_steric_uniqueness_no_candidates",
            message="No candidates passed the required filters; wrote empty uniqueness artifacts.",
            extra={"uniqueness_scored_path": empty_uniqueness_path, "evaluated": 0},
        )

    lengths: List[int] = []
    for row in (initial_tiles_payload.get("rows") or []):
        if not isinstance(row, dict):
            continue
        seq_value = str(row.get("Sequence") or row.get("sequence") or row.get("Seq") or "")
        if seq_value:
            lengths.append(len(seq_value))
    if not lengths:
        lengths = [int(tiling_results.get("tile_len") or structured_goal.get("tile_len") or 20)]

    try:
        runtime = runtime_services._goal_runtime_module()
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            stage_name="steric_scoring",
            phase="tool_steric_uniqueness_failed",
            error_kind="tool_steric_uniqueness_failed",
            error_message=f"runtime_import_failed: {exc}",
            details={"run_dir": run_dir},
            fatal=True,
        )

    transcript_id, iso_label = runtime._select_primary_transcript(structured_goal)
    _ = transcript_id
    isoform_transcripts = structured_goal.get("isoform_transcripts") if isinstance(structured_goal.get("isoform_transcripts"), dict) else {}
    all_transcripts_full = structured_goal.get("all_transcripts_full")
    if not isinstance(all_transcripts_full, dict) or not all_transcripts_full:
        try:
            loaded = runtime._load_all_transcripts_for_gene(structured_goal)
        except Exception:
            loaded = {}
        if isinstance(loaded, dict) and loaded:
            all_transcripts_full = loaded
            structured_goal["all_transcripts_full"] = loaded
            final_payload["all_transcripts_full"] = list(loaded.keys())
        else:
            all_transcripts_full = {}

    cdna_source = all_transcripts_full or isoform_transcripts or {}
    patient_fasta = runtime._resolve_patient_reference_fasta(structured_goal)
    cdna_map = runtime._build_isoform_cdna_sequences(
        cdna_source,
        structured_goal.get("species") or "human",
        reference_fasta=patient_fasta,
    )
    if not isinstance(cdna_map, dict) or not cdna_map:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            stage_name="steric_scoring",
            phase="tool_steric_uniqueness_failed",
            error_kind="tool_steric_uniqueness_failed",
            error_message="cdna_map_empty",
            details={"run_dir": run_dir},
        )

    kmer_index_by_len = runtime._build_gapmer_kmer_index_by_len(cdna_map, lengths)
    target_label_for_uniqueness = runtime._resolve_uniqueness_target_label(structured_goal, iso_label)
    if splice_jobs:
        if not design_jobs._design_results_cover_for_jobs(final_payload, "steric", "filtered_tiles_path", uniqueness_jobs):
            design_jobs._export_job_tile_views(
                run_dir=run_dir,
                structured_goal=structured_goal,
                final_payload=final_payload,
                modality="steric",
                source_json_path=initial_tiles_path,
                result_key="filtered_tiles_path",
                output_name="initial_filtering_tiles.json",
                allow_full_copy_for_empty=False,
            )
        if not design_jobs._design_results_cover_for_jobs(final_payload, "steric", "filtered_tiles_path", uniqueness_jobs):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_score_steric_uniqueness",
                stage_name="steric_scoring",
                phase="tool_steric_uniqueness_failed",
                error_kind="tool_steric_uniqueness_failed",
                error_message="steric_job_filtered_tiles_missing",
                details={"run_dir": run_dir},
            )

        runtime_export_uniqueness_csv = getattr(runtime, "_export_gapmer_uniqueness_csv", None)
        annotate_target_feature_overlaps = getattr(runtime, "_annotate_tiles_target_feature_overlaps", None)
        parameter_constraints = tiling_tools._merge_parameter_constraints(structured_goal)
        steric_results_by_job = design_jobs._ensure_design_results_map(
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
        )
        for job in uniqueness_jobs:
            job_id = str(job.get("job_id") or "").strip()
            if not job_id:
                continue
            job_result = steric_results_by_job.setdefault(job_id, {})
            filtered_job_path = str(job_result.get("filtered_tiles_path") or "").strip()
            if not filtered_job_path or not Path(filtered_job_path).exists():
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_score_steric_uniqueness",
                    stage_name="steric_scoring",
                    phase="tool_steric_uniqueness_failed",
                    error_kind="tool_steric_uniqueness_failed",
                    error_message="steric_job_filtered_tiles_missing",
                    details={"run_dir": run_dir, "job_id": job_id, "filtered_tiles_path": filtered_job_path},
                )
            try:
                with open(filtered_job_path, "r", encoding="utf-8") as handle:
                    job_payload = json.load(handle)
            except Exception as exc:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_score_steric_uniqueness",
                    stage_name="steric_scoring",
                    phase="tool_steric_uniqueness_failed",
                    error_kind="tool_steric_uniqueness_failed",
                    error_message=f"job_initial_tiles_load_failed: {exc}",
                    details={"run_dir": run_dir, "job_id": job_id, "filtered_tiles_path": filtered_job_path},
                )
            job_lengths: List[int] = []
            for row in (job_payload.get("rows") or []):
                if not isinstance(row, dict):
                    continue
                seq_value = str(row.get("Sequence") or row.get("sequence") or row.get("Seq") or "")
                if seq_value:
                    job_lengths.append(len(seq_value))
            if not job_lengths:
                job_lengths = [int(tiling_results.get("tile_len") or structured_goal.get("tile_len") or 20)]
            job_index = runtime._build_gapmer_kmer_index_by_len(cdna_map, job_lengths)
            job_uniqueness_path = runtime._annotate_gapmer_uniqueness(
                filtered_job_path,
                job_index,
                target_label_for_uniqueness,
                total_isoforms=len(cdna_map),
                output_name="steric_scored_uniqueness.json",
                transcript_catalog={label: cdna_source[label] for label in cdna_map if label in cdna_source},
                resolved_transcripts=isoform_transcripts,
            )
            if not job_uniqueness_path:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_score_steric_uniqueness",
                    stage_name="steric_scoring",
                    phase="tool_steric_uniqueness_failed",
                    error_kind="tool_steric_uniqueness_failed",
                    error_message="uniqueness_annotation_failed",
                    details={"run_dir": run_dir, "job_id": job_id, "filtered_tiles_path": filtered_job_path},
                )
            job_result["uniqueness_scored_path"] = job_uniqueness_path
            if callable(annotate_target_feature_overlaps):
                overlap_summary = annotate_target_feature_overlaps(
                    job_uniqueness_path,
                    structured_goal,
                    output_space="genomic",
                )
                if isinstance(overlap_summary, dict):
                    job_result["target_feature_overlap_annotation"] = overlap_summary
            if parameter_constraints:
                job_filter_report = runtime.filter_tiles_json(job_uniqueness_path, parameter_constraints)
                job_result["uniqueness_constraint_filtering"] = job_filter_report
                filtered_job_uniqueness = (
                    job_filter_report.get("output_path")
                    if isinstance(job_filter_report, dict)
                    else None
                )
                if (
                    isinstance(job_filter_report, dict)
                    and job_filter_report.get("applied")
                    and filtered_job_uniqueness
                    and filtered_job_uniqueness != job_uniqueness_path
                ):
                    job_result["uniqueness_scored_path_unfiltered"] = job_uniqueness_path
                    job_result["uniqueness_scored_path"] = filtered_job_uniqueness
                    job_uniqueness_path = filtered_job_uniqueness
                    if callable(annotate_target_feature_overlaps):
                        filtered_overlap_summary = annotate_target_feature_overlaps(
                            job_uniqueness_path,
                            structured_goal,
                            output_space="genomic",
                        )
                        if isinstance(filtered_overlap_summary, dict):
                            job_result["target_feature_overlap_annotation"] = filtered_overlap_summary
            if callable(runtime_export_uniqueness_csv):
                job_csv_path = os.path.join(os.path.dirname(job_uniqueness_path), "steric_uniqueness_ranked.csv")
                job_csv = runtime_export_uniqueness_csv(job_uniqueness_path, job_csv_path)
                if job_csv:
                    job_result["uniqueness_csv"] = job_csv

        final_payload["tiling_results"] = tiling_results
        structured_goal["tiling_results"] = tiling_results
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._promote_atomic_status(
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            status=next_status,
            phase=next_phase,
            message="Steric uniqueness scoring completed for binding-only steric jobs.",
            snapshot_reason="tool_steric_uniqueness_complete",
            extra={"skipped_splice_jobs": True},
        )

    uniq_path = runtime._annotate_gapmer_uniqueness(
        initial_tiles_path,
        kmer_index_by_len,
        target_label_for_uniqueness,
        total_isoforms=len(cdna_map),
        output_name="steric_scored_uniqueness.json",
        transcript_catalog={label: cdna_source[label] for label in cdna_map if label in cdna_source},
        resolved_transcripts=isoform_transcripts,
    )
    if not uniq_path:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_score_steric_uniqueness",
            stage_name="steric_scoring",
            phase="tool_steric_uniqueness_failed",
            error_kind="tool_steric_uniqueness_failed",
            error_message="uniqueness_annotation_failed",
            details={"run_dir": run_dir, "initial_tiles_path": initial_tiles_path},
        )

    tiling_results["uniqueness_scored_path"] = uniq_path
    annotate_target_feature_overlaps = getattr(runtime, "_annotate_tiles_target_feature_overlaps", None)
    if callable(annotate_target_feature_overlaps):
        overlap_summary = annotate_target_feature_overlaps(
            uniq_path,
            structured_goal,
            output_space="genomic",
        )
        if isinstance(overlap_summary, dict):
            tiling_results["target_feature_overlap_annotation"] = overlap_summary
    target_region = runtime._normalize_target_region(structured_goal.get("target_region"))
    if target_region == "utr3":
        csv_name = "utr3'_steric_uniqueness_ranked.csv"
    elif target_region == "utr5":
        csv_name = "utr5'_steric_uniqueness_ranked.csv"
    elif target_region == "cds":
        csv_name = "cds_steric_uniqueness_ranked.csv"
    else:
        csv_name = "steric_uniqueness_ranked.csv"
    csv_path = os.path.join(os.path.dirname(uniq_path), csv_name)
    csv_out = runtime._export_gapmer_uniqueness_csv(uniq_path, csv_path)
    if csv_out:
        tiling_results["uniqueness_csv"] = csv_out

    parameter_constraints = tiling_tools._merge_parameter_constraints(structured_goal)
    if parameter_constraints:
        filter_report = runtime.filter_tiles_json(uniq_path, parameter_constraints)
        tiling_results["uniqueness_constraint_filtering"] = filter_report
        filtered_path = filter_report.get("output_path") if isinstance(filter_report, dict) else None
        if isinstance(filter_report, dict) and filter_report.get("applied") and filtered_path and filtered_path != uniq_path:
            tiling_results["uniqueness_scored_path_unfiltered"] = uniq_path
            tiling_results["uniqueness_scored_path"] = filtered_path
            uniq_path = filtered_path
            if callable(annotate_target_feature_overlaps):
                filtered_overlap_summary = annotate_target_feature_overlaps(
                    uniq_path,
                    structured_goal,
                    output_space="genomic",
                )
                if isinstance(filtered_overlap_summary, dict):
                    tiling_results["target_feature_overlap_annotation"] = filtered_overlap_summary

    final_payload["tiling_results"] = tiling_results
    structured_goal["tiling_results"] = tiling_results
    if uniq_path:
        design_jobs._export_job_tile_views(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
            source_json_path=uniq_path,
            result_key="uniqueness_scored_path",
            output_name="steric_scored_uniqueness.json",
            allow_full_copy_for_empty=False,
        )
        export_uniqueness_csv = getattr(runtime, "_export_gapmer_uniqueness_csv", None)
        if callable(export_uniqueness_csv):
            steric_results_by_job = design_jobs._ensure_design_results_map(
                structured_goal=structured_goal,
                final_payload=final_payload,
                modality="steric",
            )
            for job_id, job_result in steric_results_by_job.items():
                if not isinstance(job_result, dict):
                    continue
                job_uniqueness_path = str(job_result.get("uniqueness_scored_path") or "").strip()
                if not job_uniqueness_path or not Path(job_uniqueness_path).exists():
                    continue
                job_csv_path = os.path.join(os.path.dirname(job_uniqueness_path), "steric_uniqueness_ranked.csv")
                job_csv = export_uniqueness_csv(job_uniqueness_path, job_csv_path)
                if job_csv:
                    job_result["uniqueness_csv"] = job_csv
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "steric_scoring_ready"
    state["phase"] = "steric_scoring_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_score_steric_uniqueness", "ok")
    run_state._event(state, "steric_scoring_ready", "Steric uniqueness scoring completed.")
    run_state._save_state(state_path, state, snapshot_reason="tool_steric_uniqueness_complete")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "uniqueness_scored_path": uniq_path,
    }


def _run_splice_eval_on_tiles_json(
    *,
    initial_tiles_path: str,
    structured_goal: Dict[str, Any],
    transcript_id: str,
    patient_reference_fasta: Optional[str],
    splice_sites_json: Optional[str],
    runtime: Any,
    request_calls: Any = None,
) -> Dict[str, Any]:
    splicing_eval = evaluate_splice_shifts_on_tiles(
        tiles_json_path=initial_tiles_path,
        transcript_id=transcript_id,
        structured_goal_json=json.dumps(structured_goal, ensure_ascii=False),
        pad=10,
        ref_fasta_path=patient_reference_fasta,
        splice_sites_json=splice_sites_json,
        site_window_bp=10,
    )
    if not isinstance(splicing_eval, dict) or splicing_eval.get("error"):
        if isinstance(splicing_eval, dict):
            error_result = {"error": str(splicing_eval.get("error") or "splice_eval_failed")}
            for key in ("details", "returncode", "command", "message", "species", "backend"):
                if splicing_eval.get(key) not in (None, "", [], {}):
                    error_result[key] = splicing_eval.get(key)
            return error_result
        return {"error": "splice_eval_failed"}

    try:
        with open(initial_tiles_path, "r", encoding="utf-8") as handle:
            filtered_tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"load_initial_tiles_failed: {exc}"}

    rows = filtered_tiles.get("rows") if isinstance(filtered_tiles.get("rows"), list) else []
    results = splicing_eval.get("results") if isinstance(splicing_eval.get("results"), list) else []
    from ..splice_coverage import measured_row, measured_site
    from ..splice_inputs import account_rows
    from ..splice_prediction_records import numeric_prediction
    try:
        results = account_rows(rows, results)["results"]
    except ValueError as exc:
        return {"error": str(exc)}
    min_len = len(rows)
    if not min_len:
        return {"error": "splice_eval_no_results"}

    def _fmt_float(value: Any) -> str:
        if numeric_prediction(value):
            return f"{float(value):.4f}"
        return "NA"

    site_label_set: Set[str] = set()
    focus_label = str(splicing_eval.get("focus_splice_site_label") or "").strip()
    from ..supplied_snv import SuppliedSNVs
    # A list of calls supplied for overlap checking cannot change the
    # sequence or reference already used by the predictor.
    snvs = request_calls if request_calls is not None else SuppliedSNVs(structured_goal.get("patient_reference"))
    for idx in range(min_len):
        result_entry = results[idx]
        if not isinstance(rows[idx], dict):
            rows[idx] = {"row_index": idx + 1}
        row = rows[idx]
        # A rerun must not inherit a previous skip, scoring method, or measurement.
        for field in ("delta_names", "delta_deletion", "delta_replacement", "cryptic_splice_evidence"):
            row.pop(field, None)
        delta_del = result_entry.get("delta_inclusion_deletion")
        delta_rep = result_entry.get("delta_inclusion_replacement")
        row["delta_inclusion_deletion"] = delta_del
        row["delta_inclusion_replacement"] = delta_rep
        for field in ("splice_eval_backend", "splice_eval_species", "splice_eval_model", "perturbation_model"):
            if splicing_eval.get(field) is not None:
                row[field] = splicing_eval[field]
            else:
                row.pop(field, None)
        row["splice_reference_transcript"] = transcript_id
        row["splice_reference_scope"] = "supplied_patient_fasta" if patient_reference_fasta else "reference_assembly"
        row["supplied_variant_overlap"] = snvs.annotate(row)
        row["population_variant_screen"] = "not_assessed_by_splice_prediction"
        for key in (
            "splice_eval_status",
            "splice_eval_skip_reason",
            "nearest_splice_site_distance_bp",
            "nearest_splice_site_kind",
            "nearest_splice_site_position",
            "nearest_splice_site_label",
            "nearest_splice_site_exon_index",
            "nearest_splice_site_isoform_label",
            "aso_mid",
            "aso_start",
            "aso_end",
        ):
            if result_entry.get(key) not in (None, "", [], {}):
                row[key] = result_entry.get(key)
            else:
                row.pop(key, None)

        site_deltas = result_entry.get("splice_site_deltas") if isinstance(result_entry.get("splice_site_deltas"), list) else []
        from ..splice_recommendations import preserve_splice_site_evidence
        row["splice_site_deltas"] = preserve_splice_site_evidence(
            result_entry, structured_goal.get("isoform_transcripts") or {})
        if isinstance(result_entry.get("cryptic_splice_evidence"), dict):
            row["cryptic_splice_evidence"] = deepcopy(result_entry["cryptic_splice_evidence"])
        delta_names: List[str] = []
        delta_del_values: List[str] = []
        delta_rep_values: List[str] = []
        shared_context_label: Optional[str] = None
        shared_context_delta: Optional[float] = None
        shared_context_abs: float = 0.0
        shared_context_site_kind: Optional[str] = None
        shared_context_covers_all: Optional[bool] = None
        for site_delta in site_deltas:
            if not isinstance(site_delta, dict):
                continue
            label = (
                str(site_delta.get("canonical_label") or "").strip()
                or str(site_delta.get("display_label") or "").strip()
                or str(site_delta.get("label") or "").strip()
            )
            if not label:
                continue
            site_label_set.add(label)
            site_kind = str(site_delta.get("site_kind") or "").strip().lower()
            if site_kind == "acceptor":
                del_val = site_delta.get("delta_acceptor_deletion")
                rep_val = site_delta.get("delta_acceptor_replacement")
            elif site_kind == "donor":
                del_val = site_delta.get("delta_donor_deletion")
                rep_val = site_delta.get("delta_donor_replacement")
            else:
                del_val = site_delta.get("delta_inclusion_deletion")
                rep_val = site_delta.get("delta_inclusion_replacement")
            if del_val is None:
                del_val = site_delta.get("delta_inclusion_deletion")
            if rep_val is None:
                rep_val = site_delta.get("delta_inclusion_replacement")
            if not measured_site(site_delta) or str(row.get("splice_eval_status") or "").startswith("skipped"):
                del_val = rep_val = None
            delta_names.append(label)
            delta_del_values.append(_fmt_float(del_val))
            delta_rep_values.append(_fmt_float(rep_val))
            if bool(site_delta.get("covers_all_isoforms")):
                for candidate in (del_val, rep_val):
                    if not isinstance(candidate, (int, float)):
                        continue
                    abs_val = abs(float(candidate))
                    if math.isfinite(abs_val) and (shared_context_label is None or abs_val > shared_context_abs):
                        shared_context_abs = abs_val
                        shared_context_delta = float(candidate)
                        shared_context_label = label
                        shared_context_site_kind = site_kind or None
                        shared_context_covers_all = True

        if not delta_names and focus_label:
            delta_names = [focus_label]
            delta_del_values = [_fmt_float(delta_del)]
            delta_rep_values = [_fmt_float(delta_rep)]
            site_label_set.add(focus_label)

        if delta_names:
            row["delta_names"] = ", ".join(delta_names)
            row["delta_deletion"] = ", ".join(delta_del_values)
            row["delta_replacement"] = ", ".join(delta_rep_values)
        row["shared_context_label"] = shared_context_label
        row["shared_context_delta"] = shared_context_delta
        row["shared_context_abs_delta"] = shared_context_abs if shared_context_label is not None else None
        row["shared_context_site_kind"] = shared_context_site_kind
        row["shared_context_covers_all"] = shared_context_covers_all

    schema = filtered_tiles.get("schema") if isinstance(filtered_tiles.get("schema"), dict) else {}
    columns_map = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns_map["delta_inclusion_deletion"] = "number"
    columns_map["delta_inclusion_replacement"] = "number"
    columns_map["splice_site_deltas"] = "array"
    columns_map["delta_names"] = "string"
    columns_map["delta_deletion"] = "string"
    columns_map["delta_replacement"] = "string"
    columns_map["shared_context_label"] = "string"
    columns_map["shared_context_delta"] = "number"
    columns_map["shared_context_abs_delta"] = "number"
    columns_map["shared_context_site_kind"] = "string"
    columns_map["shared_context_covers_all"] = "boolean"
    columns_map["splice_eval_status"] = "string"
    for field in ("splice_eval_backend", "splice_eval_species", "splice_eval_model",
                  "splice_reference_transcript", "splice_reference_scope", "population_variant_screen"):
        columns_map[field] = "string"
    columns_map["perturbation_model"] = "object"
    columns_map["supplied_variant_overlap"] = "object"
    columns_map["splice_eval_skip_reason"] = "string"
    columns_map["nearest_splice_site_distance_bp"] = "number"
    columns_map["nearest_splice_site_kind"] = "string"
    columns_map["nearest_splice_site_position"] = "integer"
    columns_map["nearest_splice_site_label"] = "string"
    columns_map["nearest_splice_site_exon_index"] = "integer"
    columns_map["nearest_splice_site_isoform_label"] = "string"
    columns_map["aso_mid"] = "integer"
    columns_map["aso_start"] = "integer"
    columns_map["aso_end"] = "integer"
    schema["columns"] = columns_map
    filtered_tiles["schema"] = schema

    scored_path = os.path.join(os.path.dirname(initial_tiles_path), "scored_tiles.json")
    try:
        write_tile_table(scored_path, filtered_tiles)
    except Exception as exc:
        return {"error": f"write_scored_tiles_failed: {exc}"}

    repeat_risk_summary = _annotate_repeat_risk_json(
        tiles_json_path=scored_path,
        structured_goal=structured_goal,
        primary_transcript_id=transcript_id,
        patient_reference_fasta=patient_reference_fasta,
        splice_eval=True,
        modality="steric",
    )

    scored_path_unfiltered = ""
    constraint_filtering: Optional[Dict[str, Any]] = None
    parameter_constraints = tiling_tools._merge_parameter_constraints(structured_goal)
    if parameter_constraints:
        filter_report = runtime.filter_tiles_json(scored_path, parameter_constraints)
        constraint_filtering = filter_report if isinstance(filter_report, dict) else {"error": "constraint_filtering_invalid"}
        filtered_path = constraint_filtering.get("output_path") if isinstance(constraint_filtering, dict) else None
        if (
            isinstance(constraint_filtering, dict)
            and constraint_filtering.get("applied")
            and filtered_path
            and filtered_path != scored_path
        ):
            scored_path_unfiltered = scored_path
            scored_path = str(filtered_path)

    annotate_target_feature_overlaps = getattr(runtime, "_annotate_tiles_target_feature_overlaps", None)
    overlap_summary = None
    overlap_summary_unfiltered = None
    if callable(annotate_target_feature_overlaps):
        if scored_path_unfiltered:
            overlap_summary_unfiltered = annotate_target_feature_overlaps(
                scored_path_unfiltered,
                structured_goal,
                output_space="genomic",
            )
        overlap_summary = annotate_target_feature_overlaps(
            scored_path,
            structured_goal,
            output_space="genomic",
        )

    evaluated_count = sum(measured_row(row) for row in rows)
    skipped_count = len(rows) - evaluated_count

    splice_eval_summary = {
        "path": scored_path,
        "count": min_len,
        "evaluated": evaluated_count,
        "skipped_count": skipped_count,
        "sites": sorted(list(site_label_set)),
    }
    for key in ("splice_eval_backend", "splice_eval_species", "splice_eval_model", "perturbation_model", "runtime_recovery"):
        if splicing_eval.get(key):
            splice_eval_summary[key] = splicing_eval.get(key)
    if isinstance(repeat_risk_summary, dict):
        splice_eval_summary["repeat_risk"] = repeat_risk_summary
    result: Dict[str, Any] = {
        "scored_tiles_path": scored_path,
        "splice_transformer": splice_eval_summary,
        "sites": splice_eval_summary["sites"],
        "count": min_len,
        "evaluated": evaluated_count,
        "skipped_count": skipped_count,
    }
    if scored_path_unfiltered:
        result["scored_tiles_path_unfiltered"] = scored_path_unfiltered
    if isinstance(overlap_summary_unfiltered, dict):
        result["target_feature_overlap_annotation_unfiltered"] = overlap_summary_unfiltered
    if isinstance(overlap_summary, dict):
        result["target_feature_overlap_annotation"] = overlap_summary
    if isinstance(constraint_filtering, dict):
        result["constraint_filtering"] = constraint_filtering
    return result


def _annotate_repeat_risk_json(
    *,
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
    primary_transcript_id: Optional[str] = None,
    patient_reference_fasta: Optional[str] = None,
    splice_eval: bool = False,
    modality: str = "steric",
) -> Dict[str, Any]:
    if not tiles_json_path or not Path(tiles_json_path).exists():
        return {"error": "repeat_risk_tiles_missing"}
    try:
        return annotate_repeat_risk_for_tiles_json(
            tiles_json_path,
            structured_goal if isinstance(structured_goal, dict) else {},
            primary_transcript_id=primary_transcript_id,
            ref_fasta_path=patient_reference_fasta,
            splice_eval=splice_eval,
            modality=modality,
        )
    except Exception as exc:
        return {"error": f"repeat_risk_annotation_failed: {exc}"}


def _goal_for_splice_eval_job(
    *,
    structured_goal: Dict[str, Any],
    job: Dict[str, Any],
    splice_sites: List[Dict[str, Any]],
) -> Dict[str, Any]:
    job_goal = deepcopy(structured_goal) if isinstance(structured_goal, dict) else {}
    if not isinstance(job_goal, dict):
        return {}

    region_rows = design_jobs._normalize_region_rows(job.get("region_rows"))
    if not region_rows:
        return job_goal

    requested_site_kind = str(job.get("site_kind") or "").strip().lower()
    if requested_site_kind not in {"acceptor", "donor"}:
        requested_site_kind = ""

    matched_exon_indices: Set[int] = set()
    for site in splice_sites if isinstance(splice_sites, list) else []:
        if not isinstance(site, dict):
            continue
        site_kind = str(site.get("site_kind") or "").strip().lower()
        if requested_site_kind and site_kind and site_kind != requested_site_kind:
            continue
        exon_index = site.get("exon_index")
        if not isinstance(exon_index, int):
            continue
        site_kinds = [requested_site_kind] if requested_site_kind else ["acceptor", "donor"]
        for kind in site_kinds:
            site_window = site.get(kind)
            if not isinstance(site_window, dict):
                continue
            chrom = str(site_window.get("chrom") or "").strip()
            position = site_window.get("position")
            if not chrom or not isinstance(position, int):
                continue
            matched = False
            for row in region_rows:
                row_chrom = str(row[0] or "").strip()
                try:
                    start0 = int(row[1])
                    end_bp = int(row[2])
                except Exception:
                    continue
                if row_chrom == chrom and start0 < int(position) <= end_bp:
                    matched_exon_indices.add(int(exon_index))
                    matched = True
                    break
            if matched:
                break

    if len(matched_exon_indices) == 1:
        job_goal["exon_label"] = next(iter(matched_exon_indices))
    else:
        job_goal.pop("exon_label", None)
    return job_goal


@function_tool
def tool_run_splice_eval(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic steric tool: run splice-shift scoring and write scored steric tiles."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_run_splice_eval",
        stage_name="splice_eval",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="splice_eval",
        invalidation_default_summary="Splice evaluation rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    if not stage_control._resolve_run_splice_eval(run_dir):
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            run_dir=run_dir,
            status="splice_eval_ready",
            phase="splice_eval_ready",
            snapshot_reason="tool_splice_eval_skipped",
            message="Splice evaluation not required for this run; skipping tool.",
            extra={"skipped": True},
        )

    context = tiling_tools._load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
    initial_filtering = tiling_results.get("initial_filtering") if isinstance(tiling_results.get("initial_filtering"), dict) else {}
    initial_tiles_info = initial_filtering.get("passed") if isinstance(initial_filtering.get("passed"), dict) else {}
    initial_tiles_path = str(initial_tiles_info.get("path") or "").strip()
    if not initial_tiles_path or not Path(initial_tiles_path).exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            stage_name="splice_eval",
            phase="tool_splice_eval_failed",
            error_kind="tool_splice_eval_failed",
            error_message="initial_filtering_passed_path_missing",
            details={"run_dir": run_dir},
        )

    steric_jobs = design_jobs._get_design_jobs(final_payload, "steric")
    eligible_jobs = design_jobs._steric_jobs_requiring_splice_eval(final_payload, structured_goal)
    if eligible_jobs:
        from ..review_limits import local_seconds
        local_seconds()
        stage_control._clear_steric_uniqueness_outputs(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            jobs=eligible_jobs,
            clear_aggregate=True,
        )
        final_payload["tiling_results"] = tiling_results
        structured_goal["tiling_results"] = tiling_results
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    if steric_jobs and not eligible_jobs:
        tiling_results["splice_transformer"] = {
            "skipped": True,
            "reason": "No steric design jobs in this run require splice evaluation.",
        }
        tiling_results.pop("scored_tiles_path", None)
        tiling_results.pop("scored_tiles_path_unfiltered", None)
        tiling_results.pop("constraint_filtering", None)
        final_payload["tiling_results"] = tiling_results
        structured_goal["tiling_results"] = tiling_results
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            run_dir=run_dir,
            status="splice_eval_ready",
            phase="splice_eval_ready",
            snapshot_reason="tool_splice_eval_no_eligible_jobs",
            message="No steric jobs require splice evaluation; skipping tool.",
            extra={"skipped": True},
        )

    if eligible_jobs and design_jobs._tiles_json_row_count(initial_tiles_path) == 0:
        aggregate_scored_path = os.path.join(run_dir, "tiling", "scored_tiles.json")
        design_jobs._write_empty_tiles_json(
            output_path=aggregate_scored_path,
            source_json_path=initial_tiles_path,
            note="No candidates passed the required pre-splice filters.",
        )
        steric_results_by_job = design_jobs._ensure_design_results_map(
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
        )
        eligible_job_ids: List[str] = []
        for job in eligible_jobs:
            job_id = str(job.get("job_id") or "").strip()
            if not job_id:
                continue
            eligible_job_ids.append(job_id)
            job_result = steric_results_by_job.setdefault(job_id, {})
            output_dir = str(
                job.get("output_dir")
                or job_result.get("output_dir")
                or os.path.join(run_dir, "steric_jobs", job_id)
            )
            job_scored_path = os.path.join(output_dir, "scored_tiles.json")
            design_jobs._write_empty_tiles_json(
                output_path=job_scored_path,
                source_json_path=initial_tiles_path,
                note="No candidates passed the required pre-splice filters.",
            )
            job_result.update(
                {
                    "job_id": job_id,
                    "label": str(job.get("label") or job_id),
                    "output_dir": output_dir,
                    "scored_tiles_path": job_scored_path,
                    "splice_transformer": {
                        "status": "complete",
                        "evaluated": 0,
                        "reason": "no_candidates_after_required_filters",
                    },
                }
            )
        splice_eval_summary = {
            "status": "complete",
            "path": aggregate_scored_path,
            "evaluated": 0,
            "actual_evaluated": 0,
            "reused_job_count": 0,
            "sites": [],
            "job_count": len(eligible_job_ids),
            "job_ids": sorted(eligible_job_ids),
            "reason": "no_candidates_after_required_filters",
        }
        tiling_results["scored_tiles_path"] = aggregate_scored_path
        tiling_results["splice_transformer"] = splice_eval_summary
        final_payload["steric_tiling_results_by_job"] = steric_results_by_job
        structured_goal["steric_tiling_results_by_job"] = deepcopy(steric_results_by_job)
        final_payload["tiling_results"] = tiling_results
        structured_goal["tiling_results"] = tiling_results
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            run_dir=run_dir,
            status="splice_eval_ready",
            phase="splice_eval_ready",
            snapshot_reason="tool_splice_eval_no_candidates",
            message="No candidates passed the required filters; wrote empty splice-evaluation artifacts.",
            extra={"scored_tiles_path": aggregate_scored_path, "evaluated": 0},
        )

    if (
        tiling_results.get("scored_tiles_path")
        and Path(str(tiling_results.get("scored_tiles_path") or "").strip()).exists()
        and not force_stage
        and design_jobs._design_results_cover_for_jobs(final_payload, "steric", "scored_tiles_path", eligible_jobs)
    ):
        from ..splice_coverage import measured_row
        existing = run_state._read_json(Path(tiling_results["scored_tiles_path"]))
        existing_rows = existing.get("rows", []) if isinstance(existing, dict) else []
        if existing_rows and not any(measured_row(row) for row in existing_rows if isinstance(row, dict)):
            return checkpoint_store._tool_failure(state=state, state_path=state_path, tool_name="tool_run_splice_eval",
                stage_name="splice_eval", phase="tool_splice_eval_failed", error_kind="splice_predictions_unavailable",
                error_message="The saved table contains no measured splice predictions.",
                details={"scored_tiles_path": tiling_results["scored_tiles_path"]})
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            run_dir=run_dir,
            status="splice_eval_ready",
            phase="splice_eval_ready",
            snapshot_reason="tool_splice_eval_idempotent",
            message="Splice evaluation outputs already exist for splice-eligible steric jobs; skipping rerun.",
        )

    try:
        runtime = runtime_services._goal_runtime_module()
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            stage_name="splice_eval",
            phase="tool_splice_eval_failed",
            error_kind="tool_splice_eval_failed",
            error_message=f"runtime_import_failed: {exc}",
            details={"run_dir": run_dir},
            fatal=True,
        )

    steric_results_by_job = design_jobs._ensure_design_results_map(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
    )
    if eligible_jobs and not design_jobs._design_results_cover_for_jobs(final_payload, "steric", "filtered_tiles_path", eligible_jobs):
        design_jobs._export_job_tile_views(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
            source_json_path=initial_tiles_path,
            result_key="filtered_tiles_path",
            output_name="initial_filtering_tiles.json",
            allow_full_copy_for_empty=False,
        )
    if eligible_jobs:
        sync_summary = design_jobs._sync_offtarget_expression_to_design_result_tiles(
            source_json_path=initial_tiles_path,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
            result_key="filtered_tiles_path",
        )
        initial_filtering["off_target_expression_job_sync"] = sync_summary
        tiling_results["initial_filtering"] = initial_filtering
        final_payload["tiling_results"] = tiling_results
        structured_goal["tiling_results"] = tiling_results

    transcript_id, iso_label = runtime._select_primary_transcript(structured_goal)
    if not transcript_id:
        resolved_id, origin = runtime._recommend_transcript_for_splice_eval(
            structured_goal,
            user_request=str(state.get("request") or ""),
            allow_interactive=False,
        )
        if resolved_id:
            from ..transcript_choice import remember_automatic_reference
            transcript_id = resolved_id
            remember_automatic_reference(structured_goal, resolved_id, origin)
        else:
            tiling_results["splice_transformer"] = {
                "skipped": True,
                "reason": "Splice evaluation disabled: transcript could not be resolved.",
            }
            final_payload["tiling_results"] = tiling_results
            structured_goal["tiling_results"] = tiling_results
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return stage_control._finish_stage_idempotent(
                state=state,
                state_path=state_path,
                tool_name="tool_run_splice_eval",
                run_dir=run_dir,
                status="splice_eval_ready",
                phase="splice_eval_ready",
                snapshot_reason="tool_splice_eval_transcript_unresolved",
                message="Splice evaluation skipped because transcript could not be resolved.",
                extra={"skipped": True},
            )

    repaired_splice_plan = routing_sites._repair_splice_site_plan_from_resolved_isoforms(structured_goal)
    if repaired_splice_plan:
        final_payload["splice_site_plan"] = repaired_splice_plan
        if isinstance(structured_goal.get("splice_site_comparisons"), list):
            final_payload["splice_site_comparisons"] = structured_goal["splice_site_comparisons"]
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    splice_sites = runtime._build_splice_sites_for_eval(structured_goal, None, window_bp=10)
    if not splice_sites and iso_label:
        splice_sites = runtime._build_splice_sites_for_eval(structured_goal, iso_label, window_bp=10)
    splice_sites_json = json.dumps({"sites": splice_sites}, ensure_ascii=False) if splice_sites else None
    patient_reference_fasta = None
    patient_ref_payload = structured_goal.get("patient_reference") if isinstance(structured_goal.get("patient_reference"), dict) else None
    if isinstance(patient_ref_payload, dict):
        patient_reference_fasta = patient_ref_payload.get("fasta_path")

    eligible_job_ids = {str(job.get("job_id") or "").strip() for job in eligible_jobs if str(job.get("job_id") or "").strip()}
    for job_id, job_result in steric_results_by_job.items():
        if not isinstance(job_result, dict) or job_id in eligible_job_ids:
            continue
        job_result.pop("scored_tiles_path", None)
        job_result.pop("scored_tiles_path_unfiltered", None)
        job_result.pop("constraint_filtering", None)
        job_result.pop("splice_transformer", None)

    job_scored_paths: List[str] = []
    job_scored_unfiltered_paths: List[str] = []
    site_label_set: Set[str] = set()
    total_evaluated = 0
    actual_evaluated = 0
    reused_job_count = 0
    constraint_applied = False
    splice_eval_cache: Dict[str, Dict[str, Any]] = {}
    from ..request_variant_file import from_user_request
    from ..splice_invocation_identity import InvocationIdentity, evaluation_assets
    request_calls = (from_user_request(target_questions._user_authored_request_text(state.get("request")), structured_goal)
                     if eligible_jobs else None)
    invocation_identity = InvocationIdentity()
    identity_reference, identity_backend, identity_assets = evaluation_assets(structured_goal, patient_reference_fasta)
    for job in eligible_jobs:
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            continue
        job_result = steric_results_by_job.setdefault(job_id, {})
        job_result["job_id"] = job_id
        job_result["label"] = str(job.get("label") or job_id)
        job_result["output_dir"] = str(job.get("output_dir") or job_result.get("output_dir") or str(run_state._write_run_path(run_dir, "steric_jobs", job_id)))
        initial_job_tiles_path = str(job_result.get("filtered_tiles_path") or "").strip()
        if not initial_job_tiles_path or not Path(initial_job_tiles_path).exists():
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_splice_eval",
                stage_name="splice_eval",
                phase="tool_splice_eval_failed",
                error_kind="tool_splice_eval_failed",
                error_message="steric_job_filtered_tiles_missing",
                details={"run_dir": run_dir, "job_id": job_id, "filtered_tiles_path": initial_job_tiles_path},
            )
        job_goal = _goal_for_splice_eval_job(
            structured_goal=structured_goal,
            job=job,
            splice_sites=splice_sites,
        )
        cache_key = invocation_identity.key(tiles=initial_job_tiles_path, goal=job_goal,
            transcript=transcript_id, sites=splice_sites_json, reference=identity_reference,
            backend=identity_backend, assets=identity_assets)
        if cache_key and request_calls is not None:
            from ..artifact_io import json_sha256
            cache_key = json_sha256({"prediction": cache_key, "listed_substitutions": request_calls.identity()})
        cached_eval = splice_eval_cache.get(cache_key) if cache_key else None
        job_result["splice_eval_input_sha256"] = cache_key
        if cached_eval:
            job_eval = design_jobs._clone_splice_eval_result_for_job(cached_eval, job_result["output_dir"])
            reused_job_count += 1
            job_result["splice_eval_reused_from"] = str(cached_eval.get("source_job_id") or "")
        else:
            job_eval = _run_splice_eval_on_tiles_json(
                initial_tiles_path=initial_job_tiles_path,
                structured_goal=job_goal,
                transcript_id=transcript_id,
                patient_reference_fasta=patient_reference_fasta,
                splice_sites_json=splice_sites_json,
                runtime=runtime,
                request_calls=request_calls,
            )
        if job_eval.get("error"):
            splice_eval_error = {
                key: value
                for key, value in job_eval.items()
                if key != "error" and value not in (None, "", [], {})
            }
            failure_details = {"run_dir": run_dir, "job_id": job_id, "transcript_id": transcript_id}
            if splice_eval_error:
                failure_details["splice_eval_error"] = splice_eval_error
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_splice_eval",
                stage_name="splice_eval",
                phase="tool_splice_eval_failed",
                error_kind="tool_splice_eval_failed",
                error_message=str(job_eval.get("error")),
                details=failure_details,
            )
        if not cached_eval:
            cached_entry = dict(job_eval)
            cached_entry["source_job_id"] = job_id
            if cache_key:
                splice_eval_cache[cache_key] = cached_entry
            actual_evaluated += int(job_eval.get("evaluated") or 0)
        scored_tiles_path = str(job_eval.get("scored_tiles_path") or "").strip()
        if not scored_tiles_path or not Path(scored_tiles_path).exists():
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_splice_eval",
                stage_name="splice_eval",
                phase="tool_splice_eval_failed",
                error_kind="tool_splice_eval_failed",
                error_message="steric_job_scored_tiles_missing",
                details={"run_dir": run_dir, "job_id": job_id},
            )
        job_result["scored_tiles_path"] = scored_tiles_path
        if job_eval.get("scored_tiles_path_unfiltered"):
            job_result["scored_tiles_path_unfiltered"] = job_eval["scored_tiles_path_unfiltered"]
            job_scored_unfiltered_paths.append(str(job_eval["scored_tiles_path_unfiltered"]))
        else:
            job_result.pop("scored_tiles_path_unfiltered", None)
        if isinstance(job_eval.get("constraint_filtering"), dict):
            job_result["constraint_filtering"] = job_eval["constraint_filtering"]
            constraint_applied = constraint_applied or bool(job_eval["constraint_filtering"].get("applied"))
        else:
            job_result.pop("constraint_filtering", None)
        if isinstance(job_eval.get("splice_transformer"), dict):
            job_result["splice_transformer"] = job_eval["splice_transformer"]
        if isinstance(job_goal.get("exon_label"), int):
            job_result["splice_eval_exon_index"] = int(job_goal["exon_label"])
        else:
            job_result.pop("splice_eval_exon_index", None)
        if not cached_eval:
            job_result.pop("splice_eval_reused_from", None)
        total_evaluated += int(job_eval.get("evaluated") or 0)
        site_label_set.update(str(site) for site in (job_eval.get("sites") or []) if str(site).strip())
        job_scored_paths.append(scored_tiles_path)

    if not job_scored_paths:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            stage_name="splice_eval",
            phase="tool_splice_eval_failed",
            error_kind="tool_splice_eval_failed",
            error_message="splice_eval_no_job_outputs",
            details={"run_dir": run_dir},
        )

    aggregate_scored_path = str(run_state._write_run_path(run_dir, "tiling", "scored_tiles.json"))
    merge_result = design_jobs._merge_tiles_json_outputs(
        source_paths=job_scored_paths,
        output_path=aggregate_scored_path,
        notes="Merged splice-evaluated steric job outputs for splice-eligible jobs.",
    )
    if merge_result.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_splice_eval",
            stage_name="splice_eval",
            phase="tool_splice_eval_failed",
            error_kind="tool_splice_eval_failed",
            error_message=str(merge_result.get("error")),
            details={"run_dir": run_dir},
        )

    tiling_results["scored_tiles_path"] = str(merge_result.get("path") or aggregate_scored_path)
    aggregate_repeat_risk_summary = summarize_repeat_risk_for_tiles_json(tiling_results["scored_tiles_path"])
    if job_scored_unfiltered_paths:
        unfiltered_merge_path = str(run_state._write_run_path(run_dir, "tiling", "scored_tiles.unfiltered.json"))
        unfiltered_merge = design_jobs._merge_tiles_json_outputs(
            source_paths=job_scored_unfiltered_paths,
            output_path=unfiltered_merge_path,
            notes="Merged unconstrained splice-evaluated steric job outputs for splice-eligible jobs.",
        )
        if not unfiltered_merge.get("error"):
            tiling_results["scored_tiles_path_unfiltered"] = str(unfiltered_merge.get("path") or unfiltered_merge_path)
    else:
        tiling_results.pop("scored_tiles_path_unfiltered", None)

    splice_eval_summary = {
        "path": tiling_results["scored_tiles_path"],
        "evaluated": total_evaluated,
        "actual_evaluated": actual_evaluated,
        "reused_job_count": reused_job_count,
        "sites": sorted(site_label_set),
        "job_count": len(job_scored_paths),
        "job_ids": sorted(eligible_job_ids),
    }
    aggregate_backend_info = runtime_services.resolve_splice_eval_backend(structured_goal.get("species"))
    if not aggregate_backend_info.get("error"):
        splice_eval_summary["splice_eval_backend"] = aggregate_backend_info.get("backend")
        splice_eval_summary["splice_eval_species"] = aggregate_backend_info.get("species")
        splice_eval_summary["splice_eval_model"] = aggregate_backend_info.get("model")
    if isinstance(aggregate_repeat_risk_summary, dict) and not aggregate_repeat_risk_summary.get("error"):
        splice_eval_summary["repeat_risk"] = aggregate_repeat_risk_summary
    tiling_results["splice_transformer"] = splice_eval_summary
    if constraint_applied:
        tiling_results["constraint_filtering"] = {
            "applied": True,
            "mode": "per_job",
            "job_ids": sorted(eligible_job_ids),
            "output_path": tiling_results["scored_tiles_path"],
        }
    else:
        tiling_results.pop("constraint_filtering", None)

    final_payload["tiling_results"] = tiling_results
    structured_goal["tiling_results"] = tiling_results
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    if total_evaluated == 0:
        return checkpoint_store._tool_failure(state=state, state_path=state_path, tool_name="tool_run_splice_eval",
            stage_name="splice_eval", phase="tool_splice_eval_failed", error_kind="splice_predictions_unavailable",
            error_message="No candidate has a measured splice prediction. See per-row coverage in scored_tiles.json.",
            details={"run_dir": run_dir, "scored_tiles_path": tiling_results["scored_tiles_path"],
                     "splice_transformer": splice_eval_summary})

    state["status"] = "splice_eval_ready"
    state["phase"] = "splice_eval_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_run_splice_eval", "ok")
    run_state._event(
        state,
        "splice_eval_ready",
        f"Atomic splice evaluation completed for {actual_evaluated} ASOs across {len(job_scored_paths)} steric jobs (reused {reused_job_count} duplicate job inputs).",
    )
    run_state._save_state(state_path, state, snapshot_reason="tool_splice_eval_complete")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "scored_tiles_path": tiling_results.get("scored_tiles_path"),
        "splice_transformer": splice_eval_summary,
    }
