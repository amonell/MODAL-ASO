"""Configure, run and collect tiling jobs and apply initial filters."""

import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import (
    checkpoints as checkpoint_store, jobs as design_jobs, orthologs as ortholog_selection,
    recommendations as panel_review, route_sites as routing_sites, runtime as runtime_services,
    stage as stage_control, state as run_state,
)
from .runtime import _coerce_positive_int
from agents import function_tool
from aso_agents.parameter_constraints import parse_parameter_constraints
from aso_agents.runtime_binaries import (
    bind_snakemake_command, ensure_snakemake, refresh_runtime_path, snakemake_install_hint,
)
from aso_agents.tiling_agent import collect_results_json


@function_tool
def tool_emit_tiling_config(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic region tool: emit tiling configuration artifacts before steric tiling execution."""
    from . import regions as region_tools
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_emit_tiling_config",
        stage_name="region_assembly",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="region_assembly",
        invalidation_default_summary="Tiling-config rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    context = _load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    _materialize_atomic_homopolymer_constraints(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
    )
    existing_cfg = final_payload.get("tiling_config") if isinstance(final_payload.get("tiling_config"), dict) else {}
    existing_group_configs = (
        final_payload.get("tiling_group_configs")
        if isinstance(final_payload.get("tiling_group_configs"), list)
        else []
    )
    existing_cfg_path = str(existing_cfg.get("config_path") or "").strip()
    if (existing_cfg or existing_group_configs) and not force_stage:
        if not existing_cfg_path or Path(existing_cfg_path).exists():
            return stage_control._finish_stage_idempotent(
                state=state,
                state_path=state_path,
                tool_name="tool_emit_tiling_config",
                run_dir=run_dir,
                status="tiling_config_ready",
                phase="tiling_config_ready",
                snapshot_reason="tool_emit_tiling_config_idempotent",
                message="Tiling config already exists; skipping rerun.",
                extra={"tiling_config": existing_cfg or {"group_count": len(existing_group_configs)}},
            )

    bed_rows = (
        structured_goal.get("steric_bed", {}).get("rows")
        if isinstance(structured_goal.get("steric_bed"), dict)
        else None
    )
    if not isinstance(bed_rows, list) or not bed_rows:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_emit_tiling_config",
            stage_name="region_assembly",
            phase="tool_emit_tiling_config_failed",
            error_kind="tool_emit_tiling_config_failed",
            error_message="steric_bed_rows_missing",
            details={"run_dir": run_dir},
            fatal=True,
        )

    emitted = region_tools._emit_steric_group_tiling_configs(
        run_dir=run_dir,
        structured_goal=structured_goal,
        final_payload=final_payload,
        bed_rows=bed_rows,
    )
    if emitted.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_emit_tiling_config",
            stage_name="region_assembly",
            phase="tool_emit_tiling_config_failed",
            error_kind="tool_emit_tiling_config_failed",
            error_message=str(emitted.get("error") or "tiling_config_invalid"),
            details={"run_dir": run_dir, "group_id": emitted.get("group_id")},
        )

    tiling_group_configs = emitted.get("configs") if isinstance(emitted.get("configs"), list) else []
    tiling_config = emitted.get("summary") if isinstance(emitted.get("summary"), dict) else {}
    final_payload["tiling_group_configs"] = tiling_group_configs
    structured_goal["tiling_group_configs"] = deepcopy(tiling_group_configs)
    final_payload["tiling_config"] = tiling_config
    structured_goal["tiling_config"] = deepcopy(tiling_config)
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_emit_tiling_config",
        status="tiling_config_ready",
        phase="tiling_config_ready",
        message="Tiling configuration emitted.",
        snapshot_reason="tool_emit_tiling_config_complete",
        extra={
            "tiling_config": tiling_config,
            "tiling_group_count": len(tiling_group_configs),
        },
    )


def _load_goal_context_from_run_dir(run_dir: str) -> Dict[str, Any]:
    payload = checkpoint_store._load_goal_intake_payload(run_dir)
    final_payload = payload.get("final_payload") if isinstance(payload.get("final_payload"), dict) else {}
    structured_goal = final_payload.get("structured_goal") if isinstance(final_payload.get("structured_goal"), dict) else {}
    request_envelope = (
        payload.get("request_envelope")
        if isinstance(payload.get("request_envelope"), dict)
        else final_payload.get("request_envelope")
        if isinstance(final_payload.get("request_envelope"), dict)
        else {}
    )
    if not structured_goal:
        structured_goal_path = run_state._run_path(run_dir, "structured_goal.json")
        if structured_goal_path.exists():
            try:
                structured_goal_candidate = run_state._read_json(structured_goal_path)
            except Exception:
                structured_goal_candidate = {}
            if isinstance(structured_goal_candidate, dict):
                structured_goal = structured_goal_candidate
                final_payload["structured_goal"] = structured_goal
    if not isinstance(final_payload, dict):
        final_payload = {}
    if not isinstance(structured_goal, dict):
        structured_goal = {}
    if structured_goal:
        # Keep final_payload usable even if it was reconstructed from a partial
        # source by mirroring structured_goal keys when missing.
        for key, value in structured_goal.items():
            if key not in final_payload:
                final_payload[key] = value
        final_payload["structured_goal"] = structured_goal
    if request_envelope:
        final_payload["request_envelope"] = request_envelope
    return {
        "payload": payload if isinstance(payload, dict) else {},
        "final_payload": final_payload,
        "structured_goal": structured_goal,
        "request_envelope": request_envelope,
    }


def _request_text_from_payload(payload: Dict[str, Any], run_dir: str) -> str:
    request_text = str(payload.get("request") or "").strip() if isinstance(payload, dict) else ""
    if request_text:
        return request_text
    request_path = run_state._run_path(run_dir, "request.txt")
    if not request_path.exists():
        return ""
    try:
        return request_path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _atomic_homopolymer_snapshot(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    snapshot: Dict[str, Any] = {}
    for key in ("parameter_constraints", "homopolymer_max_run", "homopolymer_limits", "homopolymers"):
        snapshot[f"structured_goal.{key}"] = deepcopy(structured_goal.get(key))
    if isinstance(final_payload, dict):
        for key in ("parameter_constraints", "homopolymer_max_run", "homopolymer_limits", "homopolymers"):
            snapshot[f"final_payload.{key}"] = deepcopy(final_payload.get(key))
    return snapshot


def _ensure_atomic_homopolymer_constraints_in_goal(
    structured_goal: Dict[str, Any],
    *,
    user_request: str = "",
) -> None:
    if not isinstance(structured_goal, dict):
        return

    runtime = runtime_services._goal_runtime_module()
    ensure_constraint = getattr(runtime, "_ensure_homopolymer_constraint", None)
    if callable(ensure_constraint):
        ensure_constraint(structured_goal, user_request or "")

    allow_homopolymers = getattr(runtime, "_allows_homopolymer_runs", None)
    apply_allow_all = getattr(runtime, "_apply_allow_all_homopolymers", None)
    if callable(allow_homopolymers) and callable(apply_allow_all) and allow_homopolymers(structured_goal):
        parameter_constraints = structured_goal.get("parameter_constraints")
        if not isinstance(parameter_constraints, dict):
            parameter_constraints = {}
            structured_goal["parameter_constraints"] = parameter_constraints
        apply_allow_all(structured_goal, parameter_constraints)


def _sync_atomic_homopolymer_payload(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> None:
    if not isinstance(structured_goal, dict) or not isinstance(final_payload, dict):
        return
    for key in ("parameter_constraints", "homopolymer_max_run", "homopolymer_limits", "homopolymers"):
        if key in structured_goal:
            final_payload[key] = deepcopy(structured_goal.get(key))
        else:
            final_payload.pop(key, None)


def _materialize_atomic_homopolymer_constraints(
    *,
    run_dir: str,
    payload: Dict[str, Any],
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> Dict[str, Any]:
    if not isinstance(structured_goal, dict) or not structured_goal:
        return {"changed": False}

    before = _atomic_homopolymer_snapshot(structured_goal, final_payload)
    _ensure_atomic_homopolymer_constraints_in_goal(
        structured_goal,
        user_request=_request_text_from_payload(payload, run_dir),
    )
    _sync_atomic_homopolymer_payload(structured_goal, final_payload)
    after = _atomic_homopolymer_snapshot(structured_goal, final_payload)
    changed = before != after
    if changed:
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    parameter_constraints = (
        final_payload.get("parameter_constraints")
        if isinstance(final_payload.get("parameter_constraints"), dict)
        else {}
    )
    return {
        "changed": changed,
        "parameter_constraints": deepcopy(parameter_constraints),
    }


def _merge_parameter_constraints(structured_goal: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(structured_goal, dict):
        _ensure_atomic_homopolymer_constraints_in_goal(structured_goal)
        normalized = parse_parameter_constraints("", structured_goal)
        return normalized if isinstance(normalized, dict) else {}
    return {}


def _steric_tiling_physical_results_present(group_configs: Any, results=None) -> bool:
    """Require scored deliverables for every configured steric chemistry group."""
    # A transcript-only group has an annotated JSON table instead of the
    # genomic workflow's BED and IDT pair. Check the actual matching artifact.
    mature = {row["group_id"]: row["json_path"] for row in results or []
              if isinstance(row, dict) and row.get("group_id") and row.get("json_path")
              and row.get("candidate_substrates") == ["mature_rna"] and not row.get("command")}
    return bool(isinstance(group_configs, list) and group_configs) and all(
        isinstance(group, dict)
        and (Path(mature[group["group_id"]]).is_file() if group.get("group_id") in mature else
             isinstance(group.get("output_dir"), str)
             and any(Path(group["output_dir"]).glob("*.scored.bed"))
             and any(Path(group["output_dir"]).glob("*.scored.idt.tsv")))
        for group in group_configs
    )


@function_tool
def tool_run_steric_tiling(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic steric tool: emit tiling config, run Snakemake, and produce raw tiling outputs."""
    from . import regions as region_tools, scoring as scoring_tools
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_run_steric_tiling",
        stage_name="steric_tiling",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="steric_tiling",
        invalidation_default_summary="Steric tiling rerun requested; downstream outputs invalidated.",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    markers = stage_control._artifact_markers_for_run(run_dir)
    if markers.get("has_tiling_results") and not force_stage:
        existing_context = _load_goal_context_from_run_dir(run_dir)
        existing_goal = existing_context["structured_goal"]
        existing_results = (
            existing_context["final_payload"].get("tiling_results")
            if isinstance(existing_context["final_payload"].get("tiling_results"), dict)
            else {}
        )
        existing_cross_annotation = (
            existing_results.get("cross_species_annotation")
            if isinstance(existing_results.get("cross_species_annotation"), dict)
            else {}
        )
        cross_annotation_complete = bool(
            existing_cross_annotation
            and not existing_cross_annotation.get("error")
            and not existing_cross_annotation.get("species_errors")
        )
        group_configs = existing_goal.get("tiling_group_configs")
        physical_results_present = _steric_tiling_physical_results_present(
            group_configs, existing_context["final_payload"].get("tiling_group_results"))
        if physical_results_present and (not ortholog_selection._cross_species_required(None, existing_goal) or cross_annotation_complete):
            return stage_control._finish_stage_idempotent(
                state=state,
                state_path=state_path,
                tool_name="tool_run_steric_tiling",
                run_dir=run_dir,
                status="steric_tiling_ready",
                phase="steric_tiling_ready",
                snapshot_reason="tool_steric_tiling_idempotent",
                message="Atomic steric tiling outputs already exist; skipping rerun.",
            )

    context = _load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    _materialize_atomic_homopolymer_constraints(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
    )
    if not structured_goal:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_steric_tiling",
            stage_name="steric_tiling",
            phase="tool_steric_tiling_failed",
            error_kind="tool_steric_tiling_failed",
            error_message="structured_goal_missing",
            fatal=True,
            details={"run_dir": run_dir},
        )

    bed_rows = (
        structured_goal.get("steric_bed", {}).get("rows")
        if isinstance(structured_goal.get("steric_bed"), dict)
        else None
    )
    if not isinstance(bed_rows, list) or not bed_rows:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_steric_tiling",
            stage_name="steric_tiling",
            phase="tool_steric_tiling_failed",
            error_kind="tool_steric_tiling_failed",
            error_message="steric_bed_rows_missing",
            fatal=True,
            details={"run_dir": run_dir},
        )

    from ..local_work import check_automatic_tiling, local_seconds, run_local
    from ..preservation_window import plan_conflicts, record_warnings
    local_seconds()
    window_conflicts = plan_conflicts(
        structured_goal, design_jobs._steric_jobs_requiring_splice_router(final_payload, structured_goal),
        scope_job=routing_sites._goal_for_routing_job, effective_plan=routing_sites._effective_routing_splice_site_plan,
        runtime=runtime_services._goal_runtime_module(),
    )
    record_warnings(run_dir, window_conflicts)
    emitted = region_tools._emit_steric_group_tiling_configs(
        run_dir=run_dir,
        structured_goal=structured_goal,
        final_payload=final_payload,
        bed_rows=bed_rows,
    )
    if emitted.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_steric_tiling",
            stage_name="steric_tiling",
            phase="tool_steric_tiling_failed",
            error_kind="tool_steric_tiling_failed",
            error_message=str(emitted.get("error") or "tiling_config_invalid"),
            details={"run_dir": run_dir, "group_id": emitted.get("group_id")},
        )

    tiling_group_configs = emitted.get("configs") if isinstance(emitted.get("configs"), list) else []
    if not tiling_group_configs:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_steric_tiling",
            stage_name="steric_tiling",
            phase="tool_steric_tiling_failed",
            error_kind="tool_steric_tiling_failed",
            error_message="steric_chemistry_groups_missing",
            details={"run_dir": run_dir},
        )

    final_payload["tiling_group_configs"] = tiling_group_configs
    structured_goal["tiling_group_configs"] = deepcopy(tiling_group_configs)
    final_payload["tiling_config"] = emitted.get("summary") if isinstance(emitted.get("summary"), dict) else {}
    structured_goal["tiling_config"] = deepcopy(final_payload.get("tiling_config") or {})

    check_automatic_tiling(structured_goal, tiling_group_configs)
    target_gene_symbol = str(structured_goal.get("gene_symbol") or "").strip() or None
    species_hint = str(structured_goal.get("species") or "").strip() or None
    group_results: List[Dict[str, Any]] = []
    group_json_paths: List[str] = []
    group_log_paths: List[str] = []

    for group_entry in tiling_group_configs:
        local_seconds()
        tiling_config = group_entry.get("config") if isinstance(group_entry.get("config"), dict) else {}
        group_id = str(group_entry.get("group_id") or f"chemistry_{len(group_results) + 1}").strip()
        refresh_runtime_path()
        snakemake_status = ensure_snakemake()
        if str(snakemake_status.get("status") or "").strip().lower() != "ok":
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_steric_tiling",
                stage_name="steric_tiling",
                phase="tool_steric_tiling_failed",
                error_kind="tool_steric_tiling_failed",
                error_message="snakemake_not_installed",
                details={
                    "run_dir": run_dir,
                    "group_id": group_id,
                    "hint": snakemake_status.get("hint") or snakemake_install_hint(),
                },
            )
        snakemake_cmd = bind_snakemake_command(str(tiling_config.get("snakemake_cmd") or "").strip())
        if not snakemake_cmd:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_steric_tiling",
                stage_name="steric_tiling",
                phase="tool_steric_tiling_failed",
                error_kind="tool_steric_tiling_failed",
                error_message="snakemake_command_missing",
                details={"run_dir": run_dir, "group_id": group_id},
            )

        attempt = run_state._next_stage_attempt(state, "steric_tiling")
        from ..design_review import current
        reviewer = current()
        members = [job for job in design_jobs._get_design_jobs(final_payload, 'steric')
                   if job.get('job_id') in (group_entry.get('job_ids') or [])]
        mature_only = (members and len(members) == len(group_entry["job_ids"]) and all(
            ((job.get("selection_meta") or {}).get("region_constraints") or {}).get("mature_rna")
            for job in members))
        if reviewer and mature_only:
            # This branch uses only the transcript inputs below. Do not screen
            # a duplicate genomic library which would be discarded in full.
            tiling_results, source_json_path, log_path, snakemake_cmd = {}, "", None, ""
        else:
            started = time.time()
            subprocess_env = os.environ.copy()
            subprocess_env["PATH"] = refresh_runtime_path() or subprocess_env.get("PATH") or ""
            if reviewer:
                from shlex import quote
                from .review_steric import preview_path, reviewed_command
                preview = snakemake_cmd + " --force " + quote(str(preview_path(tiling_config)))
                proc = run_local(preview, shell=True, cwd=str(runtime_services._repo_root()), env=subprocess_env)
                if proc.returncode == 0:
                    snakemake_cmd = reviewed_command(snakemake_cmd, tiling_config, group_entry, structured_goal, reviewer)
                    started = time.time()
                    proc = run_local(snakemake_cmd, shell=True, cwd=str(runtime_services._repo_root()), env=subprocess_env)
                else:
                    snakemake_cmd = preview
            else:
                proc = run_local(snakemake_cmd, shell=True, cwd=str(runtime_services._repo_root()), env=subprocess_env)
            elapsed = round(time.time() - started, 3)
            result = {
                "returncode": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
                "elapsed_sec": elapsed,
            }
            state_dir = run_state._state_path_to_obj(state_path).parent
            log_path = run_state._write_stage_log(
                state_dir,
                f"agentic_tool_steric_tiling.{group_id}.attempt{attempt:02d}.log",
                [snakemake_cmd],
                result,
            )
            run_state._record_replay_command(
                state,
                stage="steric_tiling",
                attempt=attempt,
                command=[snakemake_cmd],
                result=result,
                log_path=log_path,
            )
            state["last_stage_log"] = log_path
            run_state._event(state, "steric_tiling", f"Executed atomic steric tiling for {group_id} (rc={proc.returncode}).")
            group_log_paths.append(log_path)

            if int(proc.returncode) != 0:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_run_steric_tiling",
                    stage_name="steric_tiling",
                    phase="tool_steric_tiling_failed",
                    error_kind="tool_steric_tiling_failed",
                    error_message=f"snakemake_failed_rc_{proc.returncode}",
                    attempt=attempt,
                    log_path=log_path,
                    details={"run_dir": run_dir, "command": snakemake_cmd, "group_id": group_id},
                )

            try:
                tiling_results = collect_results_json(
                    output_dir=str(tiling_config.get("output_dir") or group_entry.get("output_dir") or str(run_state._write_run_path(run_dir, "tiling", group_id))),
                    target_gene_symbol=target_gene_symbol,
                    species=species_hint,
                )
            except Exception as exc:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_run_steric_tiling",
                    stage_name="steric_tiling",
                    phase="tool_steric_tiling_failed",
                    error_kind="tool_steric_tiling_failed",
                    error_message=f"collect_results_failed: {exc}",
                    attempt=attempt,
                    log_path=log_path,
                    details={"run_dir": run_dir, "group_id": group_id},
                )

            if not isinstance(tiling_results, dict) or tiling_results.get("error"):
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_run_steric_tiling",
                    stage_name="steric_tiling",
                    phase="tool_steric_tiling_failed",
                    error_kind="tool_steric_tiling_failed",
                    error_message=str((tiling_results or {}).get("error") or "collect_results_invalid"),
                    attempt=attempt,
                    log_path=log_path,
                    details={"run_dir": run_dir, "group_id": group_id},
                )

            source_json_path = str(tiling_results.get("json_path") or "").strip()
            if not source_json_path or not Path(source_json_path).exists():
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_run_steric_tiling",
                    stage_name="steric_tiling",
                    phase="tool_steric_tiling_failed",
                    error_kind="tool_steric_tiling_failed",
                    error_message="tiling_json_missing",
                    attempt=attempt,
                    log_path=log_path,
                    details={"run_dir": run_dir, "group_id": group_id},
                )

        # Mature-RNA binding programs also enumerate exon-junction candidates.
        # Genomic tiling remains available for intronic/pre-mRNA programs.
        from ..mature_steric import build_tiles as build_mature_steric_tiles
        mature_paths = []
        mature_job_ids = []
        for job in members:
            mature_result = build_mature_steric_tiles(runtime_services._goal_runtime_module(), structured_goal,
                job, group_entry.get('chemistry') or {},
                str(run_state._write_run_path(run_dir, 'tiling', group_id, str(job['job_id']), 'mature_rna')))
            if mature_result:
                mature_paths.append(mature_result['json_path'])
                mature_job_ids.append(job['job_id'])
        if mature_paths:
            genomic_paths = ([] if set(mature_job_ids) == set(group_entry.get('job_ids') or [])
                             else [source_json_path])
            combined = design_jobs._merge_tiles_json_outputs(source_paths=[*genomic_paths, *mature_paths],
                output_path=str(run_state._write_run_path(run_dir, 'tiling', group_id, 'tiles.mature_and_genomic.json')),
                notes='Genomic and mature-RNA steric tiles; each job retains its typed coordinate constraints.')
            if combined.get('error'):
                raise ValueError(str(combined['error']))
            source_json_path = combined['path']

        annotated = region_tools._annotate_tiles_json_rows(
            source_json_path=source_json_path,
            output_path=os.path.join(str(tiling_config.get("output_dir") or group_entry.get("output_dir") or str(run_state._write_run_path(run_dir, "tiling", group_id))), "tiles.annotated.json"),
            annotations={
                "chemistry_group_id": group_id,
                "chemistry_label": group_entry.get("chemistry_label"),
                "chemistry_platform": group_entry.get("chemistry_platform"),
                "chemistry_length": group_entry.get("chemistry_length"),
            },
        )
        if annotated.get("error"):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_steric_tiling",
                stage_name="steric_tiling",
                phase="tool_steric_tiling_failed",
                error_kind="tool_steric_tiling_failed",
                error_message=str(annotated.get("error") or "tile_annotation_failed"),
                attempt=attempt,
                log_path=log_path,
                details={"run_dir": run_dir, "group_id": group_id, "source_json_path": source_json_path},
            )

        group_result = {key: value for key, value in tiling_results.items() if key != "json_path"}
        group_result["group_id"] = group_id
        group_result["chemistry"] = deepcopy(group_entry.get("chemistry") or {})
        group_result["chemistry_label"] = group_entry.get("chemistry_label")
        group_result["chemistry_platform"] = group_entry.get("chemistry_platform")
        group_result["chemistry_length"] = group_entry.get("chemistry_length")
        group_result["job_ids"] = list(group_entry.get("job_ids") or [])
        group_result["program_ids"] = list(group_entry.get("program_ids") or [])
        group_result["bed_row_count"] = int(group_entry.get("bed_row_count") or 0)
        group_result["log_path"] = log_path
        group_result["command"] = snakemake_cmd
        group_result["json_path"] = annotated.get("path")
        group_result["row_count"] = int(annotated.get("row_count") or design_jobs._tiles_json_row_count(str(annotated.get("path") or "")))
        group_result['candidate_substrates'] = (
            (['mature_rna'] if not genomic_paths else ['genomic', 'mature_rna'])
            if mature_paths else ['genomic'])
        if source_json_path != group_result["json_path"]:
            group_result["json_path_unannotated"] = source_json_path
        group_results.append(group_result)
        group_json_paths.append(str(group_result["json_path"]))

    merge_result = design_jobs._merge_tiles_json_outputs(
        source_paths=group_json_paths,
        output_path=str(run_state._write_run_path(run_dir, "tiling", "tiles.json")),
        notes="Merged steric tiling outputs across chemistry groups.",
    )
    if merge_result.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_run_steric_tiling",
            stage_name="steric_tiling",
            phase="tool_steric_tiling_failed",
            error_kind="tool_steric_tiling_failed",
            error_message=str(merge_result.get("error") or "tiling_merge_failed"),
            details={"run_dir": run_dir},
        )

    runtime = runtime_services._goal_runtime_module()
    annotate_target_feature_overlaps = getattr(runtime, "_annotate_tiles_target_feature_overlaps", None)
    overlap_summary = None
    merged_json_path = str(merge_result.get("path") or "").strip()
    repeat_annotation_summary = None
    if merged_json_path:
        primary_transcript_id = None
        try:
            primary_transcript_id, _ = runtime._select_primary_transcript(structured_goal)
        except Exception:
            primary_transcript_id = None
        repeat_annotation_summary = scoring_tools._annotate_repeat_risk_json(
            tiles_json_path=merged_json_path,
            structured_goal=structured_goal,
            primary_transcript_id=primary_transcript_id,
            patient_reference_fasta=(
                (structured_goal.get("patient_reference") or {}).get("fasta_path")
                if isinstance(structured_goal.get("patient_reference"), dict)
                else None
            ),
            splice_eval=False,
            modality="steric",
        )
    if callable(annotate_target_feature_overlaps) and merged_json_path:
        overlap_summary = annotate_target_feature_overlaps(
            merged_json_path,
            structured_goal,
            output_space="genomic",
        )

    cross_species_annotation = None
    if ortholog_selection._cross_species_required(None, structured_goal):
        annotate_cross_species = getattr(runtime, "_annotate_steric_cross_species_matches", None)
        if not callable(annotate_cross_species):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_steric_tiling",
                stage_name="steric_tiling",
                phase="tool_steric_tiling_failed",
                error_kind="tool_steric_tiling_failed",
                error_message="cross_species_steric_annotator_unavailable",
                details={"run_dir": run_dir},
            )
        try:
            cross_species_annotation = annotate_cross_species(merged_json_path, structured_goal)
        except Exception as exc:
            cross_species_annotation = {
                "error": f"cross_species_steric_annotation_failed:{exc}",
                "requested_species": panel_review._requested_species_from_contexts(None, structured_goal),
            }
        annotation_errors = (
            cross_species_annotation.get("species_errors")
            if isinstance(cross_species_annotation, dict)
            and isinstance(cross_species_annotation.get("species_errors"), dict)
            else {}
        )
        if (
            not isinstance(cross_species_annotation, dict)
            or cross_species_annotation.get("error")
            or annotation_errors
        ):
            final_payload["cross_species_targets"] = deepcopy(structured_goal.get("cross_species_targets") or {})
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_run_steric_tiling",
                stage_name="steric_tiling",
                phase="tool_steric_tiling_failed",
                error_kind="tool_steric_tiling_failed",
                error_message="cross_species_target_sequence_resolution_failed",
                details={
                    "run_dir": run_dir,
                    "cross_species_annotation": cross_species_annotation,
                },
            )

    unique_lengths = sorted(
        {
            int(length)
            for length in (_coerce_positive_int(result.get("chemistry_length")) for result in group_results)
            if length is not None
        }
    )
    tiling_results = {
        "json_path": merged_json_path,
        "output_dir": str(run_state._write_run_path(run_dir, "tiling")),
        "row_count": int(merge_result.get("row_count") or 0),
        "mode": "steric_genomic" if len(group_results) == 1 else "steric_genomic_grouped",
        "group_count": len(group_results),
        "group_ids": [result.get("group_id") for result in group_results if result.get("group_id")],
        "log_paths": list(group_log_paths),
        "commands": [result.get("command") for result in group_results if result.get("command")],
    }
    substrates = sorted({substrate for result in group_results
                         for substrate in result.get('candidate_substrates') or ['genomic']})
    tiling_results['candidate_substrates'] = substrates
    if 'mature_rna' in substrates:
        tiling_results['mode'] = ('steric_mature_rna' if substrates == ['mature_rna']
                                 else 'steric_genomic_and_mature_rna')
    if len(unique_lengths) == 1:
        tiling_results["tile_len"] = unique_lengths[0]
    elif unique_lengths:
        tiling_results["tile_lengths"] = unique_lengths
    if overlap_summary:
        tiling_results["target_feature_overlap_annotation"] = overlap_summary
    if isinstance(cross_species_annotation, dict):
        tiling_results["cross_species_annotation"] = cross_species_annotation
    if isinstance(repeat_annotation_summary, dict) and not repeat_annotation_summary.get("error"):
        tiling_results["repeat_hit_annotation"] = repeat_annotation_summary
    if len(group_results) == 1:
        tiling_results["log_path"] = group_results[0].get("log_path")
        tiling_results["command"] = group_results[0].get("command")

    final_payload["tiling_group_results"] = deepcopy(group_results)
    structured_goal["tiling_group_results"] = deepcopy(group_results)
    if isinstance(structured_goal.get("cross_species_targets"), dict):
        final_payload["cross_species_targets"] = deepcopy(structured_goal["cross_species_targets"])
    final_payload["tiling_results"] = tiling_results
    structured_goal["tiling_results"] = tiling_results
    if merged_json_path:
        design_jobs._export_job_tile_views(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
            source_json_path=merged_json_path,
            result_key="json_path",
            output_name="tiles.json",
            allow_full_copy_for_empty=False,
        )
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "steric_tiling_ready"
    state["phase"] = "steric_tiling_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_run_steric_tiling", "ok")
    run_state._event(state, "steric_tiling_ready", "Atomic steric tiling completed successfully.")
    run_state._save_state(state_path, state, snapshot_reason="tool_steric_tiling_complete")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "log_path": group_log_paths[-1] if group_log_paths else None,
        "tiling_json_path": tiling_results.get("json_path"),
    }


def _collect_steric_group_results(groups, output_path):
    """Recollect every completed chemistry group without reverting to raw BED tiles."""
    paths = [str(group.get('json_path') or '') for group in groups]
    if not paths or any(not path or not Path(path).is_file() for path in paths):
        return {'error': 'steric_group_result_missing'}
    result = design_jobs._merge_tiles_json_outputs(source_paths=paths, output_path=output_path,
        notes='Collected complete steric chemistry groups, including mature-RNA candidates.')
    return {**result, 'json_path': result.get('path')}


@function_tool
def tool_collect_steric_results(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic steric tool: collect and normalize tiling outputs."""
    from . import scoring as scoring_tools
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_collect_steric_results",
        stage_name="steric_scoring",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="steric_collect",
        invalidation_default_summary="Steric result collection rerun requested; downstream outputs invalidated.",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    context = _load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    _materialize_atomic_homopolymer_constraints(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
    )
    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}

    json_path = str(tiling_results.get("json_path") or "").strip() if isinstance(tiling_results, dict) else ""
    if json_path and Path(json_path).exists() and not force_stage:
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_collect_steric_results",
            run_dir=run_dir,
            status="steric_collect_ready",
            phase="steric_collect_ready",
            snapshot_reason="tool_collect_steric_idempotent",
            message="Collected steric tiling results already exist; skipping rerun.",
            extra={"json_path": json_path},
        )

    tiling_config = final_payload.get("tiling_config") if isinstance(final_payload.get("tiling_config"), dict) else {}
    output_dir = str(tiling_config.get("output_dir") or run_state._write_run_path(run_dir, "tiling")).strip()
    if not output_dir:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_collect_steric_results",
            stage_name="steric_scoring",
            phase="tool_collect_steric_results_failed",
            error_kind="tool_collect_steric_results_failed",
            error_message="tiling_output_dir_missing",
            details={"run_dir": run_dir},
        )

    try:
        groups = final_payload.get('tiling_group_results')
        if isinstance(groups, list) and groups:
            collected = _collect_steric_group_results(groups,
                str(run_state._write_run_path(run_dir, 'tiling', 'tiles.json')))
        else:
            collected = collect_results_json(
                output_dir=output_dir,
                target_gene_symbol=str(structured_goal.get("gene_symbol") or "").strip() or None,
                species=str(structured_goal.get("species") or "").strip() or None,
            )
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_collect_steric_results",
            stage_name="steric_scoring",
            phase="tool_collect_steric_results_failed",
            error_kind="tool_collect_steric_results_failed",
            error_message=f"collect_results_failed: {exc}",
            details={"run_dir": run_dir, "output_dir": output_dir},
        )

    if not isinstance(collected, dict) or collected.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_collect_steric_results",
            stage_name="steric_scoring",
            phase="tool_collect_steric_results_failed",
            error_kind="tool_collect_steric_results_failed",
            error_message=str((collected or {}).get("error") or "collect_results_invalid"),
            details={"run_dir": run_dir, "output_dir": output_dir},
        )

    merged_results = dict(tiling_results) if isinstance(tiling_results, dict) else {}
    merged_results.update(collected)
    runtime = runtime_services._goal_runtime_module()
    annotate_target_feature_overlaps = getattr(runtime, "_annotate_tiles_target_feature_overlaps", None)
    merged_json_path = str(merged_results.get("json_path") or "").strip()
    if merged_json_path:
        primary_transcript_id = None
        try:
            primary_transcript_id, _ = runtime._select_primary_transcript(structured_goal)
        except Exception:
            primary_transcript_id = None
        repeat_annotation_summary = scoring_tools._annotate_repeat_risk_json(
            tiles_json_path=merged_json_path,
            structured_goal=structured_goal,
            primary_transcript_id=primary_transcript_id,
            patient_reference_fasta=(
                (structured_goal.get("patient_reference") or {}).get("fasta_path")
                if isinstance(structured_goal.get("patient_reference"), dict)
                else None
            ),
            splice_eval=False,
            modality="steric",
        )
        if isinstance(repeat_annotation_summary, dict) and not repeat_annotation_summary.get("error"):
            merged_results["repeat_hit_annotation"] = repeat_annotation_summary
    if callable(annotate_target_feature_overlaps) and merged_json_path:
        overlap_summary = annotate_target_feature_overlaps(
            merged_json_path,
            structured_goal,
            output_space="genomic",
        )
        if isinstance(overlap_summary, dict):
            merged_results["target_feature_overlap_annotation"] = overlap_summary
    final_payload["tiling_results"] = merged_results
    structured_goal["tiling_results"] = merged_results
    if str(merged_results.get("json_path") or "").strip():
        design_jobs._export_job_tile_views(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
            source_json_path=str(merged_results.get("json_path") or "").strip(),
            result_key="json_path",
            output_name="tiles.json",
            allow_full_copy_for_empty=False,
        )
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "steric_collect_ready"
    state["phase"] = "steric_collect_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_collect_steric_results", "ok")
    run_state._event(state, "steric_collect_ready", "Atomic steric result collection completed.")
    run_state._save_state(state_path, state, snapshot_reason="tool_collect_steric_complete")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "json_path": merged_results.get("json_path"),
    }


@function_tool
def tool_filter_steric_tiles(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic steric tool: apply initial steric filtering to tiling outputs."""
    from . import gapmer_evidence
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_filter_steric_tiles",
        stage_name="steric_scoring",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="steric_filter",
        invalidation_default_summary="Steric filtering rerun requested; downstream outputs invalidated.",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    force_stage = bool(prepared.get("force_stage"))
    context = _load_goal_context_from_run_dir(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    _materialize_atomic_homopolymer_constraints(
        run_dir=run_dir,
        payload=payload,
        structured_goal=structured_goal,
        final_payload=final_payload,
    )
    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
    job_filter_bucket_specs: List[Tuple[str, str, str]] = [
        ("passed", "filtered_tiles_path", "initial_filtering_tiles.json"),
        ("filtered_outside_target_rna", "filtered_outside_target_rna_path", "filtered_outside_target_rna.json"),
        ("filtered_no_homopolymer", "filtered_no_homopolymer_path", "filtered_no_homopolymer.json"),
        ("filtered_gc_out_of_range", "filtered_gc_out_of_range_path", "filtered_gc_out_of_range.json"),
        ("filtered_binding_sites_exceed", "filtered_binding_sites_exceed_path", "filtered_binding_sites_exceed.json"),
    ]

    initial_filtering = tiling_results.get("initial_filtering") if isinstance(tiling_results.get("initial_filtering"), dict) else {}
    passed_path = (
        str(initial_filtering.get("passed", {}).get("path") or "").strip()
        if isinstance(initial_filtering.get("passed"), dict)
        else ""
    )
    required_filter = (
        tiling_results.get("required_evidence_filtering")
        if isinstance(tiling_results.get("required_evidence_filtering"), dict)
        else {}
    )
    cross_species_filter_complete = str(required_filter.get("status") or "").strip().lower() == "complete"
    can_skip_existing = (
        not ortholog_selection._cross_species_required(None, structured_goal)
        or cross_species_filter_complete
    )
    if passed_path and Path(passed_path).exists() and not force_stage and can_skip_existing:
        design_jobs._export_job_filter_bucket_views(
            run_dir=run_dir,
            structured_goal=structured_goal,
            final_payload=final_payload,
            modality="steric",
            filter_summary=initial_filtering,
            bucket_specs=job_filter_bucket_specs,
        )
        checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        return stage_control._finish_stage_idempotent(
            state=state,
            state_path=state_path,
            tool_name="tool_filter_steric_tiles",
            run_dir=run_dir,
            status="steric_filter_ready",
            phase="steric_filter_ready",
            snapshot_reason="tool_filter_steric_idempotent",
            message="Initial steric filtering artifacts already exist; skipping rerun.",
            extra={"initial_filter_path": passed_path},
        )

    json_path = str(tiling_results.get("json_path") or "").strip()
    if not json_path or not Path(json_path).exists():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_filter_steric_tiles",
            stage_name="steric_scoring",
            phase="tool_filter_steric_tiles_failed",
            error_kind="tool_filter_steric_tiles_failed",
            error_message="tiling_json_missing_for_filtering",
            details={"run_dir": run_dir, "json_path": json_path},
        )

    try:
        runtime = runtime_services._goal_runtime_module()
        parameter_constraints = _merge_parameter_constraints(structured_goal)
        from ..candidate_minimums import requested_region_minimums
        filter_summary = runtime._apply_initial_tiling_filters(
            json_path, parameter_constraints,
            minimum_regions=requested_region_minimums(structured_goal))
    except Exception as exc:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_filter_steric_tiles",
            stage_name="steric_scoring",
            phase="tool_filter_steric_tiles_failed",
            error_kind="tool_filter_steric_tiles_failed",
            error_message=f"initial_filtering_failed: {exc}",
            details={"run_dir": run_dir, "json_path": json_path},
        )

    if not isinstance(filter_summary, dict) or filter_summary.get("error"):
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_filter_steric_tiles",
            stage_name="steric_scoring",
            phase="tool_filter_steric_tiles_failed",
            error_kind="tool_filter_steric_tiles_failed",
            error_message=str((filter_summary or {}).get("error") or "initial_filtering_invalid"),
            details={"run_dir": run_dir, "json_path": json_path},
        )

    if structured_goal.get("materialized_region_constraints"):
        from ..rna_substrate import filter_target_rna_candidates
        catalog = structured_goal.get("all_transcripts_full") or {}
        if not catalog:
            catalog = runtime._load_all_transcripts_for_gene(structured_goal) or {}
            if catalog:
                structured_goal["all_transcripts_full"] = catalog
        catalog = catalog or structured_goal.get("isoform_transcripts") or {}
        passed_bucket = filter_summary.get("passed") or {}
        rna_filter = filter_target_rna_candidates(
            passed_bucket["path"], catalog, runtime._tile_row_overlap_intervals
        )
        tiling_results["target_rna_evidence_filtering"] = rna_filter
        passed_bucket["path_before_target_rna_filter"] = passed_bucket["path"]
        passed_bucket["path"] = rna_filter["eligible_path"]
        passed_bucket["count"] = rna_filter["eligible_count"]
        filter_summary["passed"] = passed_bucket
        filter_summary["filtered_outside_target_rna"] = {
            "path": rna_filter["excluded_path"], "count": rna_filter["excluded_count"],
            "reason": "Candidate lacks full containment on the target strand in any recorded target RNA locus.",
        }

    if ortholog_selection._cross_species_required(None, structured_goal):
        passed_bucket = filter_summary.get("passed") if isinstance(filter_summary.get("passed"), dict) else {}
        parameter_passed_path = str(passed_bucket.get("path") or "").strip()
        if not parameter_passed_path or not Path(parameter_passed_path).exists():
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_filter_steric_tiles",
                stage_name="steric_scoring",
                phase="tool_filter_steric_tiles_failed",
                error_kind="tool_filter_steric_tiles_failed",
                error_message="cross_species_prefilter_input_missing",
                details={"run_dir": run_dir, "filter_summary": filter_summary},
            )
        cross_species_prefilter = gapmer_evidence._prefilter_required_cross_species_rows(parameter_passed_path)
        if cross_species_prefilter.get("error"):
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_filter_steric_tiles",
                stage_name="steric_scoring",
                phase="tool_steric_tiles_failed",
                error_kind="tool_steric_tiles_failed",
                error_message=str(cross_species_prefilter.get("error") or "cross_species_evidence_incomplete"),
                details={"run_dir": run_dir, "cross_species_prefilter": cross_species_prefilter},
            )
        annotation = (
            tiling_results.get("cross_species_annotation")
            if isinstance(tiling_results.get("cross_species_annotation"), dict)
            else {}
        )
        required_filter = {
            **cross_species_prefilter,
            "status": "complete",
            "requested_species": list(annotation.get("requested_species") or []),
            "species_status": deepcopy(annotation.get("species_status") or {}),
            "species_errors": deepcopy(annotation.get("species_errors") or {}),
            "verified_no_ortholog_species": list(annotation.get("verified_no_ortholog_species") or []),
            "method": annotation.get("method"),
        }
        tiling_results["cross_species_prefilter"] = deepcopy(cross_species_prefilter)
        tiling_results["required_evidence_filtering"] = required_filter
        passed_bucket["path_before_cross_species_filter"] = parameter_passed_path
        passed_bucket["path"] = str(cross_species_prefilter.get("eligible_path") or "")
        passed_bucket["count"] = int(cross_species_prefilter.get("passing_count") or 0)
        filter_summary["passed"] = passed_bucket

    tiling_results["initial_filtering"] = filter_summary
    if parameter_constraints:
        structured_goal["parameter_constraints"] = deepcopy(parameter_constraints)
        final_payload["parameter_constraints"] = deepcopy(parameter_constraints)
    final_payload["tiling_results"] = tiling_results
    structured_goal["tiling_results"] = tiling_results
    design_jobs._export_job_filter_bucket_views(
        run_dir=run_dir,
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
        filter_summary=filter_summary,
        bucket_specs=job_filter_bucket_specs,
    )
    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)

    state["status"] = "steric_filter_ready"
    state["phase"] = "steric_filter_ready"
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, "tool_filter_steric_tiles", "ok")
    run_state._event(state, "steric_filter_ready", "Initial steric filtering completed.")
    run_state._save_state(state_path, state, snapshot_reason="tool_filter_steric_complete")
    return {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "filter_summary": filter_summary,
    }
