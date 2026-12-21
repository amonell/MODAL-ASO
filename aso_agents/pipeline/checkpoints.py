"""Save goal payloads, rename runs and invalidate superseded outputs."""

import json
import os
import re
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import (
    contracts as request_contracts, model_calls, report_payload as report_builder,
    route_exports as route_files, runtime as runtime_services, state as run_state,
    task_graph as task_dependencies,
)
from .runtime import _coerce_bool
from aso_agents.artifact_io import write_intake_records
from aso_agents.parameter_constraints import apply_parameter_constraints_to_goal
from aso_agents.planning_inputs import read_intake
from aso_agents.run_layout import ensure_run_parent, write_layout_manifest
from aso_agents.species_config import normalize_species


def _is_within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def _known_artifact_paths_by_stage(run_dir: str, restart_stage: str) -> List[str]:
    root = Path(run_dir).expanduser()
    stage = task_dependencies._normalize_restart_stage(restart_stage) or str(restart_stage or "").strip().lower() or "pipeline"
    per_job_routing_paths = route_files._existing_routing_artifact_paths(root)
    report_files = [
        root / "report.md",
        root / "report.html",
        root / "goal_intake_report.html",
    ]
    generated_set_files = [
        root / "generated_aso_set.json",
        root / "generated_filter_trace.json",
    ]
    # Pipeline and routing outputs that are downstream from resolution/intake.
    downstream_files = [
        *report_files,
        *generated_set_files,
        root / "strategy_router_summary.json",
        root / "steric_regions.bed",
        root / "tiling_config.json",
        root / "splice_site_comparisons.csv",
        root / "splice_strategy_analysis.md",
    ]
    downstream_dirs = [
        root / "tiling",
        root / "strategy_routes",
        root / "strategy_router_debug",
        root / "steric_jobs",
        root / "gapmer_jobs",
        root / "gapmer_tiling",
    ]
    splice_eval_downstream_files = [
        *report_files,
        *generated_set_files,
        root / "strategy_router_summary.json",
        root / "splice_site_comparisons.csv",
        root / "tiling" / "scored_tiles.json",
        root / "tiling" / "scored_tiles.filtered.json",
    ]
    splice_eval_downstream_dirs = [
        root / "strategy_routes",
        root / "strategy_router_debug",
        root / "steric_jobs",
        root / "gapmer_jobs",
        root / "gapmer_tiling",
    ]
    steric_root_filter_files = [
        root / "tiling" / "initial_filtering_tiles.json",
        root / "tiling" / "filtered_no_homopolymer.json",
        root / "tiling" / "filtered_gc_out_of_range.json",
        root / "tiling" / "filtered_binding_sites_exceed.json",
    ]
    steric_collect_downstream_files = [
        *report_files,
        *generated_set_files,
        root / "strategy_router_summary.json",
        root / "splice_site_comparisons.csv",
        root / "splice_strategy_analysis.md",
        root / "tiling" / "tiles.json",
        root / "tiling" / "steric_scored_uniqueness.json",
        root / "tiling" / "steric_scored_uniqueness.filtered.json",
        root / "tiling" / "steric_uniqueness_ranked.csv",
        root / "tiling" / "steric_uniqueness_ranked.xlsx",
        root / "tiling" / "scored_tiles.json",
        root / "tiling" / "scored_tiles.filtered.json",
    ] + steric_root_filter_files
    steric_collect_downstream_dirs = [
        root / "strategy_routes",
        root / "strategy_router_debug",
        root / "steric_jobs",
        root / "gapmer_jobs",
        root / "gapmer_tiling",
    ]
    steric_filter_downstream_files = [
        *report_files,
        *generated_set_files,
        root / "strategy_router_summary.json",
        root / "splice_site_comparisons.csv",
        root / "splice_strategy_analysis.md",
        root / "tiling" / "steric_scored_uniqueness.json",
        root / "tiling" / "steric_scored_uniqueness.filtered.json",
        root / "tiling" / "steric_uniqueness_ranked.csv",
        root / "tiling" / "steric_uniqueness_ranked.xlsx",
        root / "tiling" / "scored_tiles.json",
        root / "tiling" / "scored_tiles.filtered.json",
    ] + steric_root_filter_files
    steric_filter_downstream_dirs = [
        root / "strategy_routes",
        root / "strategy_router_debug",
        root / "gapmer_jobs",
        root / "gapmer_tiling",
    ]
    steric_expression_downstream_files = [
        *report_files,
        *generated_set_files,
        root / "strategy_router_summary.json",
        root / "splice_site_comparisons.csv",
        root / "splice_strategy_analysis.md",
        *steric_root_filter_files,
        root / "tiling" / "steric_scored_uniqueness.json",
        root / "tiling" / "steric_scored_uniqueness.filtered.json",
        root / "tiling" / "steric_uniqueness_ranked.csv",
        root / "tiling" / "steric_uniqueness_ranked.xlsx",
        root / "tiling" / "scored_tiles.json",
        root / "tiling" / "scored_tiles.filtered.json",
    ]
    steric_expression_downstream_dirs = [
        root / "strategy_routes",
        root / "strategy_router_debug",
        root / "gapmer_jobs",
        root / "gapmer_tiling",
    ]
    steric_uniqueness_downstream_files = [
        *report_files,
        *generated_set_files,
        root / "splice_site_comparisons.csv",
        root / "splice_strategy_analysis.md",
        root / "tiling" / "steric_scored_uniqueness.json",
        root / "tiling" / "steric_scored_uniqueness.filtered.json",
        root / "tiling" / "steric_uniqueness_ranked.csv",
        root / "tiling" / "steric_uniqueness_ranked.xlsx",
        root / "tiling" / "scored_tiles.json",
        root / "tiling" / "scored_tiles.filtered.json",
    ]
    steric_uniqueness_downstream_dirs = [
        root / "gapmer_jobs",
        root / "gapmer_tiling",
    ]
    gapmer_tiling_downstream_files = [
        *report_files,
        *generated_set_files,
        root / "gapmer_tiling" / "gapmer_scored_uniqueness.json",
        root / "gapmer_tiling" / "gapmer_scored_uniqueness.filtered.json",
        root / "gapmer_tiling" / "gapmer_uniqueness_ranked.csv",
        root / "gapmer_tiling" / "gapmer_uniqueness_ranked.xlsx",
    ]
    gapmer_tiling_downstream_dirs = [
        root / "gapmer_tiling",
        root / "gapmer_jobs",
    ]
    gapmer_scoring_downstream_files = [
        *report_files,
        *generated_set_files,
        root / "gapmer_tiling" / "gapmer_scored_uniqueness.json",
        root / "gapmer_tiling" / "gapmer_scored_uniqueness.filtered.json",
        root / "gapmer_tiling" / "gapmer_uniqueness_ranked.csv",
        root / "gapmer_tiling" / "gapmer_uniqueness_ranked.xlsx",
    ]
    gapmer_jobs_root = run_state._run_path(root, "gapmer_jobs")
    if gapmer_jobs_root.exists() and gapmer_jobs_root.is_dir():
        for job_dir in sorted(path for path in gapmer_jobs_root.iterdir() if path.is_dir()):
            gapmer_scoring_downstream_files.extend(
                job_dir / name
                for name in (
                    "tiles.json",
                    "initial_filtering_tiles.json",
                    "filtered_no_homopolymer.json",
                    "filtered_gc_out_of_range.json",
                    "filtered_binding_sites_exceed.json",
                    "gapmer_scored_uniqueness.json",
                    "gapmer_scored_uniqueness.filtered.json",
                    "gapmer_uniqueness_ranked.csv",
                    "gapmer_uniqueness_ranked.xlsx",
                )
            )
    gapmer_scoring_downstream_dirs: List[Path] = []

    if stage == "pipeline":
        selected = downstream_files + downstream_dirs
    elif stage == "report":
        selected = [*report_files, *generated_set_files]
    elif stage == "routing":
        selected = [*report_files, *generated_set_files, root / "strategy_router_summary.json"] + [root / "strategy_routes", root / "strategy_router_debug"] + per_job_routing_paths
    elif stage == "splice_eval":
        selected = splice_eval_downstream_files + splice_eval_downstream_dirs
    elif stage == "steric_scoring":
        selected = steric_collect_downstream_files + steric_collect_downstream_dirs
    elif stage == "steric_collect":
        selected = steric_collect_downstream_files + steric_collect_downstream_dirs
    elif stage == "steric_filter":
        selected = steric_filter_downstream_files + steric_filter_downstream_dirs
    elif stage == "steric_expression":
        selected = steric_expression_downstream_files + steric_expression_downstream_dirs
    elif stage == "steric_uniqueness":
        selected = steric_uniqueness_downstream_files + steric_uniqueness_downstream_dirs
    elif stage == "steric_tiling":
        selected = downstream_files + downstream_dirs
    elif stage == "region_assembly":
        selected = downstream_files + downstream_dirs + [root / "steric_regions.bed", root / "tiling_config.json"]
    elif stage == "preflight":
        selected = downstream_files + downstream_dirs
    elif stage == "gapmer_scoring":
        selected = gapmer_scoring_downstream_files + gapmer_scoring_downstream_dirs
    elif stage == "gapmer_tiling":
        selected = gapmer_tiling_downstream_files + gapmer_tiling_downstream_dirs
    elif stage == "resolution":
        selected = downstream_files + downstream_dirs + [root / "structured_goal.json"]
    elif stage == "intake":
        selected = downstream_files + downstream_dirs + [root / "structured_goal.json", root / "goal_intake.json"]
    else:
        selected = downstream_files + downstream_dirs
    return run_state._expand_known_artifact_paths(root, selected)


def _invalidate_downstream_outputs(
    state: Dict[str, Any],
    *,
    run_dir: str,
    restart_stage: str,
    issue_summary: str,
    reason: str,
) -> Dict[str, Any]:
    run_root = Path(run_dir).expanduser()
    if not run_root.exists():
        report = {
            "status": "noop",
            "restart_stage": restart_stage,
            "issue_summary": issue_summary,
            "reason": reason,
            "removed_paths": [],
            "missing_paths": [],
            "skipped_paths": [],
        }
        invalidations = state.get("invalidated_artifacts")
        if not isinstance(invalidations, list):
            invalidations = []
            state["invalidated_artifacts"] = invalidations
        invalidations.append({"ts": run_state._timestamp(), **report})
        return report

    candidate_paths = _known_artifact_paths_by_stage(run_dir, restart_stage)
    removed_paths: List[str] = []
    missing_paths: List[str] = []
    skipped_paths: List[str] = []
    for raw_path in candidate_paths:
        path_obj = Path(raw_path).expanduser()
        if not _is_within(run_root, path_obj):
            skipped_paths.append(str(path_obj))
            continue
        if not path_obj.exists():
            missing_paths.append(str(path_obj))
            continue
        try:
            if path_obj.is_dir() and not path_obj.is_symlink():
                shutil.rmtree(path_obj)
            else:
                path_obj.unlink()
            removed_paths.append(str(path_obj))
        except Exception:
            skipped_paths.append(str(path_obj))

    report = {
        "status": "ok",
        "restart_stage": restart_stage,
        "issue_summary": issue_summary,
        "reason": reason,
        "removed_paths": removed_paths,
        "missing_paths": missing_paths,
        "skipped_paths": skipped_paths,
    }
    invalidations = state.get("invalidated_artifacts")
    if not isinstance(invalidations, list):
        invalidations = []
        state["invalidated_artifacts"] = invalidations
    invalidations.append({"ts": run_state._timestamp(), **report})
    if len(invalidations) > 200:
        del invalidations[:-200]
    state["last_issue_summary"] = issue_summary
    return report


def _consume_force_rerun(state: Dict[str, Any], stage_name: str, force_rerun: bool) -> bool:
    if force_rerun:
        return True
    queued = state.get("force_rerun_stages")
    if not isinstance(queued, list):
        return False
    normalized = [str(item).strip().lower() for item in queued if str(item).strip()]
    if stage_name.lower() not in normalized:
        return False
    normalized = [item for item in normalized if item != stage_name.lower()]
    state["force_rerun_stages"] = normalized
    return True


def _load_goal_intake_payload(run_dir: str) -> Dict[str, Any]:
    goal_intake_path = run_state._run_path(run_dir, "goal_intake.json")
    if not goal_intake_path.exists():
        goal_intake_path = None
    try:
        if goal_intake_path is not None:
            payload = read_intake(goal_intake_path, run_state._read_json)
            if isinstance(payload, dict):
                return payload
    except Exception:
        pass

    # Recovery path: if goal_intake.json is malformed (or absent), rebuild a
    # minimal payload from structured_goal.json so atomic tools can proceed.
    structured_goal_path = run_state._run_path(run_dir, "structured_goal.json")
    request_envelope_path = run_state._run_path(run_dir, "request_envelope.json")
    if not structured_goal_path.exists():
        if request_envelope_path.exists():
            try:
                request_envelope = run_state._read_json(request_envelope_path)
            except Exception:
                request_envelope = {}
            if isinstance(request_envelope, dict):
                return {"request_envelope": request_envelope}
        return {}
    try:
        structured_goal = run_state._read_json(structured_goal_path)
    except Exception:
        return {}
    if not isinstance(structured_goal, dict):
        return {}
    recovered_final_payload = dict(structured_goal)
    recovered_final_payload["structured_goal"] = structured_goal
    recovered_payload: Dict[str, Any] = {"final_payload": recovered_final_payload}
    if request_envelope_path.exists():
        try:
            request_envelope = run_state._read_json(request_envelope_path)
        except Exception:
            request_envelope = {}
        if isinstance(request_envelope, dict):
            recovered_payload["request_envelope"] = request_envelope
            recovered_final_payload["request_envelope"] = request_envelope
    return recovered_payload


def _merge_missing_canonical_goal_fields(
    current_goal: Dict[str, Any],
    task_goal: Dict[str, Any],
) -> Dict[str, Any]:
    """Fill omissions from the task-local source of truth without changing values."""
    merged = deepcopy(current_goal) if isinstance(current_goal, dict) else {}
    if not isinstance(task_goal, dict):
        return merged
    for key, source_value in task_goal.items():
        if source_value in (None, "", [], {}):
            continue
        current_value = merged.get(key)
        if current_value in (None, "", [], {}):
            merged[key] = deepcopy(source_value)
            continue
        if isinstance(current_value, dict) and isinstance(source_value, dict):
            merged[key] = _merge_missing_canonical_goal_fields(
                current_value,
                source_value,
            )
    return merged


def _save_goal_payload(
    run_dir: str,
    payload: Dict[str, Any],
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> None:
    def _has_split_per_site_windows(goal: Dict[str, Any]) -> bool:
        programs = goal.get("design_programs") if isinstance(goal.get("design_programs"), list) else []
        count = 0
        for program in programs:
            if not isinstance(program, dict):
                continue
            constraints = program.get("region_constraints") if isinstance(program.get("region_constraints"), list) else []
            if any(isinstance(item, dict) and isinstance(item.get("splice_relative_window"), dict) for item in constraints):
                count += 1
        return count >= 2

    def _suppress_superseded_per_site_constraints(goal: Dict[str, Any], final_goal: Optional[Dict[str, Any]] = None) -> None:
        if not isinstance(goal, dict):
            return
        preseed = goal.get("per_site_window_program_preseed")
        if not (isinstance(preseed, dict) and str(preseed.get("status") or "").strip().lower() == "applied"):
            return
        if not _has_split_per_site_windows(goal):
            return
        for key, superseded_key in (
            ("region_constraints", "superseded_per_site_region_constraints"),
            ("motif_tiling", "superseded_per_site_motif_tiling"),
        ):
            value = goal.pop(key, None)
            if value not in (None, "", [], {}) and goal.get(superseded_key) in (None, "", [], {}):
                goal[superseded_key] = deepcopy(value)
                if isinstance(final_goal, dict):
                    final_goal[superseded_key] = deepcopy(value)
            if isinstance(final_goal, dict):
                final_goal.pop(key, None)

    run_path = Path(run_dir).expanduser()
    payload_to_write = dict(payload) if isinstance(payload, dict) else {}
    final_payload_to_write = dict(final_payload) if isinstance(final_payload, dict) else {}
    structured_goal_to_write = deepcopy(structured_goal) if isinstance(structured_goal, dict) else {}
    request_text = str(payload_to_write.get("request") or final_payload_to_write.get("request") or "").strip()
    if isinstance(structured_goal_to_write, dict) and structured_goal_to_write:
        try:
            structured_goal_to_write = apply_parameter_constraints_to_goal(structured_goal_to_write, request_text)
            runtime = runtime_services._goal_runtime_module()
            normalize_regions = getattr(runtime, "_normalize_region_constraints_in_goal", None)
            if callable(normalize_regions):
                normalize_regions(structured_goal_to_write)
        except Exception:
            pass
    # Guard against accidental recursive embedding (e.g., structured_goal -> report_payload -> structured_goal).
    if isinstance(structured_goal_to_write, dict):
        structured_goal_to_write.pop("report_payload", None)
    if isinstance(final_payload_to_write, dict):
        embedded_structured = (
            final_payload_to_write.get("structured_goal")
            if isinstance(final_payload_to_write.get("structured_goal"), dict)
            else {}
        )
        if isinstance(embedded_structured, dict):
            embedded_structured = dict(embedded_structured)
            embedded_structured.pop("report_payload", None)
            final_payload_to_write["structured_goal"] = embedded_structured
    request_envelope_to_write = (
        payload_to_write.get("request_envelope")
        if isinstance(payload_to_write.get("request_envelope"), dict)
        else final_payload_to_write.get("request_envelope")
        if isinstance(final_payload_to_write.get("request_envelope"), dict)
        else {}
    )
    if isinstance(request_envelope_to_write, dict) and request_envelope_to_write:
        request_envelope_to_write = deepcopy(request_envelope_to_write)
        embedded_structured = (
            request_envelope_to_write.get("structured_goal")
            if isinstance(request_envelope_to_write.get("structured_goal"), dict)
            else {}
        )
        if isinstance(embedded_structured, dict):
            embedded_structured = deepcopy(embedded_structured)
            try:
                embedded_structured = apply_parameter_constraints_to_goal(embedded_structured, request_text)
            except Exception:
                pass
            embedded_structured.pop("report_payload", None)
            request_envelope_to_write["structured_goal"] = embedded_structured
        # Saving an already reviewed request must not start another model call
        # or introduce an unreviewed edit while serializing the audit record.
        request_contracts._normalize_request_envelope_embedded_parameter_constraints(
            request_envelope_to_write, request_text, allow_binding_repair=False,
        )
        task_goal: Dict[str, Any] = {}
        single_design_task: Optional[Dict[str, Any]] = None
        tasks = request_envelope_to_write.get("tasks") if isinstance(request_envelope_to_write.get("tasks"), list) else []
        design_tasks = [
            task
            for task in tasks
            if isinstance(task, dict)
            and task_dependencies._normalize_task_type_value(task.get("task_type"))
            == "design_new_asos"
        ]
        if len(design_tasks) == 1:
            single_design_task = design_tasks[0]
            task_context = single_design_task.get("context") if isinstance(single_design_task.get("context"), dict) else {}
            if isinstance(task_context.get("structured_goal"), dict):
                task_goal = task_context.get("structured_goal") or {}
        goal_validation = (
            structured_goal_to_write.get("goal_schema_validation")
            if isinstance(structured_goal_to_write.get("goal_schema_validation"), dict)
            else {}
        )
        authoritative_goal = goal_validation.get("ok") is True
        if task_goal and not authoritative_goal:
            structured_goal_to_write = _merge_missing_canonical_goal_fields(
                structured_goal_to_write,
                task_goal,
            )
            try:
                structured_goal_to_write = apply_parameter_constraints_to_goal(
                    structured_goal_to_write,
                    request_text,
                )
                runtime = runtime_services._goal_runtime_module()
                normalize_regions = getattr(
                    runtime,
                    "_normalize_region_constraints_in_goal",
                    None,
                )
                if callable(normalize_regions):
                    normalize_regions(structured_goal_to_write)
            except Exception:
                pass
            _suppress_superseded_per_site_constraints(structured_goal_to_write, final_payload_to_write)
        if isinstance(single_design_task, dict) and structured_goal_to_write:
            task_context = (
                deepcopy(single_design_task.get("context"))
                if isinstance(single_design_task.get("context"), dict)
                else {}
            )
            task_context["structured_goal"] = deepcopy(structured_goal_to_write)
            single_design_task["context"] = task_context
        if structured_goal_to_write:
            request_envelope_to_write["structured_goal"] = deepcopy(
                structured_goal_to_write
            )
        final_payload_to_write["request_envelope"] = request_envelope_to_write
        payload_to_write["request_envelope"] = request_envelope_to_write
    # The independent, quoted request audit is authoritative for count scope.
    # A stale task-envelope copy can otherwise restore an inferred per-site
    # minimum after a global panel count or ordered roles were reconciled.
    audit = final_payload_to_write.get("request_obligation_audit")
    audited_count = audit.get("candidate_count") if isinstance(audit, dict) else None
    audited_roles = audit.get("candidate_role_ranking") if isinstance(audit, dict) else None
    global_count_audited = (isinstance(audited_count, dict) and audited_count.get("scope") == "global"
                            and audited_count.get("kind") in {"exact", "minimum", "maximum"})
    role_counts_audited = (isinstance(audited_roles, dict) and audited_roles.get("status") == "applied"
                          and isinstance(audited_roles.get("contract"), dict)
                          and audited_roles["contract"] == structured_goal_to_write.get("candidate_role_selection")
                          and not (isinstance(audited_count, dict) and audited_count.get("scope") == "per_site"))
    if (isinstance(audit, dict) and audit.get("status") == "accepted"
            and not audit.get('per_site_count')
            and (global_count_audited or role_counts_audited)):
        containers = [structured_goal_to_write, final_payload_to_write]
        if isinstance(request_envelope_to_write, dict):
            containers.extend((request_envelope_to_write,
                               request_envelope_to_write.get("default_context")))
            for task in request_envelope_to_write.get("tasks") or []:
                if isinstance(task, dict):
                    context = task.get("context")
                    containers.extend((task, context))
        containers += [container.get("structured_goal") for container in containers
                       if isinstance(container, dict)]
        for container in containers:
            if isinstance(container, dict):
                container.pop("candidate_limit_per_site", None)
                container.pop("min_asos_per_site", None)
                container.pop("per_site_candidate_limit", None)
    _suppress_superseded_per_site_constraints(structured_goal_to_write, final_payload_to_write)
    final_payload_to_write["structured_goal"] = structured_goal_to_write
    payload_to_write["final_payload"] = final_payload_to_write
    goal_path = run_state._write_run_path(run_path, "goal_intake.json")
    structured_path = run_state._write_run_path(run_path, "structured_goal.json")
    request_envelope_path = run_state._write_run_path(run_path, "request_envelope.json")
    ensure_run_parent(goal_path)
    ensure_run_parent(structured_path)
    ensure_run_parent(request_envelope_path)
    records = [(goal_path, payload_to_write), (structured_path, structured_goal_to_write)]
    if isinstance(request_envelope_to_write, dict) and request_envelope_to_write:
        records.append((request_envelope_path, request_envelope_to_write))
    write_intake_records(records)
    write_layout_manifest(run_path)


def _sanitize_run_dir_gene_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "GOAL"
    safe = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return (safe or "GOAL").upper()


def _rewrite_path_prefix(value: Any, old_prefix: str, new_prefix: str) -> Any:
    if isinstance(value, str):
        if value == old_prefix:
            return new_prefix
        old_with_sep = old_prefix + os.sep
        if value.startswith(old_with_sep):
            return new_prefix + value[len(old_prefix):]
        return value
    if isinstance(value, list):
        return [_rewrite_path_prefix(item, old_prefix, new_prefix) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_path_prefix(item, old_prefix, new_prefix) for key, item in value.items()}
    return value


def _maybe_rename_run_dir_with_gene(
    *,
    state: Dict[str, Any],
    payload: Dict[str, Any],
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    reason: str,
    state_path: str = "",
) -> Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any], bool, str]:
    run_dir_raw = state.get("run_dir")
    run_dir = run_dir_raw.strip() if isinstance(run_dir_raw, str) and run_dir_raw.strip() else ""
    if not run_dir:
        return run_dir, payload, structured_goal, final_payload, False, state_path

    run_path = Path(run_dir).expanduser()
    match = re.match(r"^goal_(\d+)_GOAL$", run_path.name)
    if not match:
        return run_dir, payload, structured_goal, final_payload, False, state_path

    gene_label = (
        str(structured_goal.get("gene_symbol") or "").strip()
        or str(final_payload.get("gene_symbol") or "").strip()
        or str(structured_goal.get("gene_id") or "").strip()
        or str(final_payload.get("gene_id") or "").strip()
    )
    safe_gene = _sanitize_run_dir_gene_label(gene_label)
    if safe_gene == "GOAL":
        return run_dir, payload, structured_goal, final_payload, False, state_path

    new_path = run_path.parent / f"goal_{match.group(1)}_{safe_gene}"
    if new_path == run_path:
        return run_dir, payload, structured_goal, final_payload, False, state_path
    if new_path.exists():
        run_state._event(
            state,
            "run_dir_rename_skipped",
            f"Skipping run-dir rename to {new_path.name}: destination already exists.",
            level="warning",
        )
        return run_dir, payload, structured_goal, final_payload, False, state_path

    try:
        run_path.rename(new_path)
    except Exception as exc:
        run_state._event(
            state,
            "run_dir_rename_skipped",
            f"Skipping run-dir rename due to filesystem error: {exc}",
            level="warning",
        )
        return run_dir, payload, structured_goal, final_payload, False, state_path

    old_dir = str(run_path)
    new_dir = str(new_path)
    rewritten_payload = _rewrite_path_prefix(payload, old_dir, new_dir)
    rewritten_structured_goal = _rewrite_path_prefix(structured_goal, old_dir, new_dir)
    rewritten_final_payload = _rewrite_path_prefix(final_payload, old_dir, new_dir)

    state["run_dir"] = new_dir
    if isinstance(state.get("last_error"), (dict, list, str)):
        state["last_error"] = _rewrite_path_prefix(state.get("last_error"), old_dir, new_dir)
    if isinstance(state.get("invalidated_artifacts"), list):
        state["invalidated_artifacts"] = _rewrite_path_prefix(state.get("invalidated_artifacts"), old_dir, new_dir)
    if isinstance(state.get("replay"), dict):
        state["replay"] = _rewrite_path_prefix(state.get("replay"), old_dir, new_dir)
    if isinstance(state.get("last_snapshot_path"), str):
        state["last_snapshot_path"] = _rewrite_path_prefix(state.get("last_snapshot_path"), old_dir, new_dir)
    state["artifacts"] = run_state._discover_core_artifacts(new_dir)
    new_state_path = _rewrite_path_prefix(state_path, old_dir, new_dir) if state_path else state_path
    run_state._event(
        state,
        "run_dir_renamed",
        f"Renamed run directory from {run_path.name} to {new_path.name} ({reason}).",
    )
    if new_state_path:
        try:
            run_state._save_state(str(new_state_path), state, snapshot_reason=f"run_dir_renamed_{reason}")
        except Exception:
            pass
    return new_dir, rewritten_payload, rewritten_structured_goal, rewritten_final_payload, True, str(new_state_path)


def _tool_failure(
    *,
    state: Dict[str, Any],
    state_path: str,
    tool_name: str,
    stage_name: str,
    phase: str,
    error_kind: str,
    error_message: str,
    attempt: Optional[int] = None,
    log_path: str = "",
    details: Optional[Dict[str, Any]] = None,
    fatal: bool = False,
) -> Dict[str, Any]:
    if attempt is None:
        attempt = run_state._next_stage_attempt(state, stage_name)
    max_retries = run_state._max_stage_retries(state)
    external_retry = bool(
        isinstance(details, dict)
        and _coerce_bool(details.get("retryable_external_service")) is True
        and attempt <= run_state._max_external_service_retries(state)
    )
    can_retry = (not fatal) and (attempt <= max_retries or external_retry)
    state["status"] = "failed"
    state["phase"] = phase
    last_error: Dict[str, Any] = {
        "kind": error_kind,
        "message": error_message,
        "failed_tool": tool_name,
        "stage": stage_name,
        "attempt": attempt,
        "max_stage_retries": max_retries,
        "retryable": can_retry,
    }
    if log_path:
        last_error["log_path"] = log_path
    if isinstance(details, dict):
        for key, value in details.items():
            if key not in last_error:
                last_error[key] = value
    state["last_error"] = last_error
    run_state._event(
        state,
        phase,
        f"{tool_name} failed on attempt {attempt} (retry={'yes' if can_retry else 'no'}): {error_message}",
        level="error",
    )
    run_state._mark_last_tool(state, tool_name, "retryable_error" if can_retry else "fatal_error")
    state_save_error = ""
    try:
        run_state._save_state(state_path, state, snapshot_reason=f"{tool_name}_failed")
    except Exception as exc:
        state_save_error = str(exc)
    response: Dict[str, Any] = {
        "status": "retryable_error" if can_retry else "fatal_error",
        "error": error_kind,
        "message": error_message,
        "failed_tool": tool_name,
        "stage": stage_name,
        "attempt": attempt,
        "max_stage_retries": max_retries,
    }
    if state_save_error:
        response["state_save_error"] = state_save_error
    if log_path:
        response["log_path"] = log_path
    if isinstance(details, dict):
        response.update(details)
    return response


def _scoped_design_integrity(run_dir: str, task: Dict[str, Any], envelope: Dict[str, Any], *, skip_router: bool) -> Optional[Dict[str, Any]]:
    """Validate an executed child where a task delegates its design pipeline."""
    task_id = str(task.get("task_id") or "")
    root_name = "v3_tasks" if envelope.get("schema_version") == "v3" else "v2_tasks"
    result_path = run_state._run_path(run_dir, root_name, task_id, "design_task_result.json")
    if not result_path.is_file():
        return None
    try:
        result = run_state._read_json(result_path)
        if not isinstance(result, dict):
            raise ValueError("child_record_not_an_object")
        child_dir = Path(result.get("child_run_dir") or "").resolve()
        child_root = (Path(run_dir) / "child_runs").resolve()
        if result.get("task_id") != task_id or child_dir == child_root or not child_dir.is_relative_to(child_root):
            raise ValueError("child_identity_or_scope_mismatch")
        if result.get("child_status") not in {"run_complete", "completed"}:
            raise ValueError("child_not_completed")
        integrity = _extract_pipeline_integrity(str(child_dir), run_state._discover_core_artifacts(str(child_dir)), skip_router=skip_router)
        if "design_delivery" not in integrity and "scoped_design_integrity" not in integrity:
            raise ValueError("child_design_contract_missing")
        return integrity
    except (ValueError, OSError, TypeError) as exc:
        return {"ok": False, "blocking_errors": [f"scoped_design_record_invalid:{exc}"]}


def _extract_pipeline_integrity(
    run_dir: str,
    artifacts: Dict[str, Any],
    *,
    skip_router: bool,
) -> Dict[str, Any]:
    from . import (
        exports as report_exports, recommendations as panel_review, stage as stage_control,
        tiling as tiling_tools,
    )
    exists = artifacts.get("exists") if isinstance(artifacts, dict) else {}
    markers = artifacts.get("markers") if isinstance(artifacts, dict) else {}
    report_md_exists = bool(isinstance(exists, dict) and exists.get("report_md"))
    report_html_exists = bool(isinstance(exists, dict) and exists.get("report_html"))
    summary: Dict[str, Any] = {
        "report_md_exists": report_md_exists,
        "report_html_exists": report_html_exists,
        "report_exists": bool(report_md_exists and report_html_exists),
        "router_expected": False,
        "router_executed": bool(isinstance(markers, dict) and markers.get("has_routing")),
        "tiling_ok": True,
        "blocking_errors": [],
        "warnings": [],
    }
    if not report_md_exists:
        summary["blocking_errors"].append("report_md_missing")
    if not report_html_exists:
        summary["blocking_errors"].append("report_html_missing")

    goal_payload = _load_goal_intake_payload(run_dir)
    final_payload = goal_payload.get("final_payload") if isinstance(goal_payload.get("final_payload"), dict) else {}
    # Native writers persist the current goal inside final_payload. A legacy
    # top-level copy may be absent or stale and must not bypass delivery checks.
    structured_goal = final_payload.get("structured_goal")
    if not isinstance(structured_goal, dict) or not structured_goal:
        structured_goal = goal_payload.get("structured_goal")
    if not isinstance(structured_goal, dict) or not structured_goal:
        structured_goal = tiling_tools._load_goal_context_from_run_dir(run_dir)["structured_goal"]
    request_envelope = (
        goal_payload.get("request_envelope")
        if isinstance(goal_payload.get("request_envelope"), dict)
        else final_payload.get("request_envelope")
        if isinstance(final_payload.get("request_envelope"), dict)
        else {}
    )
    from ..requested_artifacts import requested_artifact_errors
    requested_paths = report_exports._requested_output_paths(run_dir, request_envelope.get("final_outputs"))
    for literal_path in model_calls._explicit_output_artifact_paths(
        str(goal_payload.get("request") or "")
    ):
        if literal_path not in requested_paths:
            requested_paths.append(literal_path)
    summary["requested_output_paths"] = [str(path) for path in requested_paths]
    summary["blocking_errors"].extend(requested_artifact_errors(requested_paths))
    delivery_receipt = run_state._run_path(run_dir, "requested_artifacts") / "delivery.json"
    if delivery_receipt.is_file():
        try:
            prior_delivery = run_state._read_json(delivery_receipt)
            if prior_delivery.get("ok") is not True:
                summary["blocking_errors"].append("requested_output_delivery_incomplete")
        except (OSError, ValueError, AttributeError):
            summary["blocking_errors"].append("requested_output_delivery_receipt_invalid")
    workflow_name = str(request_envelope.get("workflow_name") or "").strip().lower()
    request_mode = task_dependencies._normalize_request_mode(request_envelope.get("request_mode"))
    response_mode = task_dependencies._normalize_response_mode(request_envelope.get("response_mode"))
    request_tasks = [task for task in (request_envelope.get("tasks") or []) if isinstance(task, dict)]
    has_design_task = any(
        str(task.get("task_type") or "").strip().lower() == "design_new_asos"
        for task in request_tasks
    )
    has_composite_task = any(
        str(task.get("task_type") or "").strip().lower() == "build_composite_report"
        for task in request_tasks
    )
    composite_required = (
        request_mode == "composite"
        or (response_mode == "composite" and (len(request_tasks) > 1 or has_composite_task))
    )
    if response_mode == "composite" and not composite_required:
        summary["warnings"].append("stale_single_task_composite_response_mode_ignored")

    # The task graph, not a legacy workflow label, determines whether design
    # artifacts are required. A compare/evaluate/analysis-only request may
    # inherit workflow_name="design_new_asos" from its controller while its
    # completed task has no structured design goal or strategy router.
    if not composite_required and not has_design_task and (
        request_tasks or (workflow_name and workflow_name != "design_new_asos")
    ):
        summary["ok"] = bool(summary["report_exists"] and not summary["blocking_errors"])
        return summary

    if not composite_required and has_design_task and len(request_tasks) == 1:
        scoped = _scoped_design_integrity(run_dir, request_tasks[0], request_envelope, skip_router=skip_router)
        if scoped is not None:
            summary["scoped_design_integrity"] = scoped
            if scoped.get("ok") is not True:
                summary["blocking_errors"].append("scoped_design_delivery_incomplete")
            summary["ok"] = bool(summary["report_exists"] and not summary["blocking_errors"])
            return summary

    if composite_required:
        composite_md_exists = bool(isinstance(exists, dict) and exists.get("composite_report_md"))
        composite_json_exists = bool(isinstance(exists, dict) and exists.get("composite_report_json"))
        task_index_exists = bool(isinstance(exists, dict) and exists.get("task_index_json"))
        summary.update(
            {
                "composite_report_md_exists": composite_md_exists,
                "composite_report_json_exists": composite_json_exists,
                "task_index_exists": task_index_exists,
                "completed_task_count": 0,
                "requested_task_count": len(
                    request_tasks
                ),
            }
        )
        if not composite_md_exists:
            summary["blocking_errors"].append("composite_report_md_missing")
        if not composite_json_exists:
            summary["blocking_errors"].append("composite_report_json_missing")
        if not task_index_exists:
            summary["blocking_errors"].append("task_index_missing")

        composite_payload: Dict[str, Any] = {}
        if composite_json_exists:
            try:
                composite_payload = run_state._read_json(run_state._run_path(run_dir, "composite_report.json"))
            except Exception:
                summary["blocking_errors"].append("composite_report_json_invalid")
            if isinstance(composite_payload, dict):
                summary["composite_report_status"] = str(
                    composite_payload.get("report_status") or ""
                ).strip().lower()
                if summary["composite_report_status"] == "partial":
                    summary["warnings"].append("composite_report_partial")

        indexed_tasks: Dict[str, Dict[str, Any]] = {}
        if task_index_exists:
            try:
                task_index_payload = run_state._read_json(run_state._run_path(run_dir, "task_index.json"))
            except Exception:
                task_index_payload = {}
                summary["blocking_errors"].append("task_index_invalid")
            for task_entry in task_index_payload.get("tasks") or []:
                if not isinstance(task_entry, dict):
                    continue
                task_id = str(task_entry.get("task_id") or "").strip()
                if task_id:
                    indexed_tasks[task_id] = task_entry

        completed_task_count = 0
        for requested_task in request_tasks:
            task_id = str(requested_task.get("task_id") or "").strip()
            task_type = str(requested_task.get("task_type") or "").strip().lower()
            indexed_task = indexed_tasks.get(task_id)
            if not task_id or not isinstance(indexed_task, dict):
                summary["blocking_errors"].append(f"task_index_entry_missing:{task_id or 'unknown'}")
                continue
            if str(indexed_task.get("status") or "").strip().lower() != "completed":
                summary["blocking_errors"].append(f"task_not_completed:{task_id}")
                continue
            completed_task_count += 1
            if task_type != "design_new_asos":
                continue
            scoped = _scoped_design_integrity(run_dir, requested_task, request_envelope, skip_router=skip_router)
            if scoped is not None and scoped.get("ok") is not True:
                summary["blocking_errors"].append(f"scoped_design_delivery_incomplete:{task_id}")
            if scoped is not None:
                summary.setdefault("scoped_design_integrity", {})[task_id] = scoped
                if scoped.get("warnings"):
                    summary["warnings"].append(f"scoped_design_warnings:{task_id}")
            outcome = indexed_task.get("design_outcome")
            if not isinstance(outcome, dict):
                summary["blocking_errors"].append(f"design_outcome_missing:{task_id}")
                continue
            outcome_status = str(outcome.get("outcome_status") or "").strip().lower()
            if outcome_status == "completed_missing_required_evidence":
                summary["warnings"].append(f"design_outcome_partial:{task_id}")
            elif outcome_status == "skipped":
                summary["warnings"].append(f"design_outcome_skipped:{task_id}")
            elif outcome_status not in {"completed_with_candidates", "completed_no_candidates"}:
                summary["blocking_errors"].append(f"design_outcome_incomplete:{task_id}")
            if outcome.get("missing_required_evidence"):
                summary["warnings"].append(f"design_evidence_missing:{task_id}")
            if outcome_status == "skipped":
                continue
            if scoped is None:
                summary["warnings"].append(f"scoped_design_screening_unverified:{task_id}")
            outcome_artifacts = outcome.get("artifacts") if isinstance(outcome.get("artifacts"), dict) else {}
            for artifact_key in ("generated_aso_set_json", "generated_filter_trace_json"):
                artifact_path = str(outcome_artifacts.get(artifact_key) or "").strip()
                if not artifact_path or not Path(artifact_path).is_file():
                    summary["blocking_errors"].append(
                        f"design_artifact_missing:{task_id}:{artifact_key}"
                    )
        summary["completed_task_count"] = completed_task_count
        summary["ok"] = bool(summary["report_exists"] and not summary["blocking_errors"])
        return summary

    if (has_design_task or workflow_name == "design_new_asos") and not structured_goal:
        summary["blocking_errors"].append("design_goal_missing")
    router_expected = False
    if not skip_router:
        router_expected = stage_control._resolve_run_splice_router(run_dir)
    summary["router_expected"] = router_expected
    routing_skip = stage_control._routing_skipped_for_run(final_payload, structured_goal)
    if routing_skip.get("skipped"):
        summary["router_skipped"] = True
        reason = str(routing_skip.get("reason") or "routing_skipped").strip()
        if reason:
            summary["warnings"].append(reason)

    if router_expected and not summary["router_executed"] and not routing_skip.get("skipped"):
        summary["blocking_errors"].append("router_missing_when_expected")

    if stage_control._routing_required_after_splice_eval(run_dir) and not routing_skip.get("skipped"):
        summary["blocking_errors"].append("routing_missing_after_splice_eval")
        summary["router_executed"] = False

    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
    if isinstance(tiling_results, dict) and tiling_results.get("error"):
        summary["tiling_ok"] = False
        summary["blocking_errors"].append("tiling_failed")

    from aso_agents.design_delivery import design_delivery
    branches = report_builder._build_branch_outcomes_for_report(structured_goal, final_payload)
    if has_design_task and not any(branch.get("requested") for branch in branches.values()):
        summary["blocking_errors"].append("design_branch_contract_missing")
    if any(branch.get("requested") for branch in branches.values()):
        binding_path = Path(run_dir) / "requested_binding_site_sets.json"
        binding_sets = json.loads(binding_path.read_text()) if binding_path.is_file() else {}
        candidate_set = panel_review._load_generated_set_payload(str(run_state._run_path(run_dir, "generated_aso_set.json")))
        delivery = design_delivery(structured_goal,
            candidate_set, branches,
            binding_sets=binding_sets,
            intervals_for_row=runtime_services._goal_runtime_module()._tile_row_overlap_intervals)
        summary["design_delivery"] = delivery
        summary["blocking_errors"].extend(delivery["errors"])
        from ..screening_delivery import screening_delivery
        from ..tiling_agent import _resolve_num_mismatches
        required_species = panel_review._requested_species_from_contexts(None, structured_goal)
        if not required_species:
            required_species = [normalize_species(structured_goal.get("species"))]
        required_species = list(dict.fromkeys(required_species +
            [normalize_species(key) for key in structured_goal.get("off_target_species") or []]))
        delivered_rows = list(candidate_set.get("rows") or [])
        for group in binding_sets.get("sets") or []:
            delivered_rows.extend(group.get("rows") or [])
        screening = screening_delivery(delivered_rows, required_species=required_species,
            mismatch_budget=_resolve_num_mismatches(structured_goal, default=2))
        summary["off_target_screening"] = screening
        # Deliver the available designs and reports while retaining incomplete
        # screening as an explicit limitation. It must never become a zero count.
        summary["warnings"].extend(screening["errors"])

    summary["ok"] = bool(summary["report_exists"] and not summary["blocking_errors"])
    return summary
