"""Guard execution boundaries and record idempotent stage completion."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import (
    checkpoints as checkpoint_store, clarifications as clarification_rules, jobs as design_jobs,
    programs as program_rules, report_payload as report_builder, runtime as runtime_services,
    state as run_state, task_graph as task_dependencies,
)
from .controller_policy import _DEFAULT_ALLOWED_NEXT_TOOLS
from .runtime import _coerce_bool
from aso_agents.goal_contract import canonical_gapmer_programs_exclude_splicing
from aso_agents.goal_values import has_splice_objective_signal as _has_splice_objective_signal
from aso_agents.species_config import normalize_species


def _goal_payload_context(run_dir: str) -> Dict[str, Any]:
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
    return {
        "payload": payload,
        "final_payload": final_payload,
        "structured_goal": structured_goal,
        "request_envelope": request_envelope,
    }


def _routing_required_after_splice_eval(run_dir: str) -> bool:
    context = _goal_payload_context(run_dir)
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    if _routing_skipped_for_run(final_payload, structured_goal).get("skipped"):
        return False
    tiling_results = final_payload.get("tiling_results") if isinstance(final_payload.get("tiling_results"), dict) else {}
    splice_eval = tiling_results.get("splice_transformer") if isinstance(tiling_results, dict) else None
    splice_eval_executed = bool(isinstance(splice_eval, dict) and splice_eval and not splice_eval.get("skipped"))
    router_present = bool(_artifact_markers_for_run(run_dir).get("has_routing"))
    return bool(splice_eval_executed and not router_present)


def _routing_skipped_for_run(
    final_payload: Dict[str, Any],
    structured_goal: Dict[str, Any],
) -> Dict[str, Any]:
    for source in (final_payload, structured_goal):
        if not isinstance(source, dict):
            continue
        skipped = source.get("strategy_routing_skipped")
        if isinstance(skipped, dict) and bool(skipped.get("skipped")):
            return skipped
    return {}


def _normalize_isoform_scope_source(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "user": "user_specified",
        "explicit": "user_specified",
        "explicit_user": "user_specified",
        "user_locked": "user_specified",
        "resolver": "resolver_inferred",
        "inferred": "resolver_inferred",
        "resolved": "resolver_inferred",
        "auto": "resolver_inferred",
        "default": "resolver_inferred",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"user_specified", "resolver_inferred"} else ""


def _tiling_reference_requirement_groups(species: Optional[str]) -> List[Tuple[str, List[str]]]:
    species_key = normalize_species(species)
    species_cfg = runtime_services.get_species_config(species_key)
    bowtie_prefix = Path(species_cfg.bowtie_prefix)
    groups = [
        (f"{species_key} genome FASTA", [str(species_cfg.genome_fasta)]),
        (f"{species_cfg.ucsc_build} chrom sizes", [str(species_cfg.chrom_sizes_path)]),
        (f"{species_key} GTF annotation", [str(species_cfg.gtf_path)]),
        (
            f"{species_cfg.ucsc_build} Bowtie 1 index set",
            [
                f"{bowtie_prefix}.1.ebwt",
                f"{bowtie_prefix}.2.ebwt",
                f"{bowtie_prefix}.3.ebwt",
                f"{bowtie_prefix}.4.ebwt",
                f"{bowtie_prefix}.rev.1.ebwt",
                f"{bowtie_prefix}.rev.2.ebwt",
            ],
        ),
    ]
    if str(getattr(species_cfg, "conservation_mode", "available") or "available") != "disabled":
        groups.insert(2, (f"{species_cfg.ucsc_build} phastCons bigWig", [str(species_cfg.phastcons_path)]))
        groups.insert(3, (f"{species_cfg.ucsc_build} phyloP bigWig", [str(species_cfg.phylop_path)]))
    return groups


def _extract_species_from_run(run_dir: str) -> Optional[str]:
    context = _goal_payload_context(run_dir)
    structured_goal = context["structured_goal"]
    species = structured_goal.get("species")
    if not isinstance(species, str):
        return None
    value = species.strip().lower()
    return value or None


def _normalize_target_region(region: Any) -> str:
    if not isinstance(region, str):
        return ""
    normalized = region.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "utr_3": "utr3",
        "3utr": "utr3",
        "utr_5": "utr5",
        "5utr": "utr5",
    }
    return aliases.get(normalized, normalized)


def _scoped_steric_splice_requirement(final_payload, structured_goal, stage):
    """Aggregate per-branch requirements before consulting a legacy run flag."""
    jobs = design_jobs._get_design_jobs(final_payload, "steric")
    programs = program_rules._design_programs(structured_goal, "steric")
    if not jobs and not programs:
        if canonical_gapmer_programs_exclude_splicing(structured_goal):
            return False
        return None
    resolver = (design_jobs._design_request_requires_splice_eval if stage == "eval"
                else design_jobs._design_request_requires_splice_router)
    return any(resolver(branch, fallback_goal=structured_goal)
               for branch in (jobs or programs)
               if str(branch.get("status") or "").lower() != "skipped"
               and _coerce_bool(branch.get("skipped")) is not True)


def _resolve_run_splice_eval(run_dir: str) -> bool:
    context = _goal_payload_context(run_dir)
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    steric_jobs = final_payload.get("steric_design_jobs") if isinstance(final_payload.get("steric_design_jobs"), list) else []
    if _coerce_bool(final_payload.get("steric_constraints_exhausted")) or _coerce_bool(structured_goal.get("steric_constraints_exhausted")):
        if steric_jobs and not any(design_jobs._normalize_region_rows(job.get("region_rows")) for job in steric_jobs if isinstance(job, dict)):
            return False

    scoped = _scoped_steric_splice_requirement(final_payload, structured_goal, "eval")
    if scoped is not None:
        return scoped

    target_region = _normalize_target_region(structured_goal.get("target_region"))
    intent = str(structured_goal.get("intent") or "").strip().lower()
    if intent == "binding" and target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False

    explicit = _coerce_bool(final_payload.get("run_splice_eval"))
    if explicit is None:
        explicit = _coerce_bool(structured_goal.get("run_splice_eval"))
    if explicit is not None:
        return explicit
    if program_rules._design_programs_are_gapmer_only(structured_goal):
        return False
    if _has_splice_objective_signal(structured_goal):
        return True

    runtime = runtime_services._goal_runtime_module()
    resolver = getattr(runtime, "_resolve_run_splice_eval", None)
    if callable(resolver):
        try:
            return bool(resolver(structured_goal))
        except Exception:
            pass

    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False

    if intent == "binding":
        return False

    return True


def _resolve_run_splice_router(run_dir: str) -> bool:
    context = _goal_payload_context(run_dir)
    payload = context["payload"]
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    steric_jobs = final_payload.get("steric_design_jobs") if isinstance(final_payload.get("steric_design_jobs"), list) else []
    if _coerce_bool(final_payload.get("steric_constraints_exhausted")) or _coerce_bool(structured_goal.get("steric_constraints_exhausted")):
        if steric_jobs and not any(design_jobs._normalize_region_rows(job.get("region_rows")) for job in steric_jobs if isinstance(job, dict)):
            return False
    scoped = _scoped_steric_splice_requirement(final_payload, structured_goal, "router")
    if scoped is not None:
        return scoped
    if not _resolve_run_splice_eval(run_dir):
        return False
    target_region = _normalize_target_region(structured_goal.get("target_region"))
    intent = str(structured_goal.get("intent") or "").strip().lower()
    if intent == "binding" and target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False
    explicit = _coerce_bool(final_payload.get("run_splice_router"))
    if explicit is None:
        explicit = _coerce_bool(structured_goal.get("run_splice_router"))
    if explicit is not None:
        return explicit
    if program_rules._design_programs_are_gapmer_only(structured_goal):
        return False
    if _has_splice_objective_signal(structured_goal):
        return True

    runtime = runtime_services._goal_runtime_module()
    resolver = getattr(runtime, "_resolve_run_splice_router", None)
    if callable(resolver):
        try:
            return bool(resolver(structured_goal, str(payload.get("request") or "")))
        except Exception:
            pass
    if _resolve_run_splice_eval(run_dir):
        return True
    return False


def _resolve_intent_knockdown(run_dir: str) -> bool:
    context = _goal_payload_context(run_dir)
    structured_goal = context["structured_goal"]
    routing = context["final_payload"].get("strategy_routing", structured_goal.get("strategy_routing"))
    if program_rules._gapmer_programs_are_conditional_fallback_only(structured_goal):
        path = run_state._run_path(Path(run_dir).expanduser(), "strategy_router_summary.json")
        if path.exists():
            try:
                routing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                routing = None
    return program_rules._gapmer_work_required(structured_goal, routing)


def _resolve_intent_steric(run_dir: str) -> bool:
    context = _goal_payload_context(run_dir)
    final_payload = context["final_payload"]
    structured_goal = context["structured_goal"]
    steric_jobs = final_payload.get("steric_design_jobs") if isinstance(final_payload.get("steric_design_jobs"), list) else []
    if _coerce_bool(final_payload.get("steric_constraints_exhausted")) or _coerce_bool(structured_goal.get("steric_constraints_exhausted")):
        if steric_jobs and not any(design_jobs._normalize_region_rows(job.get("region_rows")) for job in steric_jobs if isinstance(job, dict)):
            return False
    steric_programs = program_rules._design_programs(structured_goal, "steric")
    if steric_programs:
        return True
    if program_rules._design_programs_are_gapmer_only(structured_goal):
        return False
    if _resolve_intent_knockdown(run_dir):
        if not _resolve_run_splice_eval(run_dir) and not _resolve_run_splice_router(run_dir):
            return False
        return True
    intent = str(structured_goal.get("intent") or "").strip().lower()
    return intent in {"splice_modulation", "binding"}


def _artifact_markers_for_run(run_dir: str) -> Dict[str, Any]:
    artifacts = run_state._discover_core_artifacts(run_dir)
    markers = artifacts.get("markers") if isinstance(artifacts.get("markers"), dict) else {}
    return markers if isinstance(markers, dict) else {}


def _next_status_after_steric_uniqueness(run_dir: str) -> Tuple[str, str]:
    markers = _artifact_markers_for_run(run_dir)
    if markers.get("has_routing"):
        return "routing_ready", "routing_ready"
    if markers.get("has_splice_eval"):
        return "splice_eval_ready", "splice_eval_ready"
    return "steric_scoring_ready", "steric_scoring_ready"


def _clear_steric_uniqueness_outputs(
    *,
    run_dir: str,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    jobs: Optional[List[Dict[str, Any]]] = None,
    clear_aggregate: bool = False,
) -> None:
    run_root = Path(run_dir).expanduser().resolve()

    def _safe_remove(raw_path: Any) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        candidate = Path(raw_path).expanduser()
        try:
            resolved = candidate.resolve()
        except Exception:
            resolved = candidate
        if not checkpoint_store._is_within(run_root, resolved):
            return
        try:
            if resolved.exists() and not resolved.is_dir():
                resolved.unlink()
        except Exception:
            pass

    def _clear_result_payload(result_payload: Dict[str, Any], output_dir: str = "") -> None:
        for key in ("uniqueness_scored_path", "uniqueness_scored_path_unfiltered", "uniqueness_csv"):
            _safe_remove(result_payload.get(key))
            result_payload.pop(key, None)
        result_payload.pop("uniqueness_constraint_filtering", None)
        if output_dir:
            for name in (
                "steric_scored_uniqueness.json",
                "steric_scored_uniqueness.filtered.json",
                "steric_scored_uniqueness.unfiltered.json",
                "steric_uniqueness_ranked.csv",
                "steric_uniqueness_ranked.xlsx",
            ):
                _safe_remove(os.path.join(output_dir, name))

    if clear_aggregate:
        tiling_results = final_payload.get("tiling_results")
        if isinstance(tiling_results, dict):
            _clear_result_payload(tiling_results, str(run_state._write_run_path(run_dir, "tiling")))
            for name in (
                "steric_scored_uniqueness.json",
                "steric_scored_uniqueness.filtered.json",
                "steric_uniqueness_ranked.csv",
                "steric_uniqueness_ranked.xlsx",
                "scored_tiles.json",
                "scored_tiles.filtered.json",
            ):
                _safe_remove(str(run_state._write_run_path(run_dir, "tiling", name)))

    steric_results_by_job = design_jobs._ensure_design_results_map(
        structured_goal=structured_goal,
        final_payload=final_payload,
        modality="steric",
    )
    scoped_jobs = jobs if isinstance(jobs, list) else design_jobs._get_design_jobs(final_payload, "steric")
    for job in scoped_jobs:
        if not isinstance(job, dict):
            continue
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            continue
        job_result = steric_results_by_job.get(job_id)
        if isinstance(job_result, dict):
            _clear_result_payload(job_result, str(job_result.get("output_dir") or job.get("output_dir") or ""))


def _retry_tool_for_error_kind(error_kind: str) -> str:
    mapping = {
        "tool_parse_goal_failed": "tool_parse_goal_request",
        "tool_validate_goal_failed": "tool_validate_goal_schema",
        "tool_resolve_isoforms_failed": "tool_resolve_isoforms_and_sites",
        "tool_reference_preflight_failed": "tool_reference_preflight",
        "tool_reference_download_failed": "tool_download_reference_assets",
        "tool_region_constraints_failed": "tool_materialize_region_constraints",
        "tool_steric_targeting_failed": "tool_derive_exploratory_steric_regions",
        "tool_steric_regions_failed": "tool_build_steric_regions",
        "tool_gapmer_regions_failed": "tool_build_gapmer_regions",
        "tool_emit_tiling_config_failed": "tool_emit_tiling_config",
        "tool_steric_tiling_failed": "tool_run_steric_tiling",
        "tool_collect_steric_results_failed": "tool_collect_steric_results",
        "tool_filter_steric_tiles_failed": "tool_filter_steric_tiles",
        "tool_offtarget_expression_failed": "tool_annotate_offtarget_expression",
        "tool_steric_uniqueness_failed": "tool_score_steric_uniqueness",
        "tool_splice_eval_failed": "tool_run_splice_eval",
        "tool_routing_plan_failed": "tool_build_routing_plan",
        "tool_routing_execute_failed": "tool_execute_route_goal",
        "tool_routing_summary_failed": "tool_summarize_routes",
        "tool_gapmer_tiling_failed": "tool_run_gapmer_tiling",
        "tool_gapmer_uniqueness_failed": "tool_score_gapmer_uniqueness",
        "tool_gapmer_constraints_failed": "tool_apply_gapmer_constraints",
        "tool_report_payload_failed": "tool_build_report_payload",
        "tool_markdown_report_failed": "tool_write_markdown_report",
        "tool_aux_exports_failed": "tool_write_aux_exports",
        "tool_persist_outputs_failed": "tool_persist_run_outputs",
        "intake_subprocess_failed": "tool_parse_goal_request",
        "resolution_subprocess_failed": "tool_resolve_isoforms_and_sites",
        "region_assembly_subprocess_failed": "tool_build_steric_regions",
        "steric_tiling_subprocess_failed": "tool_run_steric_tiling",
        "steric_scoring_subprocess_failed": "tool_collect_steric_results",
        "splice_eval_subprocess_failed": "tool_run_splice_eval",
        "routing_subprocess_failed": "tool_build_routing_plan",
        "gapmer_tiling_subprocess_failed": "tool_run_gapmer_tiling",
        "gapmer_scoring_subprocess_failed": "tool_score_gapmer_uniqueness",
        "report_subprocess_failed": "tool_build_report_payload",
        "pipeline_subprocess_failed": "tool_parse_goal_request",
    }
    return mapping.get(str(error_kind or "").strip().lower(), "")


def _restart_stage_for_tool(tool_name: str) -> str:
    mapping = {
        "tool_parse_goal_request": "intake",
        "tool_validate_goal_schema": "intake",
        "tool_resolve_isoforms_and_sites": "resolution",
        "tool_reference_preflight": "preflight",
        "tool_download_reference_assets": "preflight",
        "tool_materialize_region_constraints": "region_assembly",
        "tool_derive_exploratory_steric_regions": "region_assembly",
        "tool_build_steric_regions": "region_assembly",
        "tool_build_gapmer_regions": "region_assembly",
        "tool_emit_tiling_config": "region_assembly",
        "tool_run_steric_tiling": "steric_tiling",
        "tool_collect_steric_results": "steric_tiling",
        "tool_filter_steric_tiles": "steric_scoring",
        "tool_annotate_offtarget_expression": "steric_scoring",
        "tool_score_steric_uniqueness": "steric_scoring",
        "tool_run_splice_eval": "splice_eval",
        "tool_build_routing_plan": "routing",
        "tool_execute_route_goal": "routing",
        "tool_summarize_routes": "routing",
        "tool_run_gapmer_tiling": "gapmer_tiling",
        "tool_score_gapmer_uniqueness": "gapmer_scoring",
        "tool_apply_gapmer_constraints": "gapmer_scoring",
        "tool_build_report_payload": "report",
        "tool_write_markdown_report": "report",
        "tool_write_aux_exports": "report",
        "tool_persist_run_outputs": "report",
    }
    return mapping.get(str(tool_name or "").strip(), "")


def _retry_target_from_error_metadata(
    last_error: Any,
) -> Tuple[str, str]:
    """Resolve a retry from producer-owned metadata, independent of error labels."""

    if not isinstance(last_error, dict):
        return "", ""
    failed_tool = str(last_error.get("failed_tool") or "").strip()
    failed_stage = task_dependencies._normalize_restart_stage(last_error.get("stage"))
    registered_stage = task_dependencies._normalize_restart_stage(
        _restart_stage_for_tool(failed_tool)
    )
    if (
        not failed_tool
        or failed_tool not in _DEFAULT_ALLOWED_NEXT_TOOLS
        or not failed_stage
        or failed_stage != registered_stage
    ):
        return "", ""
    return failed_tool, failed_stage


def _prepare_execution_stage(
    *,
    state_path: str,
    tool_name: str,
    stage_name: str,
    force_rerun: bool,
    issue_summary: str,
    invalidation_stage: str,
    invalidation_default_summary: str,
    invalidate_on_force: bool = True,
) -> Dict[str, Any]:
    from . import controller as run_controller, tiling as tiling_tools
    try:
        state = run_state._load_state(state_path)
    except Exception as exc:
        return {"status": "fatal_error", "error": f"state_read_failed: {exc}"}
    disallowed = clarification_rules._reject_disallowed_tool_call(
        state_path=state_path,
        state=state,
        tool_name=tool_name,
    )
    if isinstance(disallowed, dict):
        return disallowed
    run_state._mark_last_tool(state, tool_name, "started")
    force_stage = checkpoint_store._consume_force_rerun(state, stage_name, bool(force_rerun))
    run_dir = state.get("run_dir")
    if not isinstance(run_dir, str) or not run_dir.strip():
        run_state._mark_last_tool(state, tool_name, "fatal_error")
        run_state._save_state(state_path, state, snapshot_reason=f"{stage_name}_missing_run_dir")
        return {"status": "fatal_error", "error": "missing_run_dir_in_state"}
    run_dir = run_dir.strip()
    state_path = run_controller._relocate_agentic_state_into_run_dir(state, state_path, run_dir)
    from ..design_review import current
    if current() and tool_name in {
        "tool_derive_exploratory_steric_regions",
        "tool_build_gapmer_regions", "tool_build_steric_regions", "tool_emit_tiling_config",
        "tool_run_gapmer_tiling", "tool_run_steric_tiling",
    }:
        goal = tiling_tools._load_goal_context_from_run_dir(run_dir)["structured_goal"]
        if goal:
            current().plan(run_dir, goal)
    if tool_name in {"tool_build_report_payload", "tool_write_markdown_report"}:
        context = tiling_tools._load_goal_context_from_run_dir(run_dir)
        from ..design_delivery import unexecuted_design_branches
        pending = unexecuted_design_branches(context["structured_goal"],
            report_builder._build_branch_outcomes_for_report(context["structured_goal"], context["final_payload"]))
        if pending:
            return {"status": "blocked", "error": "design_execution_pending", "state_path": state_path,
                    "requested_branches": pending,
                    "allowed_next_tools": [f"tool_build_{modality}_regions" for modality in pending],
                    "message": "Requested design branches have no execution records. Build their regions before rendering the final report."}
    if force_stage and invalidate_on_force:
        invalidation = checkpoint_store._invalidate_downstream_outputs(
            state,
            run_dir=run_dir,
            restart_stage=invalidation_stage,
            issue_summary=(issue_summary or invalidation_default_summary).strip(),
            reason=f"stage_rerun_{stage_name}",
        )
        run_state._event(
            state,
            "invalidation",
            f"Invalidated {len(invalidation.get('removed_paths') or [])} downstream artifacts before {stage_name} rerun.",
        )
        state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    return {
        "status": "ok",
        "state": state,
        "run_dir": run_dir,
        "force_stage": force_stage,
        "state_path": str(run_state._state_path_to_obj(state_path)),
    }


def _finish_stage_idempotent(
    *,
    state: Dict[str, Any],
    state_path: str,
    tool_name: str,
    run_dir: str,
    status: str,
    phase: str,
    snapshot_reason: str,
    message: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    state["status"] = status
    state["phase"] = phase
    state["last_error"] = None
    state["pending_questions"] = []
    state["artifacts"] = run_state._discover_core_artifacts(run_dir)
    run_state._mark_last_tool(state, tool_name, "ok")
    run_state._event(state, phase, message)
    run_state._save_state(state_path, state, snapshot_reason=snapshot_reason)
    output: Dict[str, Any] = {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir,
        "idempotent": True,
    }
    if isinstance(extra, dict):
        output.update(extra)
    return output


def _promote_atomic_status(
    *,
    state_path: str,
    tool_name: str,
    status: str,
    phase: str,
    message: str,
    snapshot_reason: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    state = run_state._load_state(state_path)
    run_dir = state.get("run_dir")
    run_dir_text = run_dir.strip() if isinstance(run_dir, str) and run_dir.strip() else ""
    state["status"] = status
    state["phase"] = phase
    state["last_error"] = None
    state["pending_questions"] = []
    if run_dir_text:
        state["artifacts"] = run_state._discover_core_artifacts(run_dir_text)
    run_state._mark_last_tool(state, tool_name, "ok")
    run_state._event(state, phase, message)
    run_state._save_state(state_path, state, snapshot_reason=snapshot_reason)
    output: Dict[str, Any] = {
        "status": "ok",
        "state_path": str(run_state._state_path_to_obj(state_path)),
        "run_dir": run_dir_text or None,
    }
    if isinstance(extra, dict):
        output.update(extra)
    return output
