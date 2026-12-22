"""Write run outputs, worksheets, route tables and sequence exports."""

import csv
import json
import math
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import (
    constraints as constraint_rules, intake as goal_intake, programs as program_rules, services,
    splice_sites as site_mapping, transcript_choice as reference_choice,
)
from .normalization import _coerce_positive_int
from .services import _export_asos_to_genbank, _GENBANK_EXPORT_IMPORT_ERROR
from aso_agents.parameter_constraints import (
    apply_parameter_constraints_to_goal, _coerce_fraction, _word_to_int,
)
from aso_agents.reporting_contracts import exact_count_unit, generated_sequence_fields
from aso_agents.run_layout import canonical_run_path, ensure_run_parent, write_layout_manifest
from aso_agents.splice_safeguards import DEFAULT_GUARD_TOLERANCE
from aso_agents.splice_strategy_router_agent import execute_router_plan


ROUTER_CSV_DEFAULT_FIELDS: List[str] = [
    "chrom",
    "start_bp",
    "end_bp",
    "strand",
    "sequence",
    "chemistry_idt",
    "chemistry_synthesis",
    "gc_fraction",
    "no_homopolymer",
    "no_secondary_structure",
    "times_mapped",
    "repeat_risk_class",
    "repeat_splice_eval_status",
    "repeat_max_abs_delta",
    "repeat_hit_count_exact",
    "repeat_hit_count_same_transcript",
    "repeat_hit_count_same_gene",
    "repeat_hit_loci",
    "repeat_hit_transcripts",
    "repeat_hit_exons",
    "repeat_high_risk_sites",
    "repeat_risk_reason",
    "overlap_feature",
    "overlap_percent",
    "primary_label",
    "primary_direction",
    "selected_site_kind",
    "selected_site_chrom",
    "selected_site_position",
    "selected_site_strand",
    "selected_present_in_transcripts",
    "selected_absent_in_transcripts",
    "selected_exon_indices",
    "selected_exon_index_pairs",
    "selected_transcript_exon_labels",
    "primary_delta_deletion",
    "primary_delta_replacement",
    "primary_threshold_pass",
    "bundle_labels",
    "safeguards_status",
    "safeguards_labels",
    "safeguards_failed_labels",
    "safeguards_pass_count",
    "safeguards_fail_count",
    "safeguards_deletion_values",
    "safeguards_replacement_values",
    "safeguards_thresholds",
    "delta_labels",
    "delta_deletion_values",
    "delta_replacement_values",
    "delta_peak_deletion",
    "delta_peak_replacement",
    "off_target_genes",
    "off_target_gene_ids",
    "off_target_transcript_ids",
    "off_target_exact_count",
    "off_target_1mm_count",
    "off_target_2mm_count",
    "off_target_3mm_count",
    "off_target_total_upto_mismatch_count",
    "off_target_mismatch_budget",
    "off_target_weighted_risk_score",
    "off_target_genes_by_mismatch",
    "off_target_gene_ids_by_mismatch",
    "off_target_expression_sum",
    "off_target_expression_ratio",
    "off_target_expression_sum_0mm",
    "off_target_expression_sum_1mm",
    "off_target_expression_sum_2mm",
    "off_target_expression_sum_3mm",
    "off_target_expression_weighted_risk",
    "off_target_expression_top_tissue",
    "tile_score",
    "phastcons",
    "phylop",
    "target_gene_expression",
    "secondary_hit",
]
ASO_EXCEL_SHEETS: List[Tuple[str, List[str]]] = [
    (
        "Core",
        [
            "chrom",
            "start",
            "start_bp",
            "end",
            "end_bp",
            "strand",
            "sequence",
            "overlap_feature",
            "overlap_percent",
            "name",
            "orig_id",
        ],
    ),
    (
        "Chemistry",
        [
            "idt",
            "synthesis",
            "chemistry_idt",
            "chemistry_synthesis",
        ],
    ),
    (
        "Quality",
        [
            "score",
            "gc",
            "gc_fraction",
            "no_homopolymer",
            "no_secondary_structure",
            "rnafold_mfe",
            "rnafold_structure_dot_bracket",
            "times_mapped",
            "phastcon",
            "phylop",
            "overflow",
        ],
    ),
    (
        "Routing",
        [
            "primary_label",
            "primary_direction",
            "primary_delta_deletion",
            "primary_delta_replacement",
            "primary_threshold_pass",
            "bundle_labels",
            "delta_labels",
            "delta_deletion_values",
            "delta_replacement_values",
            "delta_peak_deletion",
            "delta_peak_replacement",
        ],
    ),
    (
        "Safeguards",
        [
            "safeguards_status",
            "safeguards_labels",
            "safeguards_failed_labels",
            "safeguards_pass_count",
            "safeguards_fail_count",
            "safeguards_deletion_values",
            "safeguards_replacement_values",
            "safeguards_thresholds",
        ],
    ),
    (
        "OffTargets",
        [
            "off_target_genes",
            "off_target_gene_ids",
            "off_target_transcript_ids",
            "secondary_hit",
            "mapped_to",
            "off_target_exact_count",
            "off_target_1mm_count",
            "off_target_2mm_count",
            "off_target_3mm_count",
            "off_target_total_upto_mismatch_count",
            "off_target_mismatch_budget",
            "off_target_weighted_risk_score",
            "off_target_genes_by_mismatch",
            "off_target_gene_ids_by_mismatch",
            "off_target_expression_sum",
            "off_target_expression_ratio",
            "off_target_expression_sum_0mm",
            "off_target_expression_sum_1mm",
            "off_target_expression_sum_2mm",
            "off_target_expression_sum_3mm",
            "off_target_expression_weighted_risk",
            "off_target_expression_top_tissue",
        ],
    ),
    (
        "RepeatRisk",
        [
            "repeat_risk_class",
            "repeat_splice_eval_status",
            "repeat_max_abs_delta",
            "repeat_hit_count_exact",
            "repeat_hit_count_same_transcript",
            "repeat_hit_count_same_gene",
            "repeat_hit_loci",
            "repeat_hit_transcripts",
            "repeat_hit_exons",
            "repeat_high_risk_sites",
            "repeat_risk_reason",
        ],
    ),
    (
        "Expression",
        [
            "target_gene_expression",
        ],
    ),
]


def _make_run_dir(structured_goal: Optional[Dict[str, Any]]) -> str:
    gene = None
    if isinstance(structured_goal, dict):
        gene = structured_goal.get("gene_symbol") or structured_goal.get("gene_id")
    safe_gene = re.sub(r"[^A-Za-z0-9]+", "_", str(gene or "").strip()).strip("_").upper() or "GOAL"
    run_id = f"goal_{int(time.time())}_{safe_gene}"
    from aso_agents.paths import runs_root
    run_dir = str(runs_root() / run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _write_steric_bed(rows: List[List[Any]], run_dir: str) -> Optional[str]:
    if not rows:
        return None
    bed_path = canonical_run_path(run_dir, "steric_regions.bed")
    try:
        ensure_run_parent(bed_path)
        with open(bed_path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write("\t".join(map(str, row)) + "\n")
        print(f"[info] Steric BED written to {bed_path}")
        return bed_path
    except Exception as exc:
        print(f"[warn] Failed to write steric BED: {exc}")
        return None


def _persist_outputs(
    run_dir: str,
    user_request: str,
    final_payload: Dict[str, Any],
    qa_history: List[Dict[str, str]],
) -> None:
    def _normalize_embedded_goal(container: Any, key: str = "structured_goal") -> None:
        if not isinstance(container, dict):
            return
        embedded = container.get(key)
        if not isinstance(embedded, dict) or not embedded:
            return
        try:
            normalized_goal = apply_parameter_constraints_to_goal(deepcopy(embedded), user_request)
            goal_intake._normalize_requested_accessibility_provenance(normalized_goal, user_request)
            constraint_rules._normalize_region_constraints_in_goal(normalized_goal)
            from aso_agents.curated_exon_nomenclature import annotate_goal_exon_nomenclature
            annotate_goal_exon_nomenclature(normalized_goal)
            container[key] = normalized_goal
        except Exception:
            pass

    def _normalize_envelope(envelope: Any) -> None:
        if not isinstance(envelope, dict):
            return
        _normalize_embedded_goal(envelope)
        default_context = envelope.get("default_context")
        if isinstance(default_context, dict):
            _normalize_embedded_goal(default_context)
        task_context = envelope.get("task_context")
        if isinstance(task_context, dict):
            _normalize_embedded_goal(task_context)
        tasks = envelope.get("tasks")
        if isinstance(tasks, list):
            for task in tasks:
                if not isinstance(task, dict):
                    continue
                _normalize_embedded_goal(task)
                context = task.get("context")
                if isinstance(context, dict):
                    _normalize_embedded_goal(context)
        program_rules._normalize_envelope_design_programs(envelope)

    if isinstance(final_payload, dict) and isinstance(final_payload.get("structured_goal"), dict):
        try:
            normalized_goal = apply_parameter_constraints_to_goal(
                deepcopy(final_payload.get("structured_goal") or {}),
                user_request,
            )
            goal_intake._normalize_requested_accessibility_provenance(normalized_goal, user_request)
            constraint_rules._normalize_region_constraints_in_goal(normalized_goal)
            final_payload["structured_goal"] = normalized_goal
        except Exception as exc:
            print(f"[warn] Parameter constraint normalization before persistence failed: {exc}")
    if isinstance(final_payload, dict):
        _normalize_envelope(final_payload.get("request_envelope"))
        structured_goal = final_payload.get("structured_goal") if isinstance(final_payload.get("structured_goal"), dict) else {}
        envelope = final_payload.get("request_envelope") if isinstance(final_payload.get("request_envelope"), dict) else {}
        task_goal: Dict[str, Any] = {}
        tasks = envelope.get("tasks") if isinstance(envelope.get("tasks"), list) else []
        if len(tasks) == 1 and isinstance(tasks[0], dict):
            task_context = tasks[0].get("context") if isinstance(tasks[0].get("context"), dict) else {}
            if isinstance(task_context.get("structured_goal"), dict):
                task_goal = task_context.get("structured_goal") or {}
        if isinstance(structured_goal, dict) and task_goal:
            promoted = False
            for field in (
                "region_constraints",
                "aso_overlap_requirement",
                "minimum_overlap_bp",
                "target_region",
                "intent",
            ):
                if structured_goal.get(field) in (None, "", [], {}) and task_goal.get(field) not in (None, "", [], {}):
                    structured_goal[field] = deepcopy(task_goal.get(field))
                    promoted = True
            if promoted:
                try:
                    normalized_goal = apply_parameter_constraints_to_goal(structured_goal, user_request)
                    constraint_rules._normalize_region_constraints_in_goal(normalized_goal)
                    final_payload["structured_goal"] = normalized_goal
                except Exception:
                    final_payload["structured_goal"] = structured_goal

    if isinstance(final_payload.get('structured_goal'), dict):
        from aso_agents.curated_exon_nomenclature import annotate_goal_exon_nomenclature
        annotate_goal_exon_nomenclature(final_payload['structured_goal'])

    request_path = str(canonical_run_path(run_dir, "request.txt"))
    with open(request_path, "w", encoding="utf-8") as handle:
        handle.write(user_request.strip() + "\n")

    artifact = {
        "request": user_request,
        "final_payload": final_payload,
        "qa_history": qa_history,
    }
    artifact_path = canonical_run_path(run_dir, "goal_intake.json")
    ensure_run_parent(artifact_path)
    with open(artifact_path, "w", encoding="utf-8") as handle:
        json.dump(artifact, handle, ensure_ascii=False, indent=2)

    structured_goal = final_payload.get("structured_goal") if isinstance(final_payload, dict) else None
    if isinstance(structured_goal, dict):
        structured_path = canonical_run_path(run_dir, "structured_goal.json")
        ensure_run_parent(structured_path)
        with open(structured_path, "w", encoding="utf-8") as handle:
            json.dump(structured_goal, handle, ensure_ascii=False, indent=2)
    write_layout_manifest(run_dir)


def _auto_export_genbank(run_dir: str) -> Optional[Path]:
    run_path = Path(run_dir)
    structured_path = services.resolve_run_path(run_path, "structured_goal.json")
    summary_path = services.resolve_run_path(run_path, "strategy_router_summary.json")
    generated_path = services.resolve_run_path(run_path, "generated_aso_set.json")

    if not structured_path.exists():
        return None
    if not summary_path.exists() and not generated_path.exists():
        print("[info] Skipping GenBank export; neither routed nor generated ASO candidates were found.")
        return None
    if not _export_asos_to_genbank:
        detail = ""
        if _GENBANK_EXPORT_IMPORT_ERROR is not None:
            detail = f": {type(_GENBANK_EXPORT_IMPORT_ERROR).__name__}: {_GENBANK_EXPORT_IMPORT_ERROR}"
        print(f"[warn] GenBank export skipped; exporter import failed{detail}")
        return None

    output_path = canonical_run_path(run_path, "snapgene", "aso_export.gb")
    try:
        result = _export_asos_to_genbank(run_path, output_path)
    except FileNotFoundError as exc:
        print(f"[warn] GenBank export skipped: {exc}")
        return None
    except Exception as exc:
        print(f"[warn] GenBank export failed: {exc}")
        return None

    print(f"[info] GenBank export saved to {result}")
    return result


def _extract_requested_binding_limit(structured_goal: Optional[Dict[str, Any]]) -> Optional[int]:
    """Return user-requested max binding sites from the structured goal, if present."""
    if not isinstance(structured_goal, dict):
        return None

    candidates: List[Any] = []
    parameter_constraints = structured_goal.get("parameter_constraints")
    if isinstance(parameter_constraints, dict):
        candidates.append(parameter_constraints.get("max_binding_sites"))
        binding_meta = parameter_constraints.get("binding_sites")
        if isinstance(binding_meta, dict):
            candidates.append(binding_meta.get("max"))
    constraints = structured_goal.get("constraints")
    if isinstance(constraints, dict):
        candidates.append(constraints.get("max_binding_sites"))
        binding_meta = constraints.get("binding_sites")
        if isinstance(binding_meta, dict):
            candidates.append(binding_meta.get("max"))

    for candidate in candidates:
        limit = _word_to_int(candidate)
        if limit is not None:
            return limit
    return None


def _extract_requested_gc_bounds(structured_goal: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    """Return explicit user-requested GC fraction bounds from structured_goal if present."""
    if not isinstance(structured_goal, dict):
        return None, None

    min_gc: Optional[float] = None
    max_gc: Optional[float] = None

    def _update_bounds(raw_min: Any, raw_max: Any) -> None:
        nonlocal min_gc, max_gc
        parsed_min = _coerce_fraction(raw_min)
        parsed_max = _coerce_fraction(raw_max)
        if parsed_min is not None:
            min_gc = parsed_min if min_gc is None else max(min_gc, parsed_min)
        if parsed_max is not None:
            max_gc = parsed_max if max_gc is None else min(max_gc, parsed_max)

    def _ingest(container: Any) -> None:
        if not isinstance(container, dict):
            return
        _update_bounds(container.get("gc_min"), container.get("gc_max"))
        gc_content = container.get("gc_content")
        if isinstance(gc_content, dict):
            _update_bounds(
                gc_content.get("min"),
                gc_content.get("max"),
            )

    _ingest(structured_goal.get("parameter_constraints"))
    _ingest(structured_goal.get("constraints"))

    if min_gc is not None and max_gc is not None and min_gc > max_gc:
        min_gc, max_gc = max_gc, min_gc

    return min_gc, max_gc


def _run_splice_strategy_routing(
    structured_goal: Optional[Dict[str, Any]],
    run_dir: str,
    *,
    max_steps: int = 12,
    log_tool_calls: bool = False,
    debug_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return None

    strategy = structured_goal.get("splice_strategy_analysis")
    if not (isinstance(strategy, dict) and strategy.get("analysis")):
        return None

    tiling_results = structured_goal.get("tiling_results")
    scored_path = None
    if isinstance(tiling_results, dict):
        scored_path = tiling_results.get("scored_tiles_path") or tiling_results.get("scored_tiles")
    if not scored_path:
        return None
    if not os.path.exists(scored_path):
        return {
            "error": "scored_tiles_missing",
            "scored_tiles_path": scored_path,
        }

    output_dir = str(canonical_run_path(run_dir, "strategy_routes"))
    try:
        os.makedirs(output_dir, exist_ok=True)
    except Exception as exc:
        return {
            "error": f"output_dir_creation_failed: {exc}",
            "output_dir": output_dir,
            "scored_tiles_path": scored_path,
        }

    _ = (max_steps, log_tool_calls)

    min_count = max(
        1,
        (
            _coerce_positive_int(structured_goal.get("routing_min_count"))
            or _coerce_positive_int(structured_goal.get("min_asos_per_site"))
            or _coerce_positive_int(structured_goal.get("min_asos_per_route"))
            or 5
        ),
    )

    splice_plan = structured_goal.get("splice_site_plan")
    if not isinstance(splice_plan, list) or not splice_plan:
        return None

    from aso_agents.preservation import (partition_primary_routes, preservation_conflict_message,
                                         required_routing_safeguards)
    protected_sites, protected_labels = site_mapping._routing_preservation_context(structured_goal, splice_plan)
    targets, excluded_preservation_routes = partition_primary_routes(
        splice_plan, protected_sites, label_for=site_mapping._canonical_site_label,
        direction_for=lambda site: str(site.get("delta_direction") or "").strip().lower(),
    )
    safeguard_candidates = structured_goal.get("safeguard_candidates")
    from aso_agents.safeguard_coverage import MeasurementCoverage
    coverage = MeasurementCoverage.from_table(scored_path)
    safeguard_candidates_by_target = site_mapping._build_safeguard_candidates_by_target(
        splice_plan,
        safeguard_candidates if isinstance(safeguard_candidates, list) else [],
        structured_goal=structured_goal,
        measured_site_labels=coverage.labels,
        measurement_coverage=coverage,
        review_primary_labels={site_mapping._canonical_site_label(target) for target in targets},
    )

    requested_binding_limit = _extract_requested_binding_limit(structured_goal)
    requested_gc_min, requested_gc_max = _extract_requested_gc_bounds(structured_goal)

    debug_paths: Dict[str, str] = {}
    if debug_dir:
        try:
            os.makedirs(debug_dir, exist_ok=True)
        except Exception:
            debug_dir = None

    steps: List[Dict[str, Any]] = []
    rank = 1
    for target in targets:
        primary_label = site_mapping._canonical_site_label(target)
        primary_direction = str(target.get("delta_direction") or "").strip().lower()

        safeguards = site_mapping._default_safeguards_from_candidates(
            safeguard_candidates_by_target.get(primary_label, []),
            default_max_abs_delta=DEFAULT_GUARD_TOLERANCE,
        )
        safeguards = required_routing_safeguards(safeguards, protected_labels)
        safeguards_json = json.dumps(safeguards, ensure_ascii=False)
        primary_targets_json = json.dumps(
            [{"label": primary_label, "direction": primary_direction}],
            ensure_ascii=False,
        )

        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", primary_label).strip("._") or f"target_{rank:02d}"
        output_path = os.path.join(output_dir, f"rank{rank:02d}_{safe_label}.route.json")

        args: Dict[str, Any] = {
            "json_path": scored_path,
            "primary_label": primary_label,
            "primary_direction": primary_direction,
            "primary_labels_json": primary_targets_json,
            "safeguards_json": safeguards_json,
            "start_threshold": 0.6,
            "min_threshold": 0.01,
            "step": 0.04,
            "min_count": min_count,
            "default_max_abs_delta": DEFAULT_GUARD_TOLERANCE,
            "output_path": output_path,
        }
        if requested_binding_limit is not None:
            args["max_binding_sites"] = int(requested_binding_limit)
        if requested_gc_min is not None:
            args["min_gc"] = float(requested_gc_min)
        if requested_gc_max is not None:
            args["max_gc"] = float(requested_gc_max)

        safeguard_summaries: List[str] = []
        for guard in safeguards:
            if not isinstance(guard, dict):
                continue
            label = str(guard.get("label") or "").strip()
            if not label:
                continue
            clause = "context safeguard"
            max_abs = guard.get("max_abs_delta")
            max_inc = guard.get("max_increase")
            max_dec = guard.get("max_decrease")
            if max_abs is not None:
                clause = f"keep within +/-{float(max_abs):g}"
            elif max_inc is not None:
                clause = f"limit increase to {float(max_inc):g}"
            elif max_dec is not None:
                clause = f"limit decrease to {float(max_dec):g}"
            note = str(guard.get("note") or "").strip()
            summary_text = f"{label}: {clause}"
            if note:
                summary_text = f"{summary_text} ({note})"
            safeguard_summaries.append(summary_text)

        site_kind = str(target.get("site") or "").strip().lower()
        primary_effect = f"{primary_direction} {site_kind} usage" if site_kind in {"acceptor", "donor"} else f"{primary_direction} splice usage"

        goal_meta = {
            "rank": rank,
            "goal_label": f"{primary_direction} {primary_label}",
            "primary_effect": primary_effect,
            "primary_targets": [primary_label],
            "off_target_safeguards": safeguard_summaries,
            "notes": "deterministic routing target",
        }

        steps.append(
            {
                "tool": "auto_threshold_constrained_site_metrics",
                "args": args,
                "goal": goal_meta,
            }
        )
        rank += 1

    from aso_agents.route_audit import write_route_audit
    route_audits = write_route_audit(scored_path, excluded_preservation_routes, output_dir)
    if not steps:
        return {
            "error": "router_no_directional_targets",
            "output_dir": output_dir,
            "scored_tiles_path": scored_path,
            **({"message": preservation_conflict_message(len(excluded_preservation_routes))}
               if excluded_preservation_routes else {}),
            "excluded_preservation_routes": excluded_preservation_routes,
            "route_audits": route_audits,
        }

    planner_plan: Dict[str, Any] = {
        "safeguard_selection_audit": structured_goal.get("safeguard_selection_audit"),
        "excluded_preservation_routes": excluded_preservation_routes,
        "route_audits": route_audits,
        "plan_summary": "Deterministic routing plan generated from splice_site_plan.",
        "steps": steps,
        "notes": "LLM planner removed; deterministic auto-threshold routing only.",
    }

    if debug_dir:
        deterministic_plan_path = os.path.join(debug_dir, "deterministic_plan.json")
        with open(deterministic_plan_path, "w", encoding="utf-8") as handle:
            json.dump(planner_plan, handle, ensure_ascii=False, indent=2)
        debug_paths["deterministic_plan_path"] = deterministic_plan_path

        executor_plan_path = os.path.join(debug_dir, "executor_plan.json")
        with open(executor_plan_path, "w", encoding="utf-8") as handle:
            json.dump(planner_plan.get("steps"), handle, ensure_ascii=False, indent=2)
        debug_paths["executor_plan_path"] = executor_plan_path

    label_aliases = reference_choice._build_strategy_label_aliases(structured_goal)
    executor_summary = execute_router_plan(
        planner_plan,
        scored_tiles_path=scored_path,
        output_dir=output_dir,
        label_aliases=label_aliases,
        debug_dir=debug_dir,
    )

    if executor_summary.get("error"):
        executor_summary.setdefault("output_dir", output_dir)
        executor_summary.setdefault("scored_tiles_path", scored_path)
        executor_summary.setdefault("planner_plan", planner_plan)
        if debug_dir:
            executor_summary.setdefault("debug_paths", debug_paths)
        return executor_summary

    summary = executor_summary
    if debug_dir:
        summary.setdefault("debug_paths", {})
        summary["debug_paths"].update(debug_paths)

    goals = summary.get("goals")
    if isinstance(goals, list):
        for goal in goals:
            if not isinstance(goal, dict):
                continue
            output_path = goal.get("output_path")
            if not output_path or not isinstance(output_path, str):
                continue
            csv_path, csv_error = _write_strategy_route_csv(output_path)
            if csv_path:
                goal["csv_path"] = csv_path
                excel_path = os.path.splitext(csv_path)[0] + ".xlsx"
                if os.path.exists(excel_path):
                    goal["excel_path"] = excel_path
            if csv_error:
                goal["csv_error"] = csv_error

    summary.setdefault("meta", {})
    summary["meta"]["deterministic_router"] = True
    summary["meta"]["safeguard_selection_audit"] = structured_goal.get("safeguard_selection_audit")
    from aso_agents.safeguard_coverage import shared_review_summary
    summary["meta"].update(shared_review_summary(structured_goal.get("safeguard_selection_audit")))
    if requested_binding_limit is not None:
        summary["meta"]["requested_binding_limit"] = requested_binding_limit
    if requested_gc_min is not None or requested_gc_max is not None:
        summary["meta"]["requested_gc_bounds"] = {
            "min": requested_gc_min,
            "max": requested_gc_max,
        }

    summary.setdefault("output_dir", output_dir)
    summary.setdefault("scored_tiles_path", scored_path)
    summary.setdefault("max_steps", max_steps)
    summary.setdefault("planner_plan", planner_plan)
    return summary


def _write_aso_excel(
    rows: List[Dict[str, Any]],
    output_path: str,
    sheet_groups: Optional[List[Tuple[str, List[str]]]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    from aso_agents.excel_values import write_rows_excel
    return write_rows_excel(rows, output_path, sheet_groups)


def _write_tiles_excel_from_json(json_path: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return None, "tiles_json_not_found"
    except json.JSONDecodeError as exc:
        return None, f"tiles_json_invalid: {exc}"
    except Exception as exc:
        return None, f"tiles_json_read_failed: {exc}"

    rows_raw = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows_raw, list) or not rows_raw:
        return None, "tiles_json_no_rows"

    rows: List[Dict[str, Any]] = []
    if rows_raw and isinstance(rows_raw[0], dict):
        rows = [row for row in rows_raw if isinstance(row, dict)]
    else:
        columns = []
        schema_cols = (payload.get("schema") or {}).get("columns") if isinstance(payload, dict) else None
        if isinstance(schema_cols, dict):
            columns = list(schema_cols.keys())
        if columns:
            for row in rows_raw:
                if isinstance(row, list):
                    rows.append({col: row[idx] if idx < len(row) else "" for idx, col in enumerate(columns)})

    if not rows:
        return None, "tiles_json_unusable_rows"

    output_path = os.path.splitext(json_path)[0] + ".xlsx"
    return _write_aso_excel(rows, output_path, sheet_groups=ASO_EXCEL_SHEETS)


def _write_excel_for_results(result_payload: Optional[Dict[str, Any]]) -> Dict[str, str]:
    outputs: Dict[str, str] = {}
    if not isinstance(result_payload, dict):
        return outputs
    path_candidates = [
        result_payload.get("scored_tiles_path"),
        result_payload.get("uniqueness_scored_path"),
        result_payload.get("json_path"),
    ]
    for path in path_candidates:
        if not isinstance(path, str) or not path:
            continue
        if not os.path.exists(path):
            continue
        excel_path, excel_error = _write_tiles_excel_from_json(path)
        if excel_path:
            outputs[os.path.basename(excel_path)] = excel_path
        if excel_error:
            outputs[f"{os.path.basename(path)}_excel_error"] = excel_error
        if excel_path:
            break
    return outputs


def _write_strategy_route_csv(json_path: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return None, "route_json_not_found"
    except json.JSONDecodeError as exc:
        return None, f"route_json_invalid: {exc}"
    except Exception as exc:
        return None, f"route_json_read_failed: {exc}"

    rows_raw = payload.get("rows")
    rows: List[Dict[str, Any]] = []
    if isinstance(rows_raw, list):
        rows = [row for row in rows_raw if isinstance(row, dict)]

    if not rows:
        return None, "route_rows_empty"

    csv_path = os.path.splitext(json_path)[0] + ".csv"

    from aso_agents.splice_recommendations import RECOMMENDATION_FIELDS, report_recommendation_fields
    fieldnames = [*ROUTER_CSV_DEFAULT_FIELDS, *RECOMMENDATION_FIELDS, "sequence_role", "sequence_direction", "target_binding_sequence", "synthesized_antisense_sequence", "off_target_exact_count_unit"]

    def _to_str(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value)

    def _parse_float_list(raw: Optional[str]) -> List[Optional[float]]:
        if not raw or not isinstance(raw, str):
            return []
        values: List[Optional[float]] = []
        for part in raw.split(","):
            part = part.strip()
            try:
                value = float(part)
                values.append(value if math.isfinite(value) else None)
            except ValueError:
                values.append(None)
        return values

    def _parse_list(raw: Optional[str]) -> List[str]:
        if not raw or not isinstance(raw, str):
            return []
        return [part.strip() for part in raw.split(",") if part.strip()]

    def _join_maybe_list(value: Any) -> str:
        if isinstance(value, list):
            return ";".join(str(item).strip() for item in value if str(item).strip())
        if isinstance(value, dict):
            parts: List[str] = []
            for key, item in value.items():
                key_text = str(key).strip()
                if not key_text:
                    continue
                parts.append(f"{key_text}:{item}")
            return ";".join(parts)
        return _to_str(value)

    records: List[Dict[str, Any]] = []

    for row in rows:
        record: Dict[str, Any] = {key: "" for key in fieldnames}
        for key, value in report_recommendation_fields(row).items():
            record[key] = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, bool)) else _to_str(value)

        # Coordinates & sequence
        record["chrom"] = _to_str(row.get("Chrom"))
        record["start_bp"] = _to_str(row.get("Start"))
        record["end_bp"] = _to_str(row.get("End"))
        record["strand"] = _to_str(row.get("Strand"))
        record["sequence"] = _to_str(row.get("Sequence"))
        record.update(generated_sequence_fields(row))
        record["off_target_exact_count_unit"] = exact_count_unit(row)
        record["chemistry_idt"] = _to_str(row.get("IDT"))
        record["chemistry_synthesis"] = _to_str(row.get("Synthesis"))
        record["gc_fraction"] = _to_str(row.get("GC"))
        record["no_homopolymer"] = _to_str(row.get("No_homopolymer"))
        record["no_secondary_structure"] = _to_str(row.get("No_secondary_structure"))
        record["times_mapped"] = _to_str(row.get("Times_mapped"))
        record["repeat_risk_class"] = _to_str(row.get("repeat_risk_class"))
        record["repeat_splice_eval_status"] = _to_str(row.get("repeat_splice_eval_status"))
        record["repeat_max_abs_delta"] = _to_str(row.get("repeat_max_abs_delta"))
        record["repeat_hit_count_exact"] = _to_str(row.get("repeat_hit_count_exact"))
        record["repeat_hit_count_same_transcript"] = _to_str(row.get("repeat_hit_count_same_transcript"))
        record["repeat_hit_count_same_gene"] = _to_str(row.get("repeat_hit_count_same_gene"))
        record["repeat_hit_loci"] = _to_str(row.get("repeat_hit_loci"))
        record["repeat_hit_transcripts"] = _to_str(row.get("repeat_hit_transcripts"))
        record["repeat_hit_exons"] = _to_str(row.get("repeat_hit_exons"))
        record["repeat_high_risk_sites"] = _to_str(row.get("repeat_high_risk_sites"))
        record["repeat_risk_reason"] = _to_str(row.get("repeat_risk_reason"))
        record["overlap_feature"] = _to_str(row.get("Overlap_feature") or row.get("overlap_feature"))
        record["overlap_percent"] = _to_str(
            row.get("Overlap_percent") if row.get("Overlap_percent") is not None else row.get("overlap_percent")
        )

        # Primary effect
        primary_targets = row.get("primary_targets") or []
        if isinstance(primary_targets, list):
            bundle_labels = [str(item.get("label")).strip() for item in primary_targets if isinstance(item, dict) and item.get("label")]
            passes = [
                bool(item.get("passes_threshold"))
                for item in primary_targets
                if isinstance(item, dict) and "passes_threshold" in item
            ]
            record["bundle_labels"] = ";".join(bundle_labels)
            if passes:
                record["primary_threshold_pass"] = "true" if all(passes) else "false"
        record["primary_label"] = _to_str(row.get("selected_label"))
        record["primary_direction"] = _to_str(row.get("selected_direction"))
        record["selected_site_kind"] = _to_str(row.get("selected_site_kind"))
        record["selected_site_chrom"] = _to_str(row.get("selected_site_chrom"))
        record["selected_site_position"] = _to_str(row.get("selected_site_position"))
        record["selected_site_strand"] = _to_str(row.get("selected_site_strand"))
        record["selected_present_in_transcripts"] = _join_maybe_list(row.get("selected_present_in_transcripts"))
        record["selected_absent_in_transcripts"] = _join_maybe_list(row.get("selected_absent_in_transcripts"))
        record["selected_exon_indices"] = _join_maybe_list(row.get("selected_exon_indices"))
        record["selected_exon_index_pairs"] = _join_maybe_list(row.get("selected_exon_index_pairs"))
        record["selected_transcript_exon_labels"] = _join_maybe_list(row.get("selected_transcript_exon_labels"))
        record["primary_delta_deletion"] = _to_str(row.get("selected_delta_deletion"))
        record["primary_delta_replacement"] = _to_str(row.get("selected_delta_replacement"))
        if record["primary_threshold_pass"] == "":
            threshold_flag = row.get("primary_targets")
            if isinstance(threshold_flag, list) and threshold_flag:
                all_pass = all(bool(item.get("passes_threshold")) for item in threshold_flag if isinstance(item, dict))
                record["primary_threshold_pass"] = "true" if all_pass else "false"

        # Safeguards
        safeguard_report = row.get("safeguard_report") or []
        failed_labels: List[str] = []
        all_labels: List[str] = []
        deletion_values: List[str] = []
        replacement_values: List[str] = []
        thresholds: List[str] = []
        pass_count = 0
        fail_count = 0
        unknown_count = 0
        observation_count = 0
        if isinstance(safeguard_report, list):
            for guard in safeguard_report:
                if not isinstance(guard, dict):
                    continue
                label = guard.get("label", "")
                if label:
                    all_labels.append(str(label))
                # Extract values (deletion, replacement)
                values = guard.get("values") or []
                if "delta_deletion" in guard or "delta_replacement" in guard:
                    deletion_values.append(_to_str(guard.get("delta_deletion")))
                    replacement_values.append(_to_str(guard.get("delta_replacement")))
                elif isinstance(values, list) and len(values) >= 2:
                    deletion_values.append(_to_str(values[0]))
                    replacement_values.append(_to_str(values[1]))
                elif isinstance(values, list) and len(values) == 1:
                    deletion_values.append(_to_str(values[0]))
                    replacement_values.append("")
                else:
                    deletion_values.append("")
                    replacement_values.append("")
                # Extract thresholds
                max_abs = guard.get("max_abs_delta")
                max_inc = guard.get("max_increase")
                max_dec = guard.get("max_decrease")
                threshold_parts = []
                if max_abs is not None:
                    threshold_parts.append(f"abs={max_abs}")
                if max_inc is not None:
                    threshold_parts.append(f"inc={max_inc}")
                if max_dec is not None:
                    threshold_parts.append(f"dec={max_dec}")
                thresholds.append("observe" if guard.get("policy") == "observe" else ",".join(threshold_parts))
                # Count pass/fail
                if guard.get("policy") == "observe":
                    observation_count += 1
                elif guard.get("passes") is True:
                    pass_count += 1
                elif guard.get("passes") is False:
                    fail_count += 1
                    if label:
                        failed_labels.append(str(label))
                else:
                    unknown_count += 1
        safepass = row.get("safeguards_passed")
        if not safeguard_report and not payload.get("safeguards"):
            record["safeguards_status"] = "not_configured"
        elif not safeguard_report:
            record["safeguards_status"] = "not_evaluated"
        elif observation_count == len(safeguard_report):
            record["safeguards_status"] = "monitoring_only"
        elif safepass is False or fail_count > 0:
            record["safeguards_status"] = "fail"
        elif unknown_count:
            record["safeguards_status"] = "not_evaluated"
        elif safepass is True and fail_count == 0:
            record["safeguards_status"] = "pass"
        elif safeguard_report:
            record["safeguards_status"] = "pass" if fail_count == 0 else "fail"
        else:
            record["safeguards_status"] = ""
        record["safeguards_labels"] = ";".join(all_labels)
        record["safeguards_failed_labels"] = ";".join(failed_labels)
        record["safeguards_pass_count"] = _to_str(pass_count if safeguard_report else row.get("safeguards_pass_count"))
        record["safeguards_fail_count"] = _to_str(fail_count if safeguard_report else row.get("safeguards_fail_count"))
        record["safeguards_deletion_values"] = ";".join(deletion_values)
        record["safeguards_replacement_values"] = ";".join(replacement_values)
        record["safeguards_thresholds"] = ";".join(thresholds)

        # Delta snapshot
        delta_labels = _parse_list(row.get("delta_names"))
        delta_del_values = _parse_float_list(row.get("delta_deletion"))
        delta_rep_values = _parse_float_list(row.get("delta_replacement"))
        record["delta_labels"] = ";".join(delta_labels)
        record["delta_deletion_values"] = ";".join(_to_str(val) for val in delta_del_values)
        record["delta_replacement_values"] = ";".join(_to_str(val) for val in delta_rep_values)
        observed_del = [value for value in delta_del_values if value is not None]
        observed_rep = [value for value in delta_rep_values if value is not None]
        if observed_del:
            peak_del = max(observed_del, key=lambda val: abs(val))
            record["delta_peak_deletion"] = _to_str(peak_del)
        if observed_rep:
            peak_rep = max(observed_rep, key=lambda val: abs(val))
            record["delta_peak_replacement"] = _to_str(peak_rep)

        # Off-target summary
        record["off_target_genes"] = _to_str(row.get("Off_target_genes")).replace(",", ";")
        record["off_target_gene_ids"] = _to_str(row.get("Off_target_gene_ids")).replace(",", ";")
        record["off_target_exact_count"] = _to_str(row.get("Off_target_exact_count"))
        record["off_target_1mm_count"] = _to_str(row.get("Off_target_1mm_count"))
        record["off_target_2mm_count"] = _to_str(row.get("Off_target_2mm_count"))
        record["off_target_3mm_count"] = _to_str(row.get("Off_target_3mm_count"))
        record["off_target_total_upto_mismatch_count"] = _to_str(row.get("Off_target_total_upto_mismatch_count"))
        record["off_target_mismatch_budget"] = _to_str(row.get("Off_target_mismatch_budget"))
        record["off_target_weighted_risk_score"] = _to_str(row.get("Off_target_weighted_risk_score"))
        record["off_target_genes_by_mismatch"] = _join_maybe_list(row.get("Off_target_genes_by_mismatch"))
        record["off_target_gene_ids_by_mismatch"] = _join_maybe_list(row.get("Off_target_gene_ids_by_mismatch"))
        record["off_target_expression_sum"] = _to_str(row.get("Off_target_expression_sum"))
        record["off_target_expression_ratio"] = _to_str(row.get("Off_target_expression_ratio"))
        record["off_target_expression_sum_0mm"] = _to_str(row.get("Off_target_expression_sum_0mm"))
        record["off_target_expression_sum_1mm"] = _to_str(row.get("Off_target_expression_sum_1mm"))
        record["off_target_expression_sum_2mm"] = _to_str(row.get("Off_target_expression_sum_2mm"))
        record["off_target_expression_sum_3mm"] = _to_str(row.get("Off_target_expression_sum_3mm"))
        record["off_target_expression_weighted_risk"] = _to_str(row.get("Off_target_expression_weighted_risk"))
        top_tissue = ""
        details = row.get("off_target_expression_details") or row.get("Off_target_expression_details")
        if isinstance(details, list):
            chosen = None
            for item in details:
                if not isinstance(item, dict):
                    continue
                if item.get("sum") is not None:
                    chosen = item
                    break
            if not chosen and details:
                chosen = next((item for item in details if isinstance(item, dict)), None)
            if isinstance(chosen, dict):
                dataset_id = chosen.get("dataset_id") or chosen.get("tissue_id")
                dataset_title = chosen.get("dataset_title") or chosen.get("tissue_label")
                if dataset_id and dataset_title:
                    top_tissue = f"{dataset_id} ({dataset_title})"
                elif dataset_id:
                    top_tissue = str(dataset_id)
                elif dataset_title:
                    top_tissue = str(dataset_title)
        record["off_target_expression_top_tissue"] = top_tissue

        # Scoring / assays
        record["tile_score"] = _to_str(row.get("Score"))
        record["phastcons"] = _to_str(row.get("Phastcon"))
        record["phylop"] = _to_str(row.get("PhyloP"))
        record["target_gene_expression"] = _to_str(row.get("Target_gene_expression"))
        record["secondary_hit"] = _to_str(row.get("Secondary_hit"))

        records.append(record)

    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    except Exception as exc:
        return None, f"route_csv_write_failed: {exc}"

    excel_path, excel_error = _write_aso_excel(records, os.path.splitext(csv_path)[0] + ".xlsx")
    if excel_error:
        print(f"[warn] Route Excel export failed: {excel_error}")
    elif excel_path:
        print(f"[info] Route Excel saved to {excel_path}")

    return csv_path, None
