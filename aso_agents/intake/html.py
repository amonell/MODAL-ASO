"""Assemble the HTML report from saved tables and evidence."""

import csv
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import programs as program_rules, services
from .normalization import (
    _load_json_path, _normalize_safeguards, _normalize_strand, _parse_site_label, _safe_float, _safe_int,
)
from aso_agents.goal_values import parse_bool as _parse_bool
from aso_agents.html_report import build_goal_intake_html_payload, render_goal_intake_html
from aso_agents.report_explainer import (
    build_report_explainer_context, normalize_report_explainer, report_explainer_is_valid,
)
from aso_agents.reporting_contracts import exact_count_unit, generated_sequence_fields
from aso_agents.run_layout import canonical_run_path
from aso_agents.splice_recommendations import recommendation_sort_key, report_recommendation_fields


def _compute_mean_splice_delta(aso: Dict[str, Any]) -> Optional[float]:
    """Compute mean of delta_deletion and delta_replacement for an ASO.

    Returns None if neither value is available. Returns the single value
    if only one is available. Returns the mean if both are available.
    """
    del_val = aso.get("selected_delta_deletion")
    rep_val = aso.get("selected_delta_replacement")

    # Try to parse as floats
    del_float: Optional[float] = None
    rep_float: Optional[float] = None

    if del_val is not None:
        if isinstance(del_val, (int, float)):
            del_float = float(del_val)
        elif isinstance(del_val, str):
            try:
                del_float = float(del_val)
            except (ValueError, TypeError):
                pass

    if rep_val is not None:
        if isinstance(rep_val, (int, float)):
            rep_float = float(rep_val)
        elif isinstance(rep_val, str):
            try:
                rep_float = float(rep_val)
            except (ValueError, TypeError):
                pass

    if del_float is not None and not math.isfinite(del_float):
        del_float = None
    if rep_float is not None and not math.isfinite(rep_float):
        rep_float = None
    if del_float is None and rep_float is None:
        return None
    if del_float is None:
        return rep_float
    if rep_float is None:
        return del_float
    return (del_float + rep_float) / 2


def _route_goal_primary_labels(goal: Dict[str, Any]) -> List[str]:
    labels: List[str] = []
    primary_targets = goal.get("primary_targets") if isinstance(goal, dict) else None
    if not isinstance(primary_targets, list):
        return labels
    for item in primary_targets:
        if isinstance(item, str):
            label = item.strip()
        elif isinstance(item, dict):
            label = str(item.get("label") or item.get("site_label") or "").strip()
        else:
            label = ""
        if label and label not in labels:
            labels.append(label)
    return labels


def _compact_route_goal_for_html(goal: Any) -> Optional[Dict[str, Any]]:
    from aso_agents.route_attribution import decision_label
    from aso_agents.route_measurements import route_report_fields
    if not isinstance(goal, dict):
        return None
    compact = route_report_fields(goal, include_details=False)
    if decision_label(goal):
        compact["decision_label"] = decision_label(goal)
    primary_labels = _route_goal_primary_labels(goal)
    if primary_labels:
        compact["primary_targets"] = primary_labels
    count_value = _safe_int(goal.get("count"))
    if count_value is not None:
        compact["status"] = "no_candidates_found" if count_value <= 0 else "candidates_found"
        if count_value <= 0 and not compact.get("warning"):
            compact["warning"] = "No ASO candidates met the routing threshold for this route."
    return compact


def _compact_strategy_routing_for_html(strategy_routing: Any) -> Dict[str, Any]:
    from aso_agents.route_attribution import COUNT_FIELDS
    if not isinstance(strategy_routing, dict):
        return {}
    compact: Dict[str, Any] = {}
    from aso_agents.ranking_contracts import scoped_strategy_routing_plan
    planner_plan = scoped_strategy_routing_plan(strategy_routing.get("planner_plan"))
    if isinstance(planner_plan, dict):
        compact_plan = {
            key: planner_plan.get(key)
            for key in ("plan_summary", "job_count", "goal_count", "max_steps")
            if planner_plan.get(key) not in (None, "", [], {})
        }
        ranking = planner_plan.get("ranking")
        if isinstance(ranking, dict):
            compact_ranking = {
                key: ranking.get(key)
                for key in ("mode", "model", "summary", "candidate_count", "scope", "job_rankings", *COUNT_FIELDS)
                if ranking.get(key) not in (None, "", [], {})
            }
            if compact_ranking:
                compact_plan["ranking"] = compact_ranking
        if compact_plan:
            compact["planner_plan"] = compact_plan
    goals = strategy_routing.get("goals")
    if isinstance(goals, list):
        compact_goals = [
            goal_payload
            for goal_payload in (_compact_route_goal_for_html(goal) for goal in goals[:120])
            if isinstance(goal_payload, dict)
        ]
        if compact_goals:
            compact["goals"] = compact_goals
            compact["goal_count"] = len(compact_goals)
    output_dir = str(strategy_routing.get("output_dir") or "").strip()
    if output_dir:
        compact["output_dir"] = output_dir
    meta = strategy_routing.get("meta")
    if isinstance(meta, dict):
        compact_meta = {
            key: meta.get(key)
            for key in ("llm_ranked_routes", "ranking_model", "job_count", "ranking_mode", *COUNT_FIELDS)
            if meta.get(key) not in (None, "", [], {})
        }
        if compact_meta:
            compact["meta"] = compact_meta
    return compact


def _reported_candidate_intervals(
    row: Dict[str, Any], *, output_space: str,
) -> List[Tuple[str, int, int]]:
    """Keep recorded alignment blocks and original source-reference labels."""
    import run_goal_intake as intake_api
    if output_space == "cdna":
        reference = row.get("Chrom") if row.get("Chrom") is not None else row.get("chrom")
        reference = str(reference or "").strip()
        if not reference:
            return []
        # The overlap engine normalizes chromosome aliases. A report must not
        # turn a transcript/sequence identifier into an invented chromosome.
        return [(reference, start, end) for _, start, end in
                intake_api._tile_row_overlap_intervals(row, output_space="cdna")]
    segments = row.get("Genomic_segments")
    if isinstance(segments, list):
        segments = json.dumps(segments)
    if segments:
        recorded = intake_api._tile_row_overlap_intervals(
            {"Genomic_segments": segments}, output_space="genomic")
        if recorded:
            # Do not fill introns with a separately recorded bounding span.
            return recorded
    return intake_api._tile_row_overlap_intervals(row, output_space="genomic")


def _collect_route_data(run_dir: str) -> Dict[str, Dict[str, Any]]:
    route_paths: List[Path] = []
    seen_paths: Set[str] = set()

    def _add_route_path(path: Path) -> None:
        key = str(path.expanduser())
        if key in seen_paths or not path.exists() or not path.is_file():
            return
        seen_paths.add(key)
        route_paths.append(path)

    top_routes_dir = services.resolve_run_path(run_dir, "strategy_routes")
    if top_routes_dir.exists():
        for route_path in sorted(top_routes_dir.glob("*.route.json")):
            _add_route_path(route_path)

    steric_jobs_dir = services.resolve_run_path(run_dir, "steric_jobs")
    if steric_jobs_dir.exists():
        for job_dir in sorted(steric_jobs_dir.iterdir()):
            if not job_dir.is_dir():
                continue
            for route_path in sorted((job_dir / "strategy_routes").glob("*.route.json")):
                _add_route_path(route_path)

    summary_path = services.resolve_run_path(run_dir, "strategy_router_summary.json")
    summary_payload = _load_json_path(summary_path) if summary_path.exists() else None
    route_goal_details: Dict[str, Dict[str, Any]] = {}
    if isinstance(summary_payload, dict):
        for goal in summary_payload.get("goals") or []:
            if not isinstance(goal, dict):
                continue
            output_path = str(goal.get("output_path") or "").strip()
            if output_path:
                _add_route_path(Path(output_path))
            compact_goal = _compact_route_goal_for_html(goal)
            if not isinstance(compact_goal, dict):
                continue
            rank_value = _safe_int(compact_goal.get("rank"))
            for label in _route_goal_primary_labels(goal):
                existing = route_goal_details.get(label)
                existing_rank = _safe_int(existing.get("route_rank")) if isinstance(existing, dict) else None
                if existing_rank is not None and rank_value is not None and existing_rank <= rank_value:
                    continue
                route_goal_details[label] = {
                    "route_rank": rank_value,
                    "route_goal_label": compact_goal.get("goal_label"),
                    "route_rationale": compact_goal.get("rationale"),
                    "route_confidence": compact_goal.get("ranking_confidence"),
                    "route_candidate_count": compact_goal.get("count"),
                    "route_threshold_used": compact_goal.get("threshold_used"),
                }

    if not route_paths:
        return {
            label: {"direction": None, "safeguards": [], "asos": [], **details}
            for label, details in route_goal_details.items()
        }

    route_data: Dict[str, Dict[str, Any]] = {}
    for route_path in sorted(route_paths):
        data = _load_json_path(route_path)
        if not data:
            continue

        primary_targets = data.get("primary_targets") or []
        route_target_labels: List[str] = []
        for target in primary_targets:
            if not isinstance(target, dict):
                continue
            label = target.get("label")
            if not label:
                continue
            route_target_labels.append(label)
            entry = route_data.setdefault(label, {"direction": None, "safeguards": [], "asos": []})
            if not entry.get("direction"):
                entry["direction"] = target.get("direction")

        safeguards = _normalize_safeguards(data.get("safeguards") or [])
        if safeguards:
            for label in route_target_labels:
                entry = route_data.setdefault(label, {"direction": None, "safeguards": [], "asos": []})
                existing = {guard["label"] for guard in entry["safeguards"]}
                for guard in safeguards:
                    if guard["label"] not in existing:
                        entry["safeguards"].append(guard)
                        existing.add(guard["label"])

        rows = data.get("rows") or []
        for row in rows:
            if not isinstance(row, dict):
                continue
            label = row.get("selected_label") or row.get("shared_context_label")
            if not label:
                continue
            entry = route_data.setdefault(label, {"direction": None, "safeguards": [], "asos": []})
            if not entry.get("direction"):
                entry["direction"] = row.get("selected_direction")
            passed = _parse_bool(row.get("safeguards_passed"))
            if passed is False:
                continue
            aso = {
                "sequence": row.get("Sequence"),
                **generated_sequence_fields(row),
                **report_recommendation_fields(row),
                "chrom": row.get("Chrom") or row.get("chrom"),
                "binding_intervals_bed0_half_open": _reported_candidate_intervals(row, output_space="genomic"),
                "source_intervals_bed0_half_open": _reported_candidate_intervals(row, output_space="cdna"),
                "off_target_exact_count_unit": exact_count_unit(row),
                "start": _safe_int(row.get("Start")),
                "end": _safe_int(row.get("End")),
                "strand": row.get("Strand"),
                "score": _safe_float(row.get("Score")),
                "gc": _safe_float(row.get("GC")),
                "times_mapped": _safe_int(row.get("Times_mapped")),
                "repeat_risk_class": row.get("repeat_risk_class"),
                "repeat_splice_eval_status": row.get("repeat_splice_eval_status"),
                "repeat_max_abs_delta": _safe_float(row.get("repeat_max_abs_delta")),
                "repeat_hit_count_exact": _safe_int(row.get("repeat_hit_count_exact")),
                "repeat_hit_count_same_transcript": _safe_int(row.get("repeat_hit_count_same_transcript")),
                "repeat_hit_count_same_gene": _safe_int(row.get("repeat_hit_count_same_gene")),
                "repeat_hit_loci": row.get("repeat_hit_loci"),
                "repeat_high_risk_sites": row.get("repeat_high_risk_sites"),
                "repeat_risk_reason": row.get("repeat_risk_reason"),
                "off_target_genes": row.get("Off_target_genes"),
                "off_target_ratio": _safe_float(row.get("Off_target_expression_ratio")),
                "off_target_exact_count": _safe_int(row.get("Off_target_exact_count")),
                "off_target_1mm_count": _safe_int(row.get("Off_target_1mm_count")),
                "off_target_2mm_count": _safe_int(row.get("Off_target_2mm_count")),
                "off_target_3mm_count": _safe_int(row.get("Off_target_3mm_count")),
                "off_target_expression_weighted_risk": _safe_float(row.get("Off_target_expression_weighted_risk")),
                "selected_delta_deletion": row.get("selected_delta_deletion"),
                "selected_delta_replacement": row.get("selected_delta_replacement"),
                "chemistry_idt": row.get("IDT"),
                "chemistry_synthesis": row.get("Synthesis"),
            }
            aso["mean_splice_delta"] = _compute_mean_splice_delta(aso)
            entry["asos"].append(aso)

    for entry in route_data.values():
        entry["asos"].sort(
            key=lambda item: recommendation_sort_key(item, entry.get("direction")), reverse=True)
        entry["asos"] = entry["asos"][:12]
    for label, details in route_goal_details.items():
        entry = route_data.setdefault(label, {"direction": None, "safeguards": [], "asos": []})
        for key, value in details.items():
            if value not in (None, "", [], {}):
                entry[key] = value
    return route_data


def _load_ranked_asos_csv(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                start = _safe_int(
                    row.get("Start")
                    or row.get("start")
                    or row.get("start_bp")
                    or row.get("Genomic_span_start")
                    or row.get("Genomic_start")
                )
                end = _safe_int(
                    row.get("End")
                    or row.get("end")
                    or row.get("end_bp")
                    or row.get("Genomic_span_end")
                    or row.get("Genomic_end")
                )
                if start is None or end is None:
                    continue
                if start > end:
                    start, end = end, start
                aso = {
                    "sequence": row.get("Sequence") or row.get("sequence"),
                    **generated_sequence_fields(row),
                    **report_recommendation_fields(row),
                    "chrom": row.get("Chrom") or row.get("chrom"),
                    "binding_intervals_bed0_half_open": _reported_candidate_intervals(row, output_space="genomic"),
                    "source_intervals_bed0_half_open": _reported_candidate_intervals(row, output_space="cdna"),
                    "off_target_exact_count_unit": exact_count_unit(row),
                    "start": start,
                    "end": end,
                    "strand": row.get("Strand") or row.get("strand"),
                    "score": _safe_float(
                        row.get("Score")
                        or row.get("score")
                        or row.get("tile_score")
                        or row.get("isoform_uniqueness_score")
                    ),
                    "gc": _safe_float(row.get("GC") or row.get("gc_fraction")),
                    "times_mapped": _safe_int(row.get("Times_mapped") or row.get("times_mapped")),
                    "repeat_risk_class": row.get("repeat_risk_class"),
                    "repeat_splice_eval_status": row.get("repeat_splice_eval_status"),
                    "repeat_max_abs_delta": _safe_float(row.get("repeat_max_abs_delta")),
                    "repeat_hit_count_exact": _safe_int(row.get("repeat_hit_count_exact")),
                    "repeat_hit_count_same_transcript": _safe_int(row.get("repeat_hit_count_same_transcript")),
                    "repeat_hit_count_same_gene": _safe_int(row.get("repeat_hit_count_same_gene")),
                    "repeat_hit_loci": row.get("repeat_hit_loci"),
                    "repeat_high_risk_sites": row.get("repeat_high_risk_sites"),
                    "repeat_risk_reason": row.get("repeat_risk_reason"),
                    "off_target_genes": row.get("Off_target_genes") or row.get("off_target_genes"),
                    "off_target_ratio": _safe_float(row.get("Off_target_expression_ratio")),
                    "off_target_exact_count": _safe_int(row.get("Off_target_exact_count") or row.get("off_target_exact_count")),
                    "off_target_1mm_count": _safe_int(row.get("Off_target_1mm_count") or row.get("off_target_1mm_count")),
                    "off_target_2mm_count": _safe_int(row.get("Off_target_2mm_count") or row.get("off_target_2mm_count")),
                    "off_target_3mm_count": _safe_int(row.get("Off_target_3mm_count") or row.get("off_target_3mm_count")),
                    "off_target_expression_weighted_risk": _safe_float(
                        row.get("Off_target_expression_weighted_risk") or row.get("off_target_expression_weighted_risk")
                    ),
                    "selected_delta_deletion": (
                        row.get("selected_delta_deletion")
                        or row.get("primary_delta_deletion")
                        or row.get("delta_deletion")
                    ),
                    "selected_delta_replacement": (
                        row.get("selected_delta_replacement")
                        or row.get("primary_delta_replacement")
                        or row.get("delta_replacement")
                    ),
                    "chemistry_idt": row.get("IDT") or row.get("chemistry_idt"),
                    "chemistry_synthesis": row.get("Synthesis") or row.get("chemistry_synthesis"),
                }
                aso["mean_splice_delta"] = _compute_mean_splice_delta(aso)
                rows.append(aso)
    except Exception:
        return []
    return rows


def _collect_ranked_asos(
    structured_goal: Dict[str, Any],
    run_dir: str,
    results_key: str = "tiling_results",
    tiling_dir_name: str = "tiling",
) -> List[Dict[str, Any]]:
    csv_path: Optional[str] = None
    results = structured_goal.get(results_key) if isinstance(structured_goal, dict) else None
    other_key = "tiling_results" if results_key == "gapmer_tiling_results" else "gapmer_tiling_results"
    if not results and isinstance(structured_goal, dict) and structured_goal.get(other_key):
        return []  # Only the other modality ran; shared exports are not a second branch.
    if isinstance(results, dict):
        csv_path = results.get("uniqueness_csv")
    if csv_path and os.path.exists(csv_path):
        rows = _load_ranked_asos_csv(Path(csv_path))
        if rows:
            return rows
    tiling_dir = services.resolve_run_path(run_dir, tiling_dir_name)
    search_dirs = [tiling_dir, services.resolve_run_path(run_dir, "generated_aso_set.json").parent]
    for search_dir in search_dirs:
        if not search_dir.exists() or not search_dir.is_dir():
            continue
        ranked_candidates = sorted(search_dir.glob("*uniqueness_ranked.csv"))
        for candidate in ranked_candidates:
            # The shared candidates directory contains exports from both
            # modalities. A gapmer-only run must not also appear as steric.
            other_prefix = "steric_" if results_key == "gapmer_tiling_results" else "gapmer_"
            if candidate.name.startswith(other_prefix):
                continue
            rows = _load_ranked_asos_csv(candidate)
            if rows:
                return rows
    if results_key == "tiling_results" and tiling_dir_name == "tiling":
        route_data = _collect_route_data(run_dir)
        if route_data:
            unique_rows: List[Dict[str, Any]] = []
            seen_asos: Set[Tuple[str, int, int, str]] = set()
            for entry in route_data.values():
                if not isinstance(entry, dict):
                    continue
                for aso in entry.get("asos") or []:
                    if not isinstance(aso, dict):
                        continue
                    sequence = str(aso.get("sequence") or "").strip()
                    start = _safe_int(aso.get("start"))
                    end = _safe_int(aso.get("end"))
                    strand = str(aso.get("strand") or "").strip()
                    if not sequence or start is None or end is None:
                        continue
                    key = (sequence, start, end, strand)
                    if key in seen_asos:
                        continue
                    seen_asos.add(key)
                    unique_rows.append(dict(aso))
            if unique_rows:
                return unique_rows
    return []


def _build_bed_targets_from_rows(
    rows: Optional[List[List[Any]]],
    ranked_asos: List[Dict[str, Any]],
    default_direction: str,
    output_type: str,
) -> List[Dict[str, Any]]:
    import run_goal_intake as intake_api
    if not rows:
        return []

    targets: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows, 1):
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        chrom = row[0]
        start = _safe_int(row[1])
        end = _safe_int(row[2])
        if start is None or end is None:
            continue
        if start > end:
            start, end = end, start
        label = row[3] if len(row) > 3 and row[3] else None
        if not label:
            label = f"{chrom}:{start}-{end}"
        position = int((start + end) / 2)
        strand = _normalize_strand(row[5]) if len(row) > 5 else None

        def belongs_to_region(aso: Dict[str, Any]) -> bool:
            from aso_agents.region_overlap import candidate_matches_regions
            candidate_strand = _normalize_strand(aso.get("strand"))
            if strand in {"+", "-"} and candidate_strand != strand:
                return False
            intervals = list(aso.get("binding_intervals_bed0_half_open") or [])
            genomic_refs = {intake_api._normalize_overlap_chromosome(block[0]) for block in intervals}
            # A transcript-space interval may complement genomic blocks. A
            # same-reference bounding span must never replace those blocks.
            intervals.extend(block for block in aso.get("source_intervals_bed0_half_open") or []
                             if intake_api._normalize_overlap_chromosome(block[0]) not in genomic_refs)
            if not intervals:
                intervals = _reported_candidate_intervals(aso, output_space="genomic")
            return candidate_matches_regions(intervals, [[chrom, start, end]], "any_overlap")

        hit_asos = [
            aso
            for aso in ranked_asos
            if belongs_to_region(aso)
        ]

        hit_asos.sort(key=lambda item: recommendation_sort_key(item, default_direction), reverse=True)
        hit_asos = hit_asos[:12]

        targets.append(
            {
                "label": label,
                "site_kind": "region",
                "direction": default_direction,
                "position": position,
                "region_start": start,
                "region_end": end,
                "chrom": chrom,
                "strand": strand,
                "coordinate_system": "bed0_half_open",
                "recommended_asos": hit_asos,
                "safeguards": [],
                "output_types": [output_type],
                "recommended_asos_by_type": {output_type: hit_asos},
                "safeguards_by_type": {output_type: []},
            }
        )
    return targets


def _build_bed_targets(
    structured_goal: Dict[str, Any],
    ranked_asos: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    steric_bed = structured_goal.get("steric_bed") if isinstance(structured_goal, dict) else None
    rows = steric_bed.get("rows") if isinstance(steric_bed, dict) else None
    if not rows:
        return []

    intent = structured_goal.get("intent") if isinstance(structured_goal, dict) else None
    default_direction = intent or "binding"
    return _build_bed_targets_from_rows(rows, ranked_asos, default_direction, "steric_tiling")


def _build_gene_structure(structured_goal: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(structured_goal, dict):
        return {}
    scope = structured_goal.get("target_scope") or structured_goal.get("isoform_scope")
    scope_norm = scope.strip().lower() if isinstance(scope, str) else ""
    gene_wide = scope_norm in {"gene_wide", "all_isoforms", "all"}
    focused_isoforms = structured_goal.get("isoform_transcripts")
    all_isoforms = structured_goal.get("all_transcripts_full")
    isoform_objectives = structured_goal.get("splice_isoform_objectives")
    scope_source = str(structured_goal.get("isoform_scope_source") or "").strip().lower()
    prefers_focused_isoforms = (
        isinstance(focused_isoforms, dict)
        and bool(focused_isoforms)
        and (
            isinstance(isoform_objectives, list)
            and bool(isoform_objectives)
            or scope_source in {"user_specified", "explicit_splice_target_multi_objective"}
        )
    )
    if prefers_focused_isoforms:
        isoforms = focused_isoforms
    elif gene_wide:
        isoforms = all_isoforms
        if not isinstance(isoforms, dict) or not isoforms:
            isoforms = focused_isoforms
    else:
        isoforms = focused_isoforms
        if not isinstance(isoforms, dict) or not isoforms:
            isoforms = all_isoforms
    if not isinstance(isoforms, dict) or not isoforms:
        return {}

    transcripts: List[Dict[str, Any]] = []
    gene_start: Optional[int] = None
    gene_end: Optional[int] = None
    chrom: Optional[str] = None
    strand: Optional[str] = None

    for transcript_id, info in isoforms.items():
        if not isinstance(info, dict):
            continue
        meta = info.get("metadata") or {}
        display = meta.get("display_name") or transcript_id
        exons: List[Dict[str, Any]] = []
        for exon in info.get("exons_tx") or []:
            if not isinstance(exon, dict):
                continue
            start = _safe_int(exon.get("start"))
            end = _safe_int(exon.get("end"))
            if start is None or end is None:
                continue
            if start > end:
                start, end = end, start
            exons.append(
                {
                    "start": start,
                    "end": end,
                    "index": exon.get("index"),
                    "contains_coding": bool(exon.get("contains_coding")),
                }
            )
            gene_start = start if gene_start is None else min(gene_start, start)
            gene_end = end if gene_end is None else max(gene_end, end)
        if exons:
            transcripts.append(
                {
                    "id": transcript_id,
                    "display_name": display,
                    "exons": exons,
                }
            )
        if chrom is None:
            chrom = info.get("chrom") or meta.get("seq_region_name")
        if strand is None:
            strand = _normalize_strand(info.get("strand") or meta.get("strand"))

    if gene_start is None or gene_end is None:
        return {}
    return {
        "chrom": chrom,
        "strand": strand,
        "start": gene_start,
        "end": gene_end,
        "transcripts": transcripts,
    }


def _format_exon_suffix(exon_indices: Dict[str, Any]) -> str:
    """Format exon indices into a display suffix like '(Exon 7)' or '(Exons 5-8)'.

    Args:
        exon_indices: Dict mapping isoform labels to exon indices, e.g. {"ENST00001": 7, "ENST00002": 7}

    Returns:
        Formatted string like '(Exon 7)', '(Exons 5, 7)', '(Exons 5-8)', or '' if no valid indices
    """
    if not exon_indices or not isinstance(exon_indices, dict):
        return ""

    indices: List[int] = []
    for val in exon_indices.values():
        try:
            idx = int(val)
            if idx not in indices:
                indices.append(idx)
        except (TypeError, ValueError):
            continue

    if not indices:
        return ""

    indices.sort()

    if len(indices) == 1:
        return f" (Exon {indices[0]})"

    # Check if indices are consecutive
    if indices == list(range(indices[0], indices[-1] + 1)):
        return f" (Exons {indices[0]}-{indices[-1]})"

    # Non-consecutive: list them
    if len(indices) <= 3:
        return f" (Exons {', '.join(str(i) for i in indices)})"

    # Many non-consecutive: show range with note
    return f" (Exons {indices[0]}-{indices[-1]})"


def _target_rank_value(target: Dict[str, Any]) -> Optional[int]:
    if not isinstance(target, dict):
        return None
    for key in ("route_rank", "synthetic_target_rank", "target_rank", "rank"):
        value = _safe_int(target.get(key))
        if value is not None:
            return value
    return None


def _target_sort_key(target: Dict[str, Any]) -> Tuple[int, int, int, str]:
    rank = _target_rank_value(target)
    position = _safe_int(target.get("position"))
    label = str(target.get("label") or "")
    return (
        0 if rank is not None else 1,
        rank if rank is not None else 0,
        position if position is not None else 0,
        label,
    )


def _build_targets(
    structured_goal: Dict[str, Any],
    route_data: Dict[str, Dict[str, Any]],
    ranked_asos: List[Dict[str, Any]],
    gapmer_ranked_asos: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    import run_goal_intake as intake_api
    targets: Dict[str, Dict[str, Any]] = {}
    site_plan = structured_goal.get("splice_site_plan") if isinstance(structured_goal, dict) else None
    gapmer_ranked_asos = gapmer_ranked_asos or []
    intent = (structured_goal.get("intent") or "").strip().lower() if isinstance(structured_goal, dict) else ""
    include_steric_targets = intent == "binding"
    route_labels = set(route_data.keys()) if route_data else set()

    def _add_output_type(target: Dict[str, Any], output_type: Optional[str]) -> None:
        if not output_type:
            return
        output_types = target.setdefault("output_types", [])
        if output_type not in output_types:
            output_types.append(output_type)

    def _merge_asos_by_type(
        target: Dict[str, Any],
        output_type: Optional[str],
        asos: Optional[List[Dict[str, Any]]],
    ) -> None:
        key = output_type or "other"
        asos_by_type = target.setdefault("recommended_asos_by_type", {})
        asos_by_type.setdefault(key, [])
        if asos:
            asos_by_type[key].extend(asos)

    def _merge_safeguards_by_type(
        target: Dict[str, Any],
        output_type: Optional[str],
        safeguards: Optional[List[Dict[str, Any]]],
    ) -> None:
        key = output_type or "other"
        safeguards_by_type = target.setdefault("safeguards_by_type", {})
        safeguards_by_type.setdefault(key, [])
        if not safeguards:
            return
        existing = {
            guard.get("label")
            for guard in safeguards_by_type[key]
            if isinstance(guard, dict) and guard.get("label")
        }
        for guard in safeguards:
            if not isinstance(guard, dict):
                continue
            label = guard.get("label")
            if label in existing:
                continue
            safeguards_by_type[key].append(guard)
            if label:
                existing.add(label)

    def _merge_target_entry(entry: Dict[str, Any]) -> None:
        label = entry.get("label")
        if not label:
            return
        # Display labels are not physical identities. Repeated BED labels at
        # different loci must remain distinct in both data and UI selection.
        def geometry_key(target: Dict[str, Any]) -> Tuple[Any, ...]:
            return tuple(target.get(key) for key in (
                "site_kind", "chrom", "strand", "position", "region_start",
                "region_end", "coordinate_system", "reference_build",
            ))
        original_label = label
        collision = targets.get(label)
        if collision is not None and geometry_key(collision) != geometry_key(entry):
            suffix = f"{entry.get('chrom') or '?'}:{entry.get('region_start')}-{entry.get('region_end')}"
            if entry.get("strand"):
                suffix += " " + str(entry["strand"])
            label = f"{original_label} [{suffix}]"
            number = 2
            while label in targets and geometry_key(targets[label]) != geometry_key(entry):
                label = f"{original_label} [{suffix}; {number}]"
                number += 1
            entry = dict(entry, source_label=original_label, label=label)
        output_types = entry.get("output_types") or []
        if not output_types and entry.get("output_type"):
            output_types = [entry.get("output_type")]
        existing = targets.get(label)
        if existing:
            for output_type in output_types:
                _add_output_type(existing, output_type)
            for output_type, asos in (entry.get("recommended_asos_by_type") or {}).items():
                _merge_asos_by_type(existing, output_type, asos)
            for output_type, safeguards in (entry.get("safeguards_by_type") or {}).items():
                _merge_safeguards_by_type(existing, output_type, safeguards)
            for key, value in entry.items():
                if key in {
                    "recommended_asos",
                    "safeguards",
                    "recommended_asos_by_type",
                    "safeguards_by_type",
                    "output_types",
                    "output_type",
                }:
                    continue
                if existing.get(key) is None:
                    existing[key] = value
        else:
            targets[label] = entry
            for output_type in output_types:
                _add_output_type(targets[label], output_type)
            if "recommended_asos_by_type" not in entry:
                for output_type in output_types:
                    _merge_asos_by_type(targets[label], output_type, entry.get("recommended_asos") or [])
            if "safeguards_by_type" not in entry:
                for output_type in output_types:
                    _merge_safeguards_by_type(targets[label], output_type, entry.get("safeguards") or [])

    from aso_agents.splice_reference_scope import splice_site_reference_scope
    for site in site_plan or []:
        if not isinstance(site, dict):
            continue
        position = _safe_int(site.get("position"))
        site_kind = site.get("site")
        label = site.get("label") or (f"{site_kind}@{position}" if site_kind and position else None)
        if not label:
            continue
        if route_labels and label not in route_labels:
            continue
        target = targets.setdefault(label, {"label": label})
        target.update(
            {
                "position": position,
                "site_kind": site_kind,
                "direction": site.get("delta_direction") or site.get("direction"),
                "present_in": site.get("present_in") or [],
                "absent_in": site.get("absent_in") or [],
                "exon_indices": site.get("exon_indices") or {},
                "selected_design_uniqueness": site.get("uniqueness"),
                "uniqueness": splice_site_reference_scope(site, structured_goal or {}).get("description"),
                "reference_scope": splice_site_reference_scope(site, structured_goal or {}),
                "all_coding": site.get("all_coding"),
                "covers_all_isoforms": site.get("covers_all_isoforms"),
            }
        )
        _add_output_type(target, "splice_mod")

    for label, info in route_data.items():
        target = targets.setdefault(label, {"label": label})
        direction = (target.get("direction") or "").strip().lower()
        if not direction or direction == "context":
            target["direction"] = info.get("direction")
        for key in (
            "route_rank",
            "route_goal_label",
            "route_rationale",
            "route_confidence",
            "route_candidate_count",
            "route_threshold_used",
        ):
            value = info.get(key)
            if value not in (None, "", [], {}):
                target[key] = value
        _add_output_type(target, "splice_mod")
        _merge_asos_by_type(target, "splice_mod", info.get("asos") or [])
        _merge_safeguards_by_type(target, "splice_mod", info.get("safeguards") or [])

    if include_steric_targets:
        for bed_target in _build_bed_targets(structured_goal, ranked_asos):
            _merge_target_entry(bed_target)

    gapmer_bed = structured_goal.get("gapmer_bed") if isinstance(structured_goal, dict) else None
    gapmer_rows = gapmer_bed.get("rows") if isinstance(gapmer_bed, dict) else None
    if gapmer_rows:
        for bed_target in _build_bed_targets_from_rows(
            gapmer_rows,
            gapmer_ranked_asos,
            "knockdown",
            "gapmer_tiling",
        ):
            _merge_target_entry(bed_target)

    from aso_agents.report_coordinates import attach_genomic_marker
    map_chrom = _build_gene_structure(structured_goal).get("chrom")
    for target in targets.values():
        if not target.get("position") or not target.get("site_kind"):
            kind, pos = _parse_site_label(target.get("label"))
            if pos is not None and not target.get("position"):
                target["position"] = pos
            if kind and not target.get("site_kind"):
                target["site_kind"] = kind
        target.setdefault("output_types", [])
        target.setdefault("recommended_asos_by_type", {})
        target.setdefault("safeguards_by_type", {})
        for output_type in target["output_types"]:
            target["recommended_asos_by_type"].setdefault(output_type, [])
            target["safeguards_by_type"].setdefault(output_type, [])
        # Aggregate unique ASOs/safeguards for quick lookup.
        merged_asos: List[Dict[str, Any]] = []
        seen_asos = set()
        for asos in target["recommended_asos_by_type"].values():
            for aso in asos or []:
                key = (aso.get("sequence"), aso.get("start"), aso.get("end"))
                if key in seen_asos:
                    continue
                seen_asos.add(key)
                merged_asos.append(aso)
        target["recommended_asos"] = merged_asos

        merged_safeguards: List[Dict[str, Any]] = []
        seen_guards = set()
        for safeguards in target["safeguards_by_type"].values():
            for guard in safeguards or []:
                if not isinstance(guard, dict):
                    continue
                label = guard.get("label")
                if label in seen_guards:
                    continue
                seen_guards.add(label)
                merged_safeguards.append(guard)
        target["safeguards"] = merged_safeguards
        # Add display_label with exon context
        exon_suffix = _format_exon_suffix(target.get("exon_indices"))
        target["display_label"] = f"{target.get('label', '')}{exon_suffix}"
        attach_genomic_marker(target, structured_goal.get("isoform_transcripts") or {},
                              intake_api._map_cdna_range_to_genomic_segments, map_chrom)

    return sorted(targets.values(), key=_target_sort_key)


def _strip_request_preface(request_text: str) -> str:
    text = (request_text or "").strip()
    if not text:
        return ""
    if text.startswith(program_rules.ASO_REQUEST_PREFACE):
        text = text[len(program_rules.ASO_REQUEST_PREFACE):].strip()
        if text.startswith("."):
            text = text[1:].strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def _stringify_pipeline_value(value: Any, max_len: int = 220) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (int, float)):
        text = str(value)
    elif isinstance(value, list):
        items = [str(v).strip() for v in value if v is not None and str(v).strip()]
        text = ", ".join(items)
    else:
        text = str(value).strip()
    if not text:
        return None
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


def _build_pipeline_decisions(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
    qa_history: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    stages: List[Dict[str, Any]] = []
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    payload = final_payload if isinstance(final_payload, dict) else {}

    def add_stage(
        title: str,
        summary: Optional[str] = None,
        items: Optional[List[Dict[str, str]]] = None,
        bullets: Optional[List[str]] = None,
    ) -> None:
        clean_items = items or []
        clean_bullets = [b for b in (bullets or []) if b]
        if not summary and not clean_items and not clean_bullets:
            return
        stages.append(
            {
                "title": title,
                "summary": summary,
                "items": clean_items,
                "bullets": clean_bullets,
            }
        )

    def add_item(items: List[Dict[str, str]], label: str, value: Any) -> None:
        text = _stringify_pipeline_value(value)
        if text:
            items.append({"label": label, "value": text})

    intake_items: List[Dict[str, str]] = []
    add_item(intake_items, "Gene symbol", goal.get("gene_symbol"))
    add_item(intake_items, "Species", goal.get("species"))
    add_item(intake_items, "Intent", goal.get("intent"))
    add_item(intake_items, "Isoform scope source", goal.get("isoform_scope_source"))
    add_item(intake_items, "Desired effect", goal.get("desired_effect"))
    add_item(intake_items, "Target context", goal.get("target_context"))
    add_item(intake_items, "Target region", goal.get("target_region"))
    add_item(intake_items, "Target scope", goal.get("target_scope"))
    add_item(intake_items, "Transcript policy", goal.get("transcript_policy"))
    add_item(intake_items, "Transcript lock", (goal.get("transcript_lock") or {}).get("value") if isinstance(goal.get("transcript_lock"), dict) else None)
    add_item(intake_items, "Requested exon", goal.get("exon_label"))
    add_item(intake_items, "Requested flanks", goal.get("flanks"))
    add_stage("Goal intake", "Parsed the user request into a structured goal.", intake_items)

    isoform_objectives = goal.get("splice_isoform_objectives") or []
    isoform_lines: List[str] = []
    if isinstance(isoform_objectives, list):
        for obj in isoform_objectives:
            if not isinstance(obj, dict):
                continue
            label = _stringify_pipeline_value(obj.get("isoform_label"))
            desired = _stringify_pipeline_value(obj.get("desired_abundance"))
            role = _stringify_pipeline_value(obj.get("role"))
            rationale = _stringify_pipeline_value(obj.get("rationale"), max_len=260)
            if not label:
                continue
            line = label
            if desired:
                line += f": {desired}"
            if role:
                line += f" ({role})"
            if rationale:
                line += f" - {rationale}"
            isoform_lines.append(line)
    if isoform_lines:
        add_stage("Isoform objectives", "LLM-derived isoform priorities from the request.", bullets=isoform_lines)

    clarifications: List[str] = []
    if isinstance(qa_history, list):
        for idx, pair in enumerate(qa_history, start=1):
            if not isinstance(pair, dict):
                continue
            q = _stringify_pipeline_value(pair.get("question"))
            a = _stringify_pipeline_value(pair.get("answer"))
            if q or a:
                clarifications.append(f"Q{idx}: {q or ''} A: {a or ''}".strip())
    if clarifications:
        add_stage("Clarifications", "Follow-up questions used to complete the structured goal.", bullets=clarifications)

    gene_resolution = goal.get("gene_id_resolution") if isinstance(goal, dict) else None
    if not isinstance(gene_resolution, dict):
        gene_resolution = payload.get("gene_id_resolution") if isinstance(payload, dict) else None
    gene_items: List[Dict[str, str]] = []
    if isinstance(gene_resolution, dict):
        add_item(gene_items, "Gene ID", gene_resolution.get("gene_id") or goal.get("gene_id"))
        add_item(gene_items, "Method", gene_resolution.get("method"))
        add_item(gene_items, "Display name", gene_resolution.get("display_name"))
        add_item(gene_items, "Description", gene_resolution.get("description"))
        add_item(gene_items, "Symbol override", gene_resolution.get("symbol_override"))
        add_item(gene_items, "Candidate gene ID", gene_resolution.get("candidate_gene_id"))
        add_stage("Ensembl gene resolution", "Resolved the Ensembl gene ID.", gene_items)
    else:
        add_item(gene_items, "Gene ID", goal.get("gene_id") or payload.get("gene_id"))
        if gene_items:
            add_stage("Ensembl gene resolution", "Resolved the Ensembl gene ID.", gene_items)

    isoform_transcripts = goal.get("isoform_transcripts") if isinstance(goal.get("isoform_transcripts"), dict) else {}
    transcript_lines: List[str] = []
    if isinstance(isoform_transcripts, dict):
        for label in sorted(isoform_transcripts.keys()):
            entry = isoform_transcripts.get(label) or {}
            if not isinstance(entry, dict):
                continue
            tid = _stringify_pipeline_value(entry.get("transcript_id"))
            match_info = entry.get("match_info") if isinstance(entry.get("match_info"), dict) else {}
            method = _stringify_pipeline_value(match_info.get("method"))
            confidence = _stringify_pipeline_value(match_info.get("confidence"))
            rationale = _stringify_pipeline_value(match_info.get("rationale"), max_len=260)
            note = _stringify_pipeline_value(match_info.get("note"), max_len=200)
            if not tid:
                continue
            info_bits: List[str] = []
            if method:
                info_bits.append(f"method={method}")
            if confidence:
                info_bits.append(f"confidence={confidence}")
            if note:
                info_bits.append(note)
            info = f" ({', '.join(info_bits)})" if info_bits else ""
            line = f"{label}: {tid}{info}"
            if rationale:
                line += f" - {rationale}"
            transcript_lines.append(line)
    if transcript_lines:
        add_stage("Transcript resolution", "Matched isoform labels to transcripts.", bullets=transcript_lines)

    splice_analysis = goal.get("splice_strategy_analysis") if isinstance(goal, dict) else None
    if isinstance(splice_analysis, dict):
        splice_items: List[Dict[str, str]] = []
        add_item(splice_items, "Unique splice sites", splice_analysis.get("unique_splice_site_count"))
        add_item(splice_items, "Fallback sites", splice_analysis.get("additional_site_count"))
        add_item(splice_items, "Model", splice_analysis.get("model"))
        add_item(splice_items, "Analysis path", splice_analysis.get("analysis_path"))
        if splice_items:
            add_stage("Splice strategy", "Selected junctions and fallback targets.", splice_items)

    chemistry = goal.get("chemistry") or payload.get("chemistry")
    if isinstance(chemistry, dict):
        chem_items: List[Dict[str, str]] = []
        recommendation = chemistry.get("recommendation") if isinstance(chemistry.get("recommendation"), dict) else chemistry.get("recommendation")
        if isinstance(recommendation, dict):
            add_item(chem_items, "Chemistry", recommendation.get("CHEMISTRY") or recommendation.get("chemistry"))
            add_item(chem_items, "Platform", recommendation.get("platform"))
            add_item(chem_items, "Length", recommendation.get("length"))
            add_item(chem_items, "Rationale", recommendation.get("rationale"))
        else:
            add_item(chem_items, "Chemistry", chemistry.get("CHEMISTRY") or chemistry.get("chemistry"))
            add_item(chem_items, "Platform", chemistry.get("platform"))
            add_item(chem_items, "Length", chemistry.get("length"))
            add_item(chem_items, "Rationale", chemistry.get("rationale"))
        if chem_items:
            add_stage("Chemistry selection", "LLM-selected chemistry profile.", chem_items)

    rbp_result = goal.get("rbp_binding_result") if isinstance(goal, dict) else None
    if isinstance(rbp_result, dict):
        rbp_items: List[Dict[str, str]] = []
        add_item(rbp_items, "RBP", rbp_result.get("rbp"))
        add_item(rbp_items, "Assay", rbp_result.get("assay"))
        add_item(rbp_items, "Assembly", rbp_result.get("assembly"))
        add_item(rbp_items, "Biosample hint", rbp_result.get("biosample_hint"))
        add_item(rbp_items, "Peak count", rbp_result.get("peak_count"))
        selected_dataset = rbp_result.get("selected_dataset") if isinstance(rbp_result.get("selected_dataset"), dict) else None
        if isinstance(selected_dataset, dict):
            add_item(rbp_items, "Dataset", selected_dataset.get("file_accession") or selected_dataset.get("dataset_id"))
            add_item(rbp_items, "Dataset title", selected_dataset.get("dataset_title") or selected_dataset.get("assay_title"))
            add_item(rbp_items, "Biosample", selected_dataset.get("biosample") or selected_dataset.get("biosample_name"))
        add_item(rbp_items, "ENCODE notes", rbp_result.get("encode_notes"))
        add_item(rbp_items, "Error", rbp_result.get("error"))
        if rbp_items:
            add_stage("RBP dataset selection", "ENCODE peak dataset used for RBP tiling.", rbp_items)

    from aso_agents.expression_report import expression_records, expression_warning
    for scope, off_target_summary in expression_records(goal, payload):
        off_items: List[Dict[str, str]] = []
        add_item(off_items, "Status", off_target_summary.get("status"))
        add_item(off_items, "Rows processed", off_target_summary.get("rows_processed"))
        add_item(off_items, "Rows with expression", off_target_summary.get("rows_with_expression"))
        add_item(off_items, "Cells total", off_target_summary.get("cells_total"))
        add_item(off_items, "Cells sampled", off_target_summary.get("cells_sampled"))
        add_item(off_items, "Expression source", off_target_summary.get("expression_source"))
        selected_dataset = off_target_summary.get("selected_dataset") if isinstance(off_target_summary.get("selected_dataset"), dict) else None
        if isinstance(selected_dataset, dict):
            add_item(off_items, "Dataset", selected_dataset.get("dataset_title") or selected_dataset.get("dataset_id"))
            add_item(off_items, "Tissue", selected_dataset.get("tissue"))
            add_item(off_items, "Cell types", selected_dataset.get("cell_types"))
        warning = expression_warning(scope, off_target_summary)
        if warning or off_items:
            add_stage(f"{scope} off-target expression", warning or "Recorded expression annotation.", off_items)

    routing = goal.get("strategy_routing") if isinstance(goal, dict) else None
    if isinstance(routing, dict):
        routing_items: List[Dict[str, str]] = []
        add_item(routing_items, "Output dir", routing.get("output_dir"))
        add_item(routing_items, "Goal count", len(routing.get("goals") or []))
        add_item(routing_items, "Error", routing.get("error"))
        add_stage("Strategy routing", "Tile routing summary for splice goals.", routing_items)

    alerts = goal.get("pipeline_alerts") if isinstance(goal, dict) else None
    if isinstance(alerts, list) and alerts:
        alert_lines = [str(item) for item in alerts if item]
        if alert_lines:
            add_stage("Pipeline alerts", "Warnings emitted during the run.", bullets=alert_lines)

    return stages


def _generate_goal_intake_html_report(
    run_dir: str,
    structured_goal: Optional[Dict[str, Any]],
    *,
    saved_explainer: Optional[Dict[str, Any]] = None,
    report_manifest: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    if not structured_goal:
        structured_path = services.resolve_run_path(run_dir, "structured_goal.json")
        if structured_path.exists():
            structured_goal = _load_json_path(structured_path)
    if not isinstance(structured_goal, dict):
        print("[warn] HTML report skipped: structured_goal unavailable.")
        return None

    final_payload: Dict[str, Any] = {}
    qa_history: List[Dict[str, Any]] = []
    artifact: Dict[str, Any] = {}
    artifact_path = services.resolve_run_path(run_dir, "goal_intake.json")
    if artifact_path.exists():
        artifact = _load_json_path(artifact_path) or {}
        if isinstance(artifact.get("final_payload"), dict):
            final_payload = artifact.get("final_payload") or {}
        if isinstance(artifact.get("qa_history"), list):
            qa_history = artifact.get("qa_history") or []
        if not structured_goal and isinstance(final_payload.get("structured_goal"), dict):
            structured_goal = final_payload.get("structured_goal")

    route_data = _collect_route_data(run_dir)
    ranked_asos = _collect_ranked_asos(structured_goal, run_dir)
    gapmer_ranked_asos = _collect_ranked_asos(
        structured_goal,
        run_dir,
        results_key="gapmer_tiling_results",
        tiling_dir_name="gapmer_tiling",
    )
    total_ranked_asos = len(ranked_asos) + len(gapmer_ranked_asos)
    request_text = ""
    request_path = services.resolve_run_path(run_dir, "request.txt")
    if request_path.exists():
        raw_request = request_path.read_text(encoding="utf-8").strip()
        request_text = _strip_request_preface(raw_request) or raw_request
    splice_strategy = structured_goal.get("splice_strategy_analysis") or {}
    if isinstance(splice_strategy, dict) and not splice_strategy.get("agent_trace"):
        trace_path = splice_strategy.get("agent_trace_path")
        if not trace_path:
            trace_path = str(services.resolve_run_path(run_dir, "splice_strategy_agent_trace.json"))
        if trace_path and os.path.exists(trace_path):
            try:
                with open(trace_path, "r", encoding="utf-8") as handle:
                    trace_payload = json.load(handle)
                if isinstance(trace_payload, list):
                    splice_strategy["agent_trace"] = trace_payload
            except Exception:
                pass
    pipeline_decisions = _build_pipeline_decisions(structured_goal, final_payload, qa_history)
    report_payload = {
        "meta": {
            "gene_symbol": structured_goal.get("gene_symbol"),
            "gene_id": structured_goal.get("gene_id"),
            "user_request": request_text or None,
            "run_dir": run_dir,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ranked_aso_count": total_ranked_asos,
            "pipeline_alerts": structured_goal.get("pipeline_alerts") or [],
            "steric_merge_summary": structured_goal.get("steric_merge_summary"),
        },
        "gene": _build_gene_structure(structured_goal),
        "targets": _build_targets(structured_goal, route_data, ranked_asos, gapmer_ranked_asos),
        "strategy_routing": _compact_strategy_routing_for_html(
            final_payload.get("strategy_routing") if isinstance(final_payload, dict) else None
        ),
        "llm_rationale": {
            "strategy_analysis": splice_strategy.get("analysis") or "",
            "agent_trace": splice_strategy.get("agent_trace") or [],
        },
        "pipeline_decisions": pipeline_decisions,
    }

    from aso_agents.report_rows import add_saved_metrics
    add_saved_metrics(run_dir, report_payload.get("targets") or [])


    if report_manifest is None:
        report_manifest = final_payload.get("report_payload") if isinstance(final_payload.get("report_payload"), dict) else {}
    report_md_text = ""
    report_md_path = services.resolve_run_path(run_dir, "report.md")
    if report_md_path.exists():
        try:
            report_md_text = report_md_path.read_text(encoding="utf-8").strip()
        except OSError:
            report_md_text = ""
    report_explainer_path = services.resolve_run_path(run_dir, "report_explainer.json")
    explanation_context = build_report_explainer_context(
        run_dir=run_dir,
        payload=artifact,
        structured_goal=structured_goal,
        final_payload=final_payload,
        report_payload=report_manifest,
    )
    if saved_explainer is not None:
        # Offline regeneration uses the same validated explanation for both formats.
        report_explainer = saved_explainer
    elif report_manifest.get("payload_kind") == "report_manifest":
        from aso_agents.report_explainer import build_recorded_report_explainer
        # Auxiliary exports now exist. Refresh navigation from their actual
        # inventory instead of carrying pre-export prose into the final HTML.
        report_explainer = build_recorded_report_explainer(explanation_context)
        if report_explainer:
            report_explainer_path.write_text(json.dumps(report_explainer, indent=2), encoding="utf-8")
    else:
        report_explainer_raw = _load_json_path(report_explainer_path) if report_explainer_path.exists() else {}
        report_explainer = normalize_report_explainer(report_explainer_raw, explanation_context)
    if not report_explainer_is_valid(report_explainer):
        print("[warn] HTML report skipped: valid report_explainer.json unavailable.")
        return None

    html_payload = build_goal_intake_html_payload(
        run_dir=run_dir,
        core_payload=report_payload,
        report_manifest=report_manifest,
        structured_goal=structured_goal,
        final_payload=final_payload,
        qa_history=qa_history,
        report_markdown=report_md_text,
        report_explainer=report_explainer,
    )
    html = render_goal_intake_html(html_payload)

    output_path = canonical_run_path(run_dir, "report.html")
    from aso_agents.standalone_report import standalone_html
    html, _ = standalone_html(html, source_path=output_path, source_root=Path(run_dir))
    try:
        output_path.write_text(html, encoding="utf-8")
    except Exception as exc:
        print(f"[warn] Failed to write HTML report: {exc}")
        return None
    print(f"[info] HTML report saved to {output_path}")
    return str(output_path)


def _normalize_label(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _match_score(isoform_label: str, transcript: Dict[str, Any]) -> Tuple[int, int]:
    label_norm = _normalize_label(isoform_label).lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", label_norm) if tok]
    display = _normalize_label(transcript.get("display_name") or "").lower()
    desc = _normalize_label(transcript.get("description") or "").lower()
    corpus = f"{display} {desc}".strip()
    score = 0
    for tok in tokens:
        if tok and tok in corpus:
            score += 2
    if tokens and tokens[0] and corpus.startswith(tokens[0]):
        score += 1
    if label_norm and label_norm in corpus:
        score += 3
    length = int(transcript.get("length") or 0)
    return score, -length
