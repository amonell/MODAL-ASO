"""Coordinate review of generated sets and publish accepted selections."""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifacts as file_inventory, checkpoints as checkpoint_store, comparisons as set_comparison,
    contracts as request_contracts, exploratory, provided_inputs, report_payload as report_builder,
    runtime as runtime_services, stage as stage_control, state as run_state,
)
from .runtime import _coerce_bool, _coerce_positive_int
from aso_agents.report_rows import _optional_int
from aso_agents.reporting_contracts import exact_count_unit, generated_sequence_fields
from aso_agents.run_layout import ensure_run_parent, write_layout_manifest
from aso_agents.species_config import normalize_requested_species


def _candidate_count_request_from_text(text: Any) -> Tuple[Optional[int], str]:
    count, scope, _ = _candidate_count_bound_from_text(text)
    return count, scope


def _candidate_count_bound_from_text(text: Any) -> Tuple[Optional[int], str, str]:
    """Retain the bound attached to a literal count, not unrelated qualifiers."""
    request_text = str(text or "")
    if not request_text.strip():
        return None, "", ""
    qualifier = (r"(?:(?P<qualifier>at\s+least|at\s+most|up\s+to|no\s+more\s+than|"
                 r"no\s+fewer\s+than|exactly|top|best|final|ranked)\s+)?")
    per_site_patterns = [
        r"\b(?:return|provide|select|rank|show|list|generate|design)?\s*"
        + qualifier +
        r"(?P<count>\d+)\s*(?:ASOs?|candidates?|oligos?|oligonucleotides?)\s*"
        r"(?:per|for\s+each)\s*(?:target\s+)?(?:site|region|window|route)s?\b",
        r"\b(?:per|for\s+each)\s*(?:target\s+)?(?:site|region|window|route)s?"
        r"(?:\s*[:,]?\s*(?:return|provide|select|rank|show|list|generate|design))?\s*[:,]?\s*"
        + qualifier + r"(?P<count>\d+)\s*(?:ASOs?|candidates?|oligos?|oligonucleotides?)\b",
    ]
    global_patterns = [
        r"\b(?:return|provide|select|rank|show|list|generate|design)\s+"
        + qualifier +
        r"(?P<count>\d+)\s*(?:final\s+|ranked\s+)?(?:ASOs?|candidates?|oligos?|oligonucleotides?)\b",
    ]
    for scope, patterns in (("per_site", per_site_patterns), ("global", global_patterns)):
        for pattern in patterns:
            match = re.search(pattern, request_text, flags=re.IGNORECASE)
            if match:
                count = _coerce_positive_int(match.group("count"))
                bound = " ".join((match.group("qualifier") or "").lower().split())
                kind = ("minimum" if bound in {"at least", "no fewer than"} else
                        "maximum" if bound in {"at most", "up to", "no more than"} else "exact")
                if count:
                    return count, scope, kind
    return None, "", ""


def _structured_candidate_limit(structured_goal: Any) -> Optional[int]:
    """Read the canonical LLM-parsed output limit without parsing request text."""
    if not isinstance(structured_goal, dict):
        return None
    for key in ("candidate_limit", "candidate_limit_per_site", "per_site_candidate_limit"):
        value = _optional_int(structured_goal.get(key))
        if value is not None and value > 0:
            return value
    return None


def _structured_candidate_limit_is_per_site(structured_goal: Any) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    if _coerce_positive_int(
        structured_goal.get("per_site_candidate_limit")
        or structured_goal.get("candidate_limit_per_site")
        or structured_goal.get("min_asos_per_site")
    ):
        return True
    preseed = structured_goal.get("per_site_window_program_preseed")
    if isinstance(preseed, dict) and str(preseed.get("status") or "").strip().lower() == "applied":
        return True
    programs = structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else []
    scoped_programs = [
        program
        for program in programs
        if isinstance(program, dict)
        and _coerce_positive_int(program.get("candidate_limit"))
        and (
            str(program.get("targeting_policy") or "").strip().lower() == "explicit_user_site_window"
            or program.get("region_constraints") not in (None, "", [], {})
        )
    ]
    return len(scoped_programs) >= 2


def _structured_candidate_group_scope(structured_goal: Any) -> str:
    if not isinstance(structured_goal, dict):
        return "program"
    text_fields = [
        structured_goal.get("request_text"),
        structured_goal.get("request_summary"),
        structured_goal.get("objective"),
    ]
    text_blob = " ".join(str(item or "") for item in text_fields).lower()
    if re.search(r"\b(?:per|for\s+each)\s+route\b|\broute(?:s)?\s+.*\b(?:separate|each)\b", text_blob):
        return "route"
    target_routes = structured_goal.get("target_routes")
    if isinstance(target_routes, list) and any(
        isinstance(route, dict) and _coerce_positive_int(route.get("candidate_limit"))
        for route in target_routes
    ):
        return "route"
    programs = structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else []
    if len([program for program in programs if isinstance(program, dict)]) == 1:
        program = programs[0] if programs and isinstance(programs[0], dict) else {}
        route_labels: Set[str] = set()
        for key in ("routing_candidate_sites", "candidate_sites", "anchor_sites"):
            values = program.get(key)
            if isinstance(values, list):
                route_labels.update(str(value).strip() for value in values if str(value).strip())
        if (
            len(route_labels) >= 2
            and _coerce_positive_int(
                structured_goal.get("candidate_limit_per_site")
                or structured_goal.get("per_site_candidate_limit")
                or structured_goal.get("min_asos_per_site")
            )
        ):
            return "route"
    return "program"


def _structured_candidate_group_labels(structured_goal: Any, *, group_scope: str = "program") -> List[str]:
    if not isinstance(structured_goal, dict):
        return []
    labels: List[str] = []
    if group_scope == "route":
        for route in structured_goal.get("target_routes") if isinstance(structured_goal.get("target_routes"), list) else []:
            if not isinstance(route, dict):
                continue
            for key in ("route_label", "site_label", "label", "route_id"):
                label = str(route.get(key) or "").strip()
                if label and label not in labels:
                    labels.append(label)
                    break
        for program in structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else []:
            if not isinstance(program, dict):
                continue
            for key in ("routing_candidate_sites", "candidate_sites", "anchor_sites"):
                values = program.get(key)
                if not isinstance(values, list):
                    continue
                for value in values:
                    label = str(value or "").strip()
                    if label and label not in labels:
                        labels.append(label)
        return labels
    from ..candidate_presentation import program_group_labels
    program_labels = program_group_labels(structured_goal)
    for program in structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else []:
        if not isinstance(program, dict):
            continue
        label = str(program_labels.get(str(program.get("program_id") or "")) or program.get("label") or "").strip()
        if not label:
            continue
        if label not in labels:
            labels.append(label)
    return labels


def _generated_candidate_group_label(row: Dict[str, Any], *, group_scope: str = "program") -> str:
    keys = (
        ("route_label", "site_label", "job_label", "target_region_label", "program_id")
        if group_scope == "route"
        else ("candidate_group_label", "program_id", "job_label", "target_region_label", "site_label", "route_label")
    )
    for key in keys:
        value = str(row.get(key) or "").strip()
        if value:
            return value
    return "ungrouped"


def _bind_candidate_physical_site_groups(rows, groups, intervals_for_row):
    """Assign candidates to each separately required compiled physical region."""
    from ..candidate_minimums import belongs_to_region
    scoped_rows = []
    for row in rows:
        for group in groups:
            if belongs_to_region(row, group, intervals_for_row):
                assigned = deepcopy(row)
                assigned["candidate_group_label"] = group["group_id"]
                assigned["site_label"] = group["label"]
                assigned["target_region_label"] = group["label"]
                scoped_rows.append(assigned)
    return scoped_rows


def _sort_generated_candidate_indexed_rows(indexed_rows: List[Tuple[int, Dict[str, Any]]]) -> List[Tuple[int, Dict[str, Any]]]:
    if indexed_rows and all(type(row.get("_recommendation_order")) is int for _, row in indexed_rows):
        return sorted(indexed_rows, key=lambda item: item[1]["_recommendation_order"])
    native = _native_sort_generated_candidate_indexed_rows(indexed_rows)
    if not any(row.get("candidate_assessment") for _, row in native):
        return native
    from ..candidate_assessment import rank_candidates
    indices = {id(row): index for index, row in native}
    return [(indices[id(row)], row) for row in rank_candidates([row for _, row in native])]


def _native_sort_generated_candidate_indexed_rows(indexed_rows: List[Tuple[int, Dict[str, Any]]]) -> List[Tuple[int, Dict[str, Any]]]:
    from ..splice_recommendations import recommendation_sort_key, report_recommendation_fields
    def scope_tier(row):
        value = _optional_int(row.get("requested_exon_proximity_tier"))
        return value if value is not None else 0
    recommendations = [report_recommendation_fields(row) for _idx, row in indexed_rows]
    if recommendations and all(item.get("recommendation_rank_key") for item in recommendations):
        # These rows have already passed the native constraints. Use the same
        # signed evidence order within the physically relevant objective tier.
        return sorted(indexed_rows, key=lambda item: (
            -scope_tier(item[1]), recommendation_sort_key(
                {**item[1], **report_recommendation_fields(item[1])})), reverse=True)
    if not any(_optional_int(row.get("selection_rank")) is not None for _idx, row in indexed_rows):
        return sorted(indexed_rows, key=lambda item: (scope_tier(item[1]), item[0]))
    return sorted(
        indexed_rows,
        key=lambda item: (
            scope_tier(item[1]),
            _optional_int(item[1].get("selection_rank"))
            if _optional_int(item[1].get("selection_rank")) is not None
            else 10**12,
            item[0],
        ),
    )


def _candidate_binding_intervals_for_exon_annotation(
    row: Dict[str, Any], *, output_space: str = "genomic",
) -> List[Tuple[str, int, int]]:
    """Use explicit physical intervals before ambiguous legacy start/end fields.

    Native genomic segments and spans are one-based inclusive; the binding
    interval field is BED0 half-open.  Old untyped start/end rows remain BED0.
    """
    if output_space != "genomic":
        raise ValueError("This physical interval reader requires genomic output_space")
    raw_bed = row.get("binding_intervals_bed0_half_open")
    if isinstance(raw_bed, str):
        try:
            raw_bed = json.loads(raw_bed)
        except (TypeError, ValueError):
            raw_bed = None
    if isinstance(raw_bed, list) and raw_bed:
        intervals = []
        for item in raw_bed:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                return []
            start, end = _optional_int(item[1]), _optional_int(item[2])
            if start is None or end is None or end <= start:
                return []
            intervals.append((str(item[0]), start, end))
        return intervals
    raw_segments = row.get("Genomic_segments") or row.get("genomic_segments")
    if isinstance(raw_segments, str):
        try:
            raw_segments = json.loads(raw_segments)
        except (TypeError, ValueError):
            raw_segments = None
    if isinstance(raw_segments, list) and raw_segments:
        intervals = []
        for item in raw_segments:
            if not isinstance(item, dict):
                return []
            start, end = _optional_int(item.get("start")), _optional_int(item.get("end"))
            if start is None or end is None or end < start:
                return []
            intervals.append((str(item.get("chrom") or ""), start - 1, end))
        return intervals
    chrom = str(set_comparison._candidate_row_chrom(row) or "")
    start = _optional_int(set_comparison._candidate_row_start(row))
    end = _optional_int(set_comparison._candidate_row_end(row))
    if start is None or end is None:
        return []
    if row.get("Genomic_span_start") is not None or row.get("Genomic_start") is not None:
        return [(chrom, start - 1, end)] if end >= start else []
    return [(chrom, start, end)] if end > start else []


def _annotate_requested_exon_proximity(rows: List[Dict[str, Any]], structured_goal: Dict[str, Any]) -> None:
    """Prioritize physical target-site relevance for explicitly exon-focused panels.

    Route response-site scores can refer to a different physical ASO location.
    This annotation affects ordering only; distal exploratory rows remain
    available when a focused panel cannot fill the requested count.
    """
    programs = structured_goal.get("design_programs") or []
    transcripts = structured_goal.get("isoform_transcripts") or {}
    if not isinstance(programs, list) or not isinstance(transcripts, dict):
        return
    from ..exon_nomenclature_context import resolved_exon_requests
    identities = resolved_exon_requests(structured_goal)
    scoped = {}
    for program in programs:
        if not isinstance(program, dict) or not program.get("focus_exons_only"):
            continue
        exons = [{'start': feature['start'], 'end': feature['end'],
                  'seq_region_name': feature.get('chrom')}
                 for feature in identities
                 if feature.get('program_id') == program.get('program_id')
                 and feature['status'] in {'verified_biological_label', 'explicit_transcript_ordinal',
                                          'explicit_feature_coordinates', 'verified_structural_event'}]
        if not exons:
            continue
        anchors = [record for record in program.get("anchor_site_records") or []
                   if isinstance(record, dict)]
        scoped[str(program.get("program_id") or "")] = (exons, anchors)
    if not scoped:
        return
    for row in rows:
        program_id = str(row.get("program_id") or "")
        scope = scoped.get(program_id) if program_id in scoped else (
            next(iter(scoped.values())) if len(programs) == 1 and len(scoped) == 1 else None)
        if scope is None:
            continue
        intervals = _candidate_binding_intervals_for_exon_annotation(row)
        if not intervals:
            continue
        exons, anchors = scope
        overlap = sum(max(0, min(end, _optional_int(exon.get("end")) or -1)
                             - max(start, (_optional_int(exon.get("start")) or 0) - 1))
                      for chrom, start, end in intervals
                      for exon in exons
                      if exploratory._chrom_aliases(chrom) & exploratory._chrom_aliases(exon.get("seq_region_name")))
        distances = []
        for anchor in anchors:
            position = _optional_int(anchor.get("position"))
            if position is None:
                continue
            point = position - 1
            distances.extend(max(0, start - point, point - (end - 1))
                             for chrom, start, end in intervals
                             if exploratory._chrom_aliases(chrom) & exploratory._chrom_aliases(anchor.get("chrom")))
        distance = min(distances) if distances else None
        proximal = bool(overlap) or (distance is not None and distance <= sum(end - start for _, start, end in intervals))
        row["requested_exon_overlap_bp"] = overlap
        row["requested_anchor_distance_bp"] = distance
        row["requested_exon_proximity_tier"] = 0 if proximal else 1


def _apply_generated_candidate_limit(
    rows: List[Dict[str, Any]],
    *,
    candidate_limit: Optional[int],
    per_site: bool,
    expected_group_labels: Optional[List[str]] = None,
    group_scope: str = "program",
    group_limits: Optional[Dict[str, int]] = None,
    global_candidate_limit: Optional[int] = None,
    diversify: bool = False,
    candidate_minimum: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    from ..candidate_presentation import molecule_key
    def distinct(indexed):
        seen, result = set(), []
        for item in indexed:
            key = molecule_key(item[1])
            if key not in seen:
                seen.add(key)
                result.append(item)
        return result
    if candidate_limit is None:
        if not per_site:
            return list(rows), {}
        candidate_limit = None
    if not per_site:
        indexed_rows = distinct(_sort_generated_candidate_indexed_rows(list(enumerate(rows))))
        ranked_rows = [row for _idx, row in indexed_rows]
        if diversify:
            from ..target_accessibility import select_panel_rows
            selected_rows = select_panel_rows(
                ranked_rows, candidate_limit, diversify=True, minimum=candidate_minimum)
        else:
            selected_rows = ranked_rows[:candidate_limit]
        return selected_rows, {
            "status": "complete",
            "method": ("ranked_nonoverlapping_targets_then_minimum_fill"
                       if diversify and candidate_minimum is not None else
                       "ranked_nonoverlapping_targets_then_nearby_alternatives"
                       if diversify else "top_ranked_after_required_evidence_and_constraints"),
            "selection_scope": "global",
            "candidate_limit": candidate_limit,
            "eligible_count": len(indexed_rows),
            "selected_count": len(selected_rows),
            "unselected_count": max(0, len(indexed_rows) - len(selected_rows)),
        }

    grouped: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    group_order: List[str] = []
    for idx, row in enumerate(rows):
        label = _generated_candidate_group_label(row, group_scope=group_scope)
        if label not in grouped:
            grouped[label] = []
            group_order.append(label)
        grouped[label].append((idx, row))
    for label in expected_group_labels or []:
        if label and label not in grouped:
            grouped[label] = []
            group_order.append(label)

    selected_indexed: List[Tuple[int, Dict[str, Any]]] = []
    groups_summary: List[Dict[str, Any]] = []
    for label in group_order:
        indexed_rows = distinct(_sort_generated_candidate_indexed_rows(grouped.get(label, [])))
        limits = [value for value in (candidate_limit, (group_limits or {}).get(label)) if value is not None]
        group_limit = min(limits) if limits else None
        if diversify:
            from ..target_accessibility import select_panel_rows
            chosen = select_panel_rows(
                [row for _, row in indexed_rows], group_limit or len(indexed_rows), diversify=True)
            positions = {id(row): idx for idx, row in indexed_rows}
            selected = [(positions[id(row)], row) for row in chosen]
        else:
            selected = indexed_rows if group_limit is None else indexed_rows[:group_limit]
        selected_indexed.extend(selected)
        shortfall = 0
        if group_limit is not None:
            shortfall = max(0, group_limit - len(selected))
        groups_summary.append(
            {
                "group_label": label,
                "candidate_limit": group_limit,
                "eligible_count": len(indexed_rows),
                "selected_count": len(selected),
                "unselected_count": max(0, len(indexed_rows) - len(selected)),
                "shortfall_count": shortfall,
            }
        )
    from ..splice_recommendations import report_recommendation_fields
    if not all(report_recommendation_fields(row).get("recommendation_rank_key")
               for _idx, row in selected_indexed):
        selected_indexed.sort(key=lambda item: item[0])
    selected_rows = [row for _idx, row in selected_indexed]
    global_selection: Dict[str, Any] = {}
    if global_candidate_limit is not None:
        selected_rows, global_selection = _apply_generated_candidate_limit(
            selected_rows, candidate_limit=global_candidate_limit, per_site=False,
            diversify=diversify, candidate_minimum=candidate_minimum)
        for group in groups_summary:
            count = sum(_generated_candidate_group_label(row, group_scope=group_scope) == group["group_label"]
                        for row in selected_rows)
            group["selected_count"] = count
            group["unselected_count"] = group["eligible_count"] - count
            group["shortfall_count"] = max(0, (group["candidate_limit"] or 0) - count)
    return selected_rows, {
        "status": "complete",
        "method": ("ranked_diverse_targets_per_site_then_global_diversity"
                   if diversify else "top_ranked_after_required_evidence_and_constraints_per_site"),
        "selection_scope": "per_site",
        "group_scope": group_scope,
        "candidate_limit": candidate_limit,
        "eligible_count": len(rows),
        "selected_count": len(selected_rows),
        "unselected_count": max(0, len(rows) - len(selected_rows)),
        "group_count": len(groups_summary),
        "groups": groups_summary,
        **({"global_selection": global_selection} if global_selection else {}),
    }


def _select_physical_splice_coverage(
    rows: List[Dict[str, Any]], structured_goal: Dict[str, Any], limit: int,
) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Reserve a physical target for each separately requested splice class.

    Program labels and predicted response sites do not establish where an ASO
    binds. This operates only when annotated exon geometry can attest every
    requested class, and otherwise lets the ordinary selector run unchanged.
    """
    from ..binding_region_reports import physical_splice_element_overlaps

    programs = [p for p in structured_goal.get("design_programs") or [] if isinstance(p, dict)]
    kinds = []
    for program in programs:
        kind = str(program.get("target_type") or "").lower()
        if kind in {"exon", "splice_acceptor", "splice_donor"}:
            exon = _optional_int(program.get("exon_label"))
            key = (kind, exon)
            if exon is not None and key not in kinds:
                kinds.append(key)
    if len(kinds) < 2 or not isinstance(structured_goal.get("isoform_transcripts"), dict):
        return None, {}

    intervals_for_row = runtime_services._goal_runtime_module()._tile_row_overlap_intervals
    transcript_catalog = structured_goal["isoform_transcripts"]
    exon_intervals = {}
    for transcript in transcript_catalog.values():
        if not isinstance(transcript, dict):
            continue
        for exon in transcript.get("exons_tx") or []:
            if not isinstance(exon, dict):
                continue
            ordinal = _optional_int(exon.get("index"))
            start, end = _optional_int(exon.get("start")), _optional_int(exon.get("end"))
            chrom = str(exon.get("seq_region_name") or transcript.get("chrom") or "")
            if ordinal is not None and start is not None and end is not None and chrom:
                exon_intervals.setdefault(ordinal, []).append((chrom.removeprefix("chr").upper(), start - 1, end))

    ranked = [row for _, row in _sort_generated_candidate_indexed_rows(list(enumerate(rows)))]
    classified = []
    for row in ranked:
        intervals = intervals_for_row(row, output_space="genomic")
        overlaps = physical_splice_element_overlaps(intervals, transcript_catalog)
        classes = set()
        for kind, exon in kinds:
            if kind == "exon":
                if not any(e.get("exon_ordinal") == exon for e in overlaps):
                    if any(
                        str(chrom).removeprefix("chr").upper() == ref_chrom
                        and _optional_int(start) is not None and _optional_int(end) is not None
                        and ref_start <= int(start) < int(end) <= ref_end
                        for chrom, start, end in intervals
                        for ref_chrom, ref_start, ref_end in exon_intervals.get(exon, [])
                    ):
                        classes.add((kind, exon))
            elif any(e.get("exon_ordinal") == exon and e.get("element") == kind.removeprefix("splice_")
                     for e in overlaps):
                classes.add((kind, exon))
        classified.append((row, classes))

    selected = []
    selected_ids = set()
    covered = []
    for key in kinds[:limit]:
        match = next(((row, classes) for row, classes in classified
                      if key in classes and id(row) not in selected_ids), None)
        if match is None:
            continue
        row, _classes = match
        selected.append(row)
        selected_ids.add(id(row))
        covered.append(key)
    if not covered:
        return None, {}
    for row, _classes in classified:
        if len(selected) >= limit:
            break
        if id(row) not in selected_ids:
            selected.append(row)
            selected_ids.add(id(row))
    return selected, {
        "status": "complete", "method": "ranked_with_annotated_physical_splice_class_coverage",
        "selection_scope": "global", "candidate_limit": limit,
        "eligible_count": len(rows), "selected_count": len(selected),
        "unselected_count": len(rows) - len(selected),
        "requested_physical_classes": [f"{kind}:{exon}" for kind, exon in kinds],
        "covered_physical_classes": [f"{kind}:{exon}" for kind, exon in covered],
        "uncovered_physical_classes": [f"{kind}:{exon}" for kind, exon in kinds if (kind, exon) not in covered],
        "evidence_scope": "annotated_genomic_binding_geometry",
    }


def _candidate_row_sequence(row: Dict[str, Any]) -> str:
    payload = provided_inputs._normalize_aso_sequence(row.get("Sequence") or row.get("sequence") or row.get("seq") or "")
    return str(payload.get("sequence") or "").strip().upper()


def _max_contiguous_sequence_overlap(query: str, target: str) -> int:
    query_text = str(query or "").strip().upper()
    target_text = str(target or "").strip().upper()
    if not query_text or not target_text:
        return 0
    if len(query_text) > len(target_text):
        longer, shorter = query_text, target_text
    else:
        longer, shorter = target_text, query_text
    for width in range(len(shorter), 0, -1):
        for start in range(0, len(shorter) - width + 1):
            if shorter[start : start + width] in longer:
                return width
    return 0


def _locus_overlap_bp(span: Optional[Dict[str, Any]], locus: Optional[Dict[str, Any]]) -> Optional[int]:
    if not isinstance(span, dict) or not isinstance(locus, dict):
        return None
    span_chrom = str(span.get("chrom") or span.get("Chrom") or span.get("chr") or "").strip().replace("chr", "")
    locus_chrom = str(locus.get("chrom") or locus.get("Chrom") or locus.get("chr") or "").strip().replace("chr", "")
    span_start = _optional_int(span.get("start") or span.get("Start"))
    span_end = _optional_int(span.get("end") or span.get("End"))
    locus_start = _optional_int(locus.get("start") or locus.get("Start"))
    locus_end = _optional_int(locus.get("end") or locus.get("End"))
    if not span_chrom or not locus_chrom or span_chrom != locus_chrom:
        return None
    if span_start is None or span_end is None or locus_start is None or locus_end is None:
        return None
    return max(0, min(span_end, locus_end) - max(span_start, locus_start) + 1)


def _normalized_generated_candidate_row(row: Dict[str, Any]) -> Dict[str, Any]:
    from ..splice_recommendations import report_recommendation_fields
    sequence_payload = provided_inputs._normalize_aso_sequence(row.get("Sequence") or row.get("sequence") or row.get("seq") or "")
    sequence = str(sequence_payload.get("sequence") or "")
    normalized = {
        **report_recommendation_fields(row),
        "sequence": sequence,
        "reverse_complement_sequence": file_inventory._dna_reverse_complement(sequence) if sequence else "",
        **generated_sequence_fields(row),
        "off_target_exact_count_unit": exact_count_unit(row),
        "length": sequence_payload.get("length"),
        "gc_fraction": sequence_payload.get("gc_fraction"),
        "chrom": set_comparison._candidate_row_chrom(row),
        "start": set_comparison._candidate_row_start(row),
        "end": set_comparison._candidate_row_end(row),
        "strand": row.get("Strand") or row.get("strand") or row.get("Genomic_strand") or row.get("genomic_strand"),
        "site_label": (
            row.get("site_label")
            or row.get("selected_label")
            or row.get("primary_label")
            or row.get("target_site")
            or row.get("route_label")
            or row.get("Name")
            or row.get("name")
            or row.get("shared_context_label")
            or row.get("Region")
            or row.get("region")
        ),
        "job_id": row.get("job_id") or row.get("design_job_id"),
        "program_id": row.get("program_id"),
        "job_label": row.get("job_label"),
        "target_region_label": row.get("target_region_label"),
        "route_label": row.get("route_label") or row.get("selected_label") or row.get("primary_label"),
        "route_rank": row.get("route_rank"),
        "selected_site_kind": row.get("selected_site_kind"),
        "selected_site_position": row.get("selected_site_position"),
        "source_path": row.get("_source_path"),
        "source_modality": set_comparison._candidate_row_source_modality(row),
    }
    passthrough_keys = [
        "role_assignments",
        "gapmer_preservation_assessment",
        "target_accessibility",
        "target_accessibility_min_probability",
        "off_target_screening_status_by_species",
        "Genomic_span_chrom",
        "Genomic_span_start",
        "Genomic_span_end",
        "Genomic_span_length",
        "Genomic_segments",
        "mature_rna_reference",
        "mature_rna_binding",
        "Genomic_chrom",
        "Genomic_start",
        "Genomic_end",
        "Genomic_chrom_2",
        "Genomic_start_2",
        "Genomic_end_2",
        "Times_mapped",
        "isoform_hit_count",
        "Times_mapped_off_target_genes",
        "off_target_gene_count",
        "off_target_transcript_count",
        "off_target_mapping_capped",
        "off_target_mapping_count_lower_bound",
        "off_target_count_status",
        "off_target_search_status",
        "off_target_reference_coverage",
        "off_target_incomplete_reasons",
        "off_target_query_sequence",
        "off_target_query_role",
        "off_target_observed_gene_count",
        "Off_target_expression_sum",
        "Off_target_expression_sum_0mm",
        "Off_target_expression_sum_1mm",
        "Off_target_expression_sum_2mm",
        "Off_target_expression_sum_3mm",
        "Off_target_expression_ratio",
        "Off_target_expression_weighted_risk",
        "Off_target_expression_tissue",
        "Target_gene_expression",
        "Off_target_expression_details",
        "off_target_expression_details",
        "Off_target_gene_ids",
        "Off_target_genes",
        "Off_target_transcript_ids",
        "Off_target_exact_count",
        "Off_target_1mm_count",
        "Off_target_2mm_count",
        "Off_target_3mm_count",
        "Off_target_total_upto_mismatch_count",
        "Off_target_mismatch_budget",
        "Off_target_0mm_positions",
        "Off_target_1mm_positions",
        "Off_target_2mm_positions",
        "Off_target_3mm_positions",
        "off_target_position_convention",
        "off_target_positions_truncated",
        "off_target_position_preview_limit",
        "off_target_search_method",
        "off_target_gene_annotation_status",
        "screening_evidence_source",
        "repeat_hit_count_exact",
        "repeat_hit_count_same_transcript",
        "repeat_hit_count_same_gene",
        "repeat_hit_loci",
        "repeat_risk_class",
        "repeat_risk_reason",
        "Phastcon",
        "PhyloP",
        "cross_species_required",
        "cross_species_pass",
        "cross_species_method",
        "cross_species_matches",
        "cross_species_match_placements",
        "cross_species_missing_reason",
        "cross_species_unavailable_reason",
        "off_target_by_species",
        "off_target_search_provenance_by_species",
        "off_target_expression_by_species",
        "off_target_expression_risk_by_species",
        "worst_species_off_target_gene_count",
        "worst_species_off_target_expression_risk",
        "worst_species_off_target_expression_incomplete",
        "selection_rank",
        "selection_score_components",
    ]
    for key in passthrough_keys:
        if key in row and row.get(key) not in (None, ""):
            normalized[key] = row.get(key)
    reserved = set(normalized) | set(passthrough_keys) | {"Sequence", "sequence", "seq"}
    source_annotations = {
        str(key): value
        for key, value in row.items()
        if not str(key).startswith("_")
        and str(key) not in reserved
        and value not in (None, "")
    }
    if source_annotations:
        normalized["source_annotations"] = source_annotations
    return normalized


def _emit_v2_generated_design_artifacts(run_dir: str, *, review_recommendations=False, retry_recommendations=False) -> Dict[str, Any]:
    if review_recommendations:
        return _build_v2_generated_design_artifacts(run_dir, review_recommendations=True,
                                                     retry_recommendations=retry_recommendations)
    from ..report_build import build_identity, read_receipt, verified_artifacts, write_receipt
    context = stage_control._goal_payload_context(run_dir)
    goal = context.get("structured_goal") or {}
    # The optional model-based OligoAI path has additional runtime dependencies;
    # retain its native execution semantics rather than memoizing them here.
    if (goal.get("intent") == "knockdown"
            or any(program.get("modality") == "gapmer" for program in goal.get("design_programs") or [])):
        return _build_v2_generated_design_artifacts(run_dir)
    candidates, _, _, _ = set_comparison._generated_candidate_sources(run_dir, goal)
    stage_sources = set_comparison._generated_stage_source_paths(run_dir, include_delivered=False)
    output = run_state._write_run_path(run_dir, "generated_aso_set.json")
    dependencies = {path for paths in stage_sources.values() for path in paths
                    if path != run_state._run_path(run_dir, "generated_aso_set.json") and path != output}
    dependencies.update(candidates)
    gapmer_path = set_comparison._canonical_gapmer_candidate_path(run_dir)
    if gapmer_path is not None and gapmer_path.suffix.lower() == ".json":
        dependencies.add(set_comparison._gapmer_unselected_path(gapmer_path))
    dependencies.add(run_state._run_path(run_dir, "tiling", "scored_tiles.json"))
    for results_name in ("gapmer_tiling_results", "tiling_results"):
        filtering = ((context.get("final_payload") or {}).get(results_name) or {}).get("required_evidence_filtering") or {}
        if filtering.get("input_path"):
            dependencies.add(Path(filtering["input_path"]))
    receipt_path = output.with_name("generated_export_receipt.json")
    prior = read_receipt(receipt_path)
    identity = build_identity(context, dependencies, runtime_services._repo_root(), prior)
    reused = verified_artifacts(prior, identity)
    if reused is not None:
        return reused
    artifacts = _build_v2_generated_design_artifacts(run_dir)
    # Remove the new output fields from the identity too, making publication of
    # these same artifact paths idempotent at the next reporting stage.
    completed_identity = build_identity(context, dependencies, runtime_services._repo_root(), {"artifacts": artifacts})
    if identity and completed_identity and all(identity[key] == completed_identity[key] for key in ("inputs", "source_sha256")):
        write_receipt(receipt_path, completed_identity, artifacts)
    return artifacts


def _select_generated_design_panel(rows, structured_goal, *, directory, region_status="complete", persisted=None):
    """Apply the existing typed panel contract to the supplied evidence ordering."""
    eligible_rows = list(rows)
    generated_set_path = Path(directory) / "generated_aso_set.json"
    gapmer_results = {"candidate_selection": persisted or {}}
    global_region_filter = {"status": region_status}
    candidate_limit = _structured_candidate_limit(structured_goal)
    candidate_limit_per_site = _structured_candidate_limit_is_per_site(structured_goal)
    candidate_group_scope = _structured_candidate_group_scope(structured_goal)
    program_candidate_limits = {
        program["program_id"]: limit
        for program in structured_goal.get("design_programs") or []
        if isinstance(program, dict) and program.get("program_id")
        and (limit := _coerce_positive_int(program.get("candidate_limit"))) is not None
    }
    physical_site_groups = []
    if candidate_limit_per_site and candidate_group_scope == "program":
        from ..candidate_minimums import requested_region_minimums
        region_groups = requested_region_minimums(structured_goal)
        if any(group.get("site_scope") == "physical_constraint" for group in region_groups):
            physical_site_groups = region_groups
            candidate_group_scope = "physical_region"
    persisted_candidate_selection = (
        deepcopy(gapmer_results.get("candidate_selection"))
        if isinstance(gapmer_results.get("candidate_selection"), dict)
        else {}
    )
    candidate_selection: Dict[str, Any] = persisted_candidate_selection
    hard_nonoverlap = (structured_goal.get("candidate_selection_policy") == "nonoverlapping_target_sites"
                       or "candidate_minimum_genomic_gap_nt" in structured_goal)
    panel_objectives = structured_goal.get("candidate_panel_objectives")
    hard_minimum = structured_goal.get("candidate_minimum", 1)
    if type(hard_minimum) is not int or hard_minimum < 0:
        hard_minimum = 1
    if (hard_nonoverlap or panel_objectives is not None) and candidate_limit_per_site and not physical_site_groups:
        from ..candidate_minimums import requested_region_minimums
        physical_site_groups = requested_region_minimums(structured_goal)
    from ..design_event_consistency import requested_response_minimums
    response_site_groups = requested_response_minimums(structured_goal)
    if response_site_groups:
        physical_site_groups = [group for group in physical_site_groups
                                if group.get("site_scope") == "physical_constraint"]
        physical_site_groups.extend(response_site_groups)
    if structured_goal.get("candidate_role_selection") is not None:
        from ..role_selection import select_ordered_roles
        role_pool = list(eligible_rows)
        eligible_rows, candidate_selection = select_ordered_roles(
            role_pool, structured_goal, _candidate_binding_intervals_for_exon_annotation,
            region_status=global_region_filter["status"])
        # Preserve all hard-eligible candidates independently of the selected
        # inventory. This is not the complete, possibly failed tiling library.
        pool_path = generated_set_path.with_name("role_selection_eligible_pool.json")
        ensure_run_parent(pool_path)
        pool_path.write_text(json.dumps({"artifact_type": "role_selection_eligible_pool",
            "scope": "after_hard_eligibility_before_ordered_role_selection",
            "row_count": len(role_pool), "rows": role_pool}, ensure_ascii=False, indent=2), encoding="utf-8")
        candidate_selection["eligible_pool_path"] = str(pool_path)
    elif physical_site_groups or hard_nonoverlap or panel_objectives is not None:
        from ..region_panel_selection import select_region_minimum_panel
        ranked_rows = [row for _, row in _sort_generated_candidate_indexed_rows(list(enumerate(eligible_rows)))]
        per_site_limit = _coerce_positive_int(structured_goal.get("candidate_limit_per_site")
                                            or structured_goal.get("per_site_candidate_limit"))
        program_limits = {}
        for program in structured_goal.get("design_programs") or []:
            bounds = [_coerce_positive_int(program.get("candidate_limit"))]
            if ((hard_nonoverlap or panel_objectives is not None)
                    and candidate_limit_per_site and not physical_site_groups):
                bounds.append(per_site_limit)
            bounds = [value for value in bounds if value is not None]
            if program.get("program_id") and bounds:
                program_limits[program["program_id"]] = min(bounds)
        eligible_rows, candidate_selection = select_region_minimum_panel(
            ranked_rows, physical_site_groups,
            (_candidate_binding_intervals_for_exon_annotation if hard_nonoverlap or panel_objectives is not None
             else runtime_services._goal_runtime_module()._tile_row_overlap_intervals),
            global_limit=_coerce_positive_int(structured_goal.get("candidate_limit")),
            per_site_limit=per_site_limit, program_limits=program_limits,
            global_minimum=hard_minimum if hard_nonoverlap or panel_objectives is not None or response_site_groups else 0,
            nonoverlap=hard_nonoverlap,
            minimum_genomic_gap_nt=structured_goal.get("candidate_minimum_genomic_gap_nt", 0),
            panel_objectives=panel_objectives,
            reference_catalog=structured_goal.get("isoform_transcripts") or {},
        )
    elif candidate_limit is not None or candidate_limit_per_site or program_candidate_limits:
        if candidate_group_scope == "physical_region":
            intervals_for_row = runtime_services._goal_runtime_module()._tile_row_overlap_intervals
            eligible_rows = _bind_candidate_physical_site_groups(
                eligible_rows, physical_site_groups, intervals_for_row)
        if candidate_group_scope == "program" or program_candidate_limits:
            from ..candidate_presentation import bind_candidate_program_groups
            eligible_rows = bind_candidate_program_groups(eligible_rows, structured_goal)
        group_limits = {}
        if candidate_group_scope == "program" or program_candidate_limits:
            from ..candidate_presentation import program_group_labels
            labels = program_group_labels(structured_goal)
            group_limits = {labels[program_id]: limit
                            for program_id, limit in program_candidate_limits.items()
                            if program_id in labels}
        program_selection = {}
        if group_limits and candidate_group_scope != "program":
            # Route-scoped limits are additional constraints, not permission to
            # ignore an explicit program bound. Keep the full assessment pool.
            eligible_rows, program_selection = _apply_generated_candidate_limit(
                eligible_rows, candidate_limit=None, per_site=True,
                group_scope="program", group_limits=group_limits,
                diversify=structured_goal.get("candidate_selection_policy") == "diverse_target_sites")
            group_limits = {}
        grouped_selection = candidate_limit_per_site or bool(group_limits)
        scoped_limit = (_coerce_positive_int(structured_goal.get("candidate_limit_per_site")
                        or structured_goal.get("per_site_candidate_limit"))
                        if candidate_limit_per_site else None if group_limits else candidate_limit)
        physical_limit = _coerce_positive_int(structured_goal.get("candidate_limit"))
        physical_rows, physical_selection = (
            _select_physical_splice_coverage(eligible_rows, structured_goal, physical_limit)
            if (physical_limit is not None and candidate_group_scope == "program"
                and not _coerce_positive_int(structured_goal.get("candidate_limit_per_site")
                                             or structured_goal.get("per_site_candidate_limit"))
                and not any(limit < physical_limit for limit in group_limits.values())
                and structured_goal.get("candidate_selection_policy") != "diverse_target_sites")
            else (None, {})
        )
        if physical_rows is not None:
            eligible_rows, candidate_selection = physical_rows, physical_selection
        else:
            eligible_rows, candidate_selection = _apply_generated_candidate_limit(
                eligible_rows,
                candidate_limit=scoped_limit,
                per_site=grouped_selection,
                expected_group_labels=(
                    ([group["group_id"] for group in physical_site_groups]
                     if candidate_group_scope == "physical_region" else
                     _structured_candidate_group_labels(structured_goal, group_scope=candidate_group_scope))
                    if grouped_selection
                    else []
                ),
                group_scope=candidate_group_scope,
                group_limits=group_limits,
                global_candidate_limit=(physical_limit if grouped_selection else None),
                diversify=structured_goal.get("candidate_selection_policy") == "diverse_target_sites",
                candidate_minimum=_coerce_positive_int(structured_goal.get("candidate_minimum")),
            )
        if program_selection:
            candidate_selection = {**program_selection, **candidate_selection,
                "program_limit_selection": program_selection,
                "eligible_count": program_selection["eligible_count"],
                "selected_count": len(eligible_rows),
                "unselected_count": program_selection["eligible_count"] - len(eligible_rows)}
        if persisted_candidate_selection and not candidate_limit_per_site:
            # Re-exporting a previously selected panel must not rewrite its
            # selection method or original eligible/unselected counts.
            export_selection = candidate_selection
            candidate_selection = {**persisted_candidate_selection,
                                   "export_selection": export_selection}
            if export_selection.get("unselected_count"):
                candidate_selection["selected_count"] = len(eligible_rows)
    return eligible_rows, candidate_selection


def _build_v2_generated_design_artifacts(run_dir: str, *, review_recommendations=False, retry_recommendations=False) -> Dict[str, Any]:
    from . import orthologs as ortholog_selection, outcomes as workflow_outcomes
    stage_payload = set_comparison._collect_generated_stage_sets(run_dir)
    stage_sets = stage_payload.get("stage_sets") if isinstance(stage_payload.get("stage_sets"), dict) else {}
    context = stage_control._goal_payload_context(run_dir)
    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    final_payload = context.get("final_payload") if isinstance(context.get("final_payload"), dict) else {}
    if review_recommendations:
        # Resumed runs can arrive here without passing through reference resolution.
        # Publish identity evidence before selection; offline export reuses it.
        from ..exon_nomenclature_context import prepare_goal_exon_nomenclature
        prepare_goal_exon_nomenclature(structured_goal)
        from ..exon_identity_clarification import require_resolved_exon_identities
        require_resolved_exon_identities(structured_goal)
        checkpoint_store._save_goal_payload(run_dir, context.get('payload') or {}, structured_goal, final_payload)
    candidate_rows = set_comparison._collect_generated_candidate_rows(run_dir, structured_goal=structured_goal)
    branches = report_builder._build_branch_outcomes_for_report(structured_goal, final_payload)
    completed_empty = bool(branches) and all(
        branch.get("status") in {"no_candidates_after_constraints", "no_candidates_found"}
        for branch in branches.values() if branch.get("requested"))
    if not candidate_rows and not any(stage_sets.values()) and not completed_empty:
        return {}

    run_path = Path(run_dir)
    generated_set_path = run_state._write_run_path(run_path, "generated_aso_set.json")
    generated_trace_path = run_state._write_run_path(run_path, "generated_filter_trace.json")

    normalized_rows = [_normalized_generated_candidate_row(row) for row in candidate_rows]
    from ..candidate_region_gate import filter_final_rows_by_regions
    normalized_rows, global_region_filter = filter_final_rows_by_regions(
        normalized_rows, structured_goal, runtime_services._goal_runtime_module()._tile_row_overlap_intervals)
    gapmer_results = (
        final_payload.get("gapmer_tiling_results")
        if isinstance(final_payload.get("gapmer_tiling_results"), dict)
        else {}
    )
    steric_results = (
        final_payload.get("tiling_results")
        if isinstance(final_payload.get("tiling_results"), dict)
        else {}
    )
    gapmer_required_filter = (
        gapmer_results.get("required_evidence_filtering")
        if isinstance(gapmer_results.get("required_evidence_filtering"), dict)
        else {}
    )
    steric_required_filter = (
        steric_results.get("required_evidence_filtering")
        if isinstance(steric_results.get("required_evidence_filtering"), dict)
        else {}
    )
    persisted_required_filter = gapmer_required_filter or steric_required_filter
    trace_eligibility_rows = list(normalized_rows)
    required_filter_input_path = str(persisted_required_filter.get("input_path") or "").strip()
    if required_filter_input_path and Path(required_filter_input_path).exists():
        input_rows = set_comparison._load_candidate_rows_from_json(Path(required_filter_input_path))
        if input_rows:
            trace_eligibility_rows = [_normalized_generated_candidate_row(row) for row in input_rows]
    cross_species_required = bool(
        ortholog_selection._cross_species_required(None, structured_goal)
        or (not request_contracts._request_contract_cross_species_optional(structured_goal)
            and any(_coerce_bool(row.get("cross_species_required")) is True for row in normalized_rows))
    )
    cross_species_values = [ortholog_selection._row_cross_species_pass(row) for row in normalized_rows]
    trace_cross_species_values = [ortholog_selection._row_cross_species_pass(row) for row in trace_eligibility_rows]
    unchecked_count = (
        sum(1 for value in trace_cross_species_values if value is None)
        if cross_species_required
        else 0
    )
    failed_cross_species_count = (
        sum(1 for value in trace_cross_species_values if value is False)
        if cross_species_required
        else 0
    )
    requested_cross_species = _requested_species_from_contexts(None, structured_goal)
    if cross_species_required:
        eligible_rows = [
            row for row, passed in zip(normalized_rows, cross_species_values) if passed is True
        ]
    else:
        eligible_rows = list(normalized_rows)
    _annotate_requested_exon_proximity(eligible_rows, structured_goal)
    from ..exon_nomenclature_context import annotate_candidate_exon_identity
    annotate_candidate_exon_identity(eligible_rows, structured_goal)
    from ..chemical_identity import attest_candidate_rows
    from ..candidate_assessment import assess_candidates, write_assessment_artifacts
    assessment_pool = attest_candidate_rows(eligible_rows, structured_goal)
    # Activity belongs to the full assessed library, independent of panel size
    # and selection. The evaluator deduplicates identical model inputs and the
    # runner batches inference; selected copies retain their attached evidence.
    from ..oligoai import evaluate_candidates
    oligoai_evaluation = evaluate_candidates(
        assessment_pool, structured_goal, generated_set_path.parent, runtime=runtime_services._goal_runtime_module(),
        candidate_scope="assessed_pool_before_panel_selection")
    assessment_pool = assess_candidates(assessment_pool, structured_goal)
    eligible_rows = [row for row in assessment_pool if row["candidate_assessment"]["selection_eligible"]]
    eligible_rows = [row for _, row in _sort_generated_candidate_indexed_rows(list(enumerate(eligible_rows)))]
    from ..shortlist_evidence import review_request
    from ..shortlist_review import recommend_panel
    eligible_rows, candidate_selection, recommendation_review = recommend_panel(
        assessment_pool, structured_goal, generated_set_path.parent,
        request_text=review_request(run_dir, context),
        select_panel=lambda rows, goal: _select_generated_design_panel(
            rows, goal, directory=generated_set_path.parent,
            region_status=global_region_filter["status"],
            persisted=gapmer_results.get("candidate_selection")),
        allow_model_calls=review_recommendations, retry_failed=retry_recommendations,
        skip_shortlist=(final_payload.get("execution_options") or {}).get("skip_shortlist") is True)
    persisted_total_count = persisted_required_filter.get("total_count")
    unfiltered_row_count = int(
        persisted_total_count
        if persisted_total_count is not None
        else len(trace_eligibility_rows)
    )
    passing_cross_species_count = (
        sum(1 for value in trace_cross_species_values if value is True)
        if cross_species_required
        else len(normalized_rows)
    )
    excluded_row_count = (
        max(0, unfiltered_row_count - passing_cross_species_count)
        if cross_species_required
        else max(0, len(normalized_rows) - len(eligible_rows))
    )
    eligibility_filters = [
        {
            "name": "cross_species_exact_match",
            "required": cross_species_required,
            "status": (
                str(persisted_required_filter.get("status") or "").strip()
                or ("incomplete" if unchecked_count else "complete" if cross_species_required else "not_required")
            ),
            "total_count": unfiltered_row_count,
            "checked_count": int(
                persisted_required_filter.get("checked_count")
                if persisted_required_filter.get("checked_count") is not None
                else (len(trace_eligibility_rows) - unchecked_count if cross_species_required else 0)
            ),
            "passing_count": int(
                persisted_required_filter.get("passing_count")
                if persisted_required_filter.get("passing_count") is not None
                else passing_cross_species_count
            ),
            "failed_count": int(
                persisted_required_filter.get("failed_count")
                if persisted_required_filter.get("failed_count") is not None
                else failed_cross_species_count
            ),
            "unchecked_count": int(
                persisted_required_filter.get("unchecked_count")
                if persisted_required_filter.get("unchecked_count") is not None
                else unchecked_count
            ),
            "requested_species": requested_cross_species,
            "species_status": deepcopy(persisted_required_filter.get("species_status") or {}),
            "species_errors": deepcopy(persisted_required_filter.get("species_errors") or {}),
            "verified_no_ortholog_species": list(
                persisted_required_filter.get("verified_no_ortholog_species") or []
            ),
        }
    ]
    unique_sequences = {
        str(row.get("sequence") or "").strip().upper()
        for row in eligible_rows
        if str(row.get("sequence") or "").strip()
    }
    from ..chemical_identity import attest_candidate_rows, write_native_chemistry_exports
    eligible_rows = attest_candidate_rows(eligible_rows, structured_goal)
    generated_set_payload = {
        "artifact_type": "generated_aso_set",
        "run_dir": run_dir,
        "row_count": len(eligible_rows),
        "unfiltered_row_count": unfiltered_row_count,
        "excluded_row_count": excluded_row_count,
        "unique_sequence_count": len(unique_sequences),
        "rows": eligible_rows,
        "eligibility_filters": eligibility_filters,
        "global_region_filter": global_region_filter,
        "sources": stage_payload.get("sources") if isinstance(stage_payload.get("sources"), dict) else {},
    }
    generated_set_payload["recommendation_review"] = recommendation_review
    if oligoai_evaluation:
        generated_set_payload["oligoai_evaluation"] = oligoai_evaluation
    if completed_empty:
        generated_set_payload["empty_search_outcomes"] = deepcopy(branches)
    if candidate_selection:
        generated_set_payload["candidate_selection"] = candidate_selection
    from ..binding_region_reports import memberships, physical_splice_element_overlaps
    from ..candidate_presentation import molecule_key
    intervals_for_row = runtime_services._goal_runtime_module()._tile_row_overlap_intervals
    for row in eligible_rows:
        row["binding_intervals_bed0_half_open"] = intervals_for_row(row, output_space="genomic")
        row["binding_region_membership"] = memberships(row, structured_goal, intervals_for_row)
        row["physical_splice_elements"] = physical_splice_element_overlaps(
            row["binding_intervals_bed0_half_open"], structured_goal.get("isoform_transcripts")
        )
        if row.get("selected_site_position") is not None:
            annotations = row.get("source_annotations") or {}
            row["predicted_response_site"] = {
                "chrom": row.get("selected_site_chrom") or annotations.get("selected_site_chrom"),
                "position": row["selected_site_position"], "site_kind": row.get("selected_site_kind"),
                "coordinate_system": "1based_inclusive", "role": "scored_splice_response_site",
            }
    generated_set_payload["distinct_molecule_count"] = len({molecule_key(row) for row in eligible_rows})
    ensure_run_parent(generated_set_path)
    from ..artifact_io import write_json
    from ..design_qualification import qualify_panel
    qualification = qualify_panel(structured_goal, assessment_pool, eligible_rows, candidate_selection)
    qualification_path = generated_set_path.with_name("design_qualification.json")
    write_json(qualification_path, qualification)
    generated_set_payload["design_qualification_json"] = str(qualification_path)
    write_json(generated_set_path, generated_set_payload)

    # The delivered selected inventory is the authoritative final membership;
    # earlier scored pools can contain candidates that were not selected.
    stage_sets['final_output'] = unique_sequences
    stage_payload.setdefault('sources', {})['final_output'] = [str(generated_set_path)]

    union_sequences: Set[str] = set()
    for sequences in stage_sets.values():
        if isinstance(sequences, set):
            union_sequences.update(str(item).strip().upper() for item in sequences if str(item).strip())
    trace_rows: List[Dict[str, Any]] = []
    eligibility_by_sequence = {
        str(row.get("sequence") or "").strip().upper(): ortholog_selection._row_cross_species_pass(row)
        for row in trace_eligibility_rows
        if str(row.get("sequence") or "").strip()
    }
    for sequence in sorted(union_sequences):
        entry = {"sequence": sequence, "comparison_sequence": sequence}
        trace = workflow_outcomes._sequence_stage_trace(entry, stage_sets, stage_sources=stage_payload.get('sources'))
        cross_species_pass = eligibility_by_sequence.get(sequence)
        exclusion_reasons: List[str] = []
        if cross_species_required and cross_species_pass is False:
            exclusion_reasons.append("cross_species_exact_match_failed")
        elif cross_species_required and cross_species_pass is None and sequence in eligibility_by_sequence:
            exclusion_reasons.append("cross_species_exact_match_unchecked")
        trace_rows.append(
            {
                "sequence": sequence,
                **trace,
                "eligible": not exclusion_reasons and trace.get("terminal_status") == "final_output",
                "cross_species_pass": cross_species_pass,
                "exclusion_reasons": exclusion_reasons,
            }
        )
    generated_trace_payload = {
        "artifact_type": "generated_filter_trace",
        "run_dir": run_dir,
        "row_count": len(trace_rows),
        "rows": trace_rows,
        "sources": stage_payload.get("sources") if isinstance(stage_payload.get("sources"), dict) else {},
    }
    ensure_run_parent(generated_trace_path)
    write_json(generated_trace_path, generated_trace_payload)
    from aso_agents.design_delivery import write_design_panel
    panel_artifacts = write_design_panel(generated_set_payload, structured_goal, generated_set_path.parent)
    chemistry_artifacts = write_native_chemistry_exports(eligible_rows, generated_set_path.parent)
    assessment_artifacts = write_assessment_artifacts(assessment_pool, eligible_rows, structured_goal, generated_set_path.parent, review=recommendation_review)
    write_layout_manifest(run_path)
    return {
        "generated_aso_set_json": str(generated_set_path),
        "generated_filter_trace_json": str(generated_trace_path),
        "design_qualification_json": str(qualification_path),
        **({"role_selection_eligible_pool_json": candidate_selection["eligible_pool_path"]}
           if candidate_selection.get("eligible_pool_path") else {}),
        **panel_artifacts,
        **chemistry_artifacts,
        **assessment_artifacts,
        **({"oligoai_evaluation": oligoai_evaluation,
            "oligoai_evaluation_json": oligoai_evaluation["artifact_json"],
            "oligoai_predictions_csv": oligoai_evaluation["artifact_csv"]} if oligoai_evaluation else {}),
        **({"oligoai_activity_ranking_csv": oligoai_evaluation["activity_ranking_csv"]}
           if oligoai_evaluation.get("activity_ranking_csv") else {}),
    }


def _publish_generated_artifacts(structured_goal, final_payload, artifacts):
    """Publish computed results without replacing canonical request settings."""
    from ..goal_contract import canonical_structured_goal_schema
    request_fields = canonical_structured_goal_schema()["properties"]
    final_payload.update(deepcopy(artifacts))
    structured_goal.update({key: deepcopy(value) for key, value in artifacts.items()
                            if key not in request_fields})


def _load_generated_set_payload(path_text: Any) -> Dict[str, Any]:
    path_value = str(path_text or "").strip()
    if not path_value:
        return {}
    path = Path(path_value).expanduser()
    if not path.exists() or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _requested_species_from_contexts(
    task_context: Optional[Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]],
) -> List[str]:
    species_values: List[Any] = []
    for source in (task_context, structured_goal):
        if not isinstance(source, dict):
            continue
        raw_species = source.get("species")
        if isinstance(raw_species, list):
            species_values.extend(raw_species)
        elif raw_species not in (None, ""):
            species_values.append(raw_species)
        for target in source.get("species_targets") or []:
            if isinstance(target, dict) and target.get("species") not in (None, ""):
                species_values.append(target["species"])
        constraints = source.get("constraints") if isinstance(source.get("constraints"), dict) else {}
        for container in (source, constraints):
            for field in (
                "cross_species_requirement",
                "cross_species_conservation",
                "cross_species_exact_match",
            ):
                cross = container.get(field)
                if isinstance(cross, dict):
                    for key in (
                        "species",
                        "species_pair",
                        "species_set",
                        "organisms",
                        "reference_species",
                        "match_species",
                        "target_species",
                        "species_required_match",
                    ):
                        value = cross.get(key)
                        if isinstance(value, list):
                            species_values.extend(value)
                        elif value not in (None, ""):
                            species_values.append(value)
                elif isinstance(cross, list):
                    species_values.extend(cross)
        filters = source.get("filters") if isinstance(source.get("filters"), list) else []
        for filter_entry in filters:
            if not isinstance(filter_entry, dict):
                continue
            kind = str(filter_entry.get("kind") or "").strip().lower()
            if not kind.startswith("cross_species"):
                continue
            for key in (
                "species",
                "species_pair",
                "reference_species",
                "match_species",
                "target_species",
                "species_required_match",
            ):
                value = filter_entry.get(key)
                if isinstance(value, list):
                    species_values.extend(value)
                elif value not in (None, ""):
                    species_values.append(value)
    normalized: List[str] = []
    for value in species_values:
        try:
            species_key = normalize_requested_species(value)
        except Exception:
            species_key = str(value or "").strip().lower()
        if species_key and species_key not in normalized:
            normalized.append(species_key)
    return normalized
