"""Attach site coordinates and context to route candidates."""

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    jobs as design_jobs, programs as program_rules, runtime as runtime_services, state as run_state,
)
from .runtime import _coerce_positive_int
from aso_agents.splice_safeguards import neighborhood_guard_sites


def _routing_job_paths(job: Dict[str, Any], run_dir: str) -> Dict[str, str]:
    job_id = str(job.get("job_id") or "").strip() or "routing_job"
    job_root = str(job.get("output_dir") or str(run_state._write_run_path(run_dir, "steric_jobs", job_id))).strip()
    routes_dir = os.path.join(job_root, "strategy_routes")
    debug_dir = os.path.join(job_root, "strategy_router_debug")
    summary_path = os.path.join(job_root, "strategy_router_summary.json")
    return {
        "job_root": job_root,
        "routes_dir": routes_dir,
        "debug_dir": debug_dir,
        "summary_path": summary_path,
    }


def _routing_candidate_direction(entry: Dict[str, Any]) -> str:
    if not isinstance(entry, dict):
        return ""
    for key in ("decision_direction", "delta_direction"):
        direction = str(entry.get(key) or "").strip().lower()
        if direction in {"increase", "decrease"}:
            return direction
    return ""


def _routing_candidate_label(entry: Dict[str, Any], runtime: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    canonical = str(entry.get("canonical_label") or "").strip()
    if canonical:
        return canonical
    canonical_fn = getattr(runtime, "_canonical_site_label", None)
    if callable(canonical_fn):
        try:
            canonical = str(canonical_fn(entry) or "").strip()
        except Exception:
            canonical = ""
        if canonical:
            return canonical
    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    position = entry.get("position")
    if site_kind in {"acceptor", "donor"} and isinstance(position, int):
        return f"{site_kind}@{int(position)}"
    return ""


def _merge_routing_site_context(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base) if isinstance(base, dict) else {}
    if not isinstance(extra, dict):
        return merged
    for key in (
        "chrom",
        "position",
        "site",
        "site_kind",
        "strand",
        "canonical_label",
        "label_hint",
        "uniqueness",
        "delta_direction",
        "conflict_between_objectives",
        "shared_with_beneficial",
        "unique_to_pathogenic",
        "unique_to_beneficial",
        "covers_all_isoforms",
        "all_coding",
    ):
        if merged.get(key) in (None, "", [], {}):
            value = extra.get(key)
            if value not in (None, "", [], {}):
                merged[key] = value
    for key in (
        "present_in",
        "absent_in",
        "beneficial_isoforms",
        "pathogenic_isoforms",
        "neutral_isoforms",
    ):
        values: List[str] = []
        for source in (merged.get(key), extra.get(key)):
            if not isinstance(source, list):
                continue
            values.extend(str(item).strip() for item in source if str(item).strip())
        if values:
            merged[key] = list(dict.fromkeys(values))
    exon_indices: Dict[str, Any] = {}
    for source in (merged.get("exon_indices"), extra.get("exon_indices")):
        if not isinstance(source, dict):
            continue
        for iso_label, exon_idx in source.items():
            text = str(iso_label or "").strip()
            if not text or text in exon_indices:
                continue
            exon_indices[text] = exon_idx
    if exon_indices:
        merged["exon_indices"] = exon_indices
    delta_per_isoform: Dict[str, Any] = {}
    for source in (merged.get("delta_per_isoform"), extra.get("delta_per_isoform")):
        if not isinstance(source, dict):
            continue
        for iso_label, direction in source.items():
            text = str(iso_label or "").strip()
            if not text or text in delta_per_isoform:
                continue
            delta_per_isoform[text] = direction
    if delta_per_isoform:
        merged["delta_per_isoform"] = delta_per_isoform
    return merged


def _build_route_site_context_lookup(structured_goal: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return {}
    runtime = runtime_services._goal_runtime_module()
    lookup: Dict[str, Dict[str, Any]] = {}
    sources: List[Any] = [
        structured_goal.get("routing_local_steric_site_candidates"),
        structured_goal.get("routing_local_splice_site_plan"),
        structured_goal.get("steric_site_candidates"),
    ]
    strategy_analysis = structured_goal.get("splice_strategy_analysis")
    if isinstance(strategy_analysis, dict):
        context_payload = strategy_analysis.get("context_payload")
        if isinstance(context_payload, dict):
            sources.extend(
                [
                    context_payload.get("steric_site_candidates"),
                    context_payload.get("unique_splice_sites"),
                    context_payload.get("shared_splice_sites"),
                    context_payload.get("splice_site_plan"),
                ]
            )
    sources.extend(
        [
            structured_goal.get("splice_site_plan"),
            neighborhood_guard_sites(structured_goal,
                (structured_goal.get("routing_local_splice_site_plan") or structured_goal.get("splice_site_plan") or [])),
        ]
    )
    for source in sources:
        if not isinstance(source, list):
            continue
        for entry in source:
            if not isinstance(entry, dict):
                continue
            label = _routing_candidate_label(entry, runtime)
            if not label:
                continue
            existing = lookup.get(label) or {}
            lookup[label] = _merge_routing_site_context(existing, entry)
    return lookup


def _routing_site_annotation(entry: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        return {}
    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    position = entry.get("position")
    present_in = [str(item).strip() for item in (entry.get("present_in") or []) if str(item).strip()]
    absent_in = [str(item).strip() for item in (entry.get("absent_in") or []) if str(item).strip()]
    exon_indices = entry.get("exon_indices") if isinstance(entry.get("exon_indices"), dict) else {}
    transcript_exon_labels: List[str] = []
    exon_index_pairs: List[str] = []
    for iso_label, exon_idx in exon_indices.items():
        iso_text = str(iso_label or "").strip()
        if not iso_text:
            continue
        try:
            exon_int = int(exon_idx)
        except Exception:
            transcript_exon_labels.append(iso_text)
            exon_index_pairs.append(f"{iso_text}:{exon_idx}")
            continue
        transcript_exon_labels.append(f"{iso_text}:exon{exon_int}")
        exon_index_pairs.append(f"{iso_text}:{exon_int}")
    annotation: Dict[str, Any] = {
        "site_kind": site_kind,
        "selected_site_kind": site_kind,
        "selected_present_in_transcripts": present_in,
        "selected_absent_in_transcripts": absent_in,
        "selected_exon_indices": exon_indices,
        "selected_transcript_exon_labels": transcript_exon_labels,
        "selected_exon_index_pairs": exon_index_pairs,
    }
    if isinstance(position, int):
        annotation["position"] = int(position)
        annotation["selected_site_position"] = int(position)
    canonical_exon_labels = sorted(
        {
            int(value)
            for value in exon_indices.values()
            if isinstance(value, int)
        }
    )
    if len(canonical_exon_labels) == 1:
        annotation["exon_label"] = canonical_exon_labels[0]
    chrom = str(entry.get("chrom") or "").strip()
    if chrom:
        annotation["selected_site_chrom"] = chrom
    strand = str(entry.get("strand") or "").strip()
    if strand:
        annotation["selected_site_strand"] = strand
    return annotation


def _annotate_route_json_with_site_context(
    *,
    json_path: str,
    structured_goal: Dict[str, Any],
) -> None:
    path = Path(str(json_path or "").strip())
    if not path.exists():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(payload, dict):
        return
    lookup = _build_route_site_context_lookup(structured_goal)
    if not lookup:
        return

    changed = False

    def _apply_to_target(target: Dict[str, Any], *, prefix: str = "") -> None:
        nonlocal changed
        if not isinstance(target, dict):
            return
        label = str(target.get("label") or target.get("selected_label") or "").strip()
        if not label:
            return
        context = lookup.get(label)
        if not isinstance(context, dict):
            return
        annotation = _routing_site_annotation(context)
        from ..splice_reference_scope import scoped_splice_evidence
        evidence = scoped_splice_evidence({key: deepcopy(context[key]) for key in (
            "present_in", "absent_in", "uniqueness", "covers_all_isoforms") if key in context}, context, structured_goal)
        annotation.update({key: deepcopy(evidence.get(key)) for key in (
            "reference_scope", "selected_transcript_context", "shared_with_beneficial",
            "conflict_between_objectives")})
        reference = evidence["reference_scope"]
        if reference.get("compared_transcript_ids"):
            annotation["selected_present_in_transcripts"] = reference["present_in"]
            annotation["selected_absent_in_transcripts"] = reference["absent_in"]
        annotation["route_interpretation"] = (
            "Site-direction predictions; whole-isoform abundance effects and sparing of shared beneficial isoforms remain unestablished."
            if evidence.get("shared_with_beneficial") else
            "Site-direction predictions; cellular activity and whole-isoform abundance effects remain unestablished.")
        for key, value in annotation.items():
            target_key = f"{prefix}{key}" if prefix else key
            if target.get(target_key) == value:
                continue
            target[target_key] = deepcopy(value)
            changed = True

    primary_targets = payload.get("primary_targets")
    if isinstance(primary_targets, list):
        for target in primary_targets:
            _apply_to_target(target)

    def _annotate_guard(guard: Dict[str, Any]) -> None:
        nonlocal changed
        if not isinstance(guard, dict):
            return
        _apply_to_target(guard)
        uncovered = [direction for direction, field in (
            ("increase", "max_increase"), ("decrease", "max_decrease"))
            if guard.get("max_abs_delta") is None and guard.get(field) is None]
        annotations = {"unbounded_directions": uncovered,
            "assessment_scope": "Only configured site-perturbation bounds are assessed; a pass does not establish whole-isoform sparing or assess unbounded directions."}
        for key, value in annotations.items():
            if guard.get(key) != value:
                guard[key] = value
                changed = True

    for guard in payload.get("safeguards") or []:
        _annotate_guard(guard)

    rows = payload.get("rows")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            selected_label = str(row.get("selected_label") or "").strip()
            if selected_label:
                temp_target = {"label": selected_label}
                _apply_to_target(temp_target)
                for key, value in temp_target.items():
                    if key == "label":
                        continue
                    if row.get(key) == value:
                        continue
                    row[key] = deepcopy(value)
                    changed = True
            row_primary_targets = row.get("primary_targets")
            if isinstance(row_primary_targets, list):
                for target in row_primary_targets:
                    _apply_to_target(target)
            for guard in row.get("safeguard_report") or []:
                _annotate_guard(guard)

    canonical_routes: List[Dict[str, Any]] = []
    if isinstance(primary_targets, list):
        for target in primary_targets:
            if not isinstance(target, dict):
                continue
            route = {
                key: deepcopy(target.get(key))
                for key in (
                    "label",
                    "direction",
                    "site_kind",
                    "position",
                    "exon_label",
                )
                if target.get(key) not in (None, "", [], {})
            }
            if route.get("label") and route.get("direction"):
                canonical_routes.append(route)
    if canonical_routes and payload.get("routes") != canonical_routes:
        payload["routes"] = canonical_routes
        changed = True

    if not changed:
        return
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _routing_region_rows_overlap(entry: Dict[str, Any], region_rows: List[List[Any]]) -> bool:
    if not isinstance(entry, dict) or not region_rows:
        return False
    def _chrom_aliases(chrom_value: Any) -> Set[str]:
        text = str(chrom_value or "").strip()
        if not text:
            return set()
        aliases = {text}
        if text.lower().startswith("chr"):
            aliases.add(text[3:])
        else:
            aliases.add(f"chr{text}")
        return {alias for alias in aliases if alias}

    chrom = str(entry.get("chrom") or "").strip()
    position = entry.get("position")
    if not chrom or not isinstance(position, int):
        return False
    chrom_aliases = _chrom_aliases(chrom)
    for row in design_jobs._normalize_region_rows(region_rows):
        row_chrom = str(row[0] or "").strip()
        row_aliases = _chrom_aliases(row_chrom)
        if not (chrom_aliases & row_aliases):
            continue
        try:
            start0 = int(row[1])
            end_bp = int(row[2])
        except Exception:
            continue
        if start0 < int(position) <= end_bp:
            return True
    return False


def _job_candidate_site_labels(job: Dict[str, Any]) -> Set[str]:
    labels: Set[str] = set()
    routing_sources = []
    for source in (
        job.get("routing_candidate_sites"),
        (job.get("selection_meta") or {}).get("routing_candidate_sites") if isinstance(job.get("selection_meta"), dict) else None,
    ):
        if isinstance(source, list):
            routing_sources.append(source)
    if routing_sources:
        for source in routing_sources:
            for item in source:
                text = str(item or "").strip()
                if text:
                    labels.add(text)
        return labels
    for source in (
        job.get("candidate_sites"),
        (job.get("selection_meta") or {}).get("candidate_sites") if isinstance(job.get("selection_meta"), dict) else None,
    ):
        if not isinstance(source, list):
            continue
        for item in source:
            text = str(item or "").strip()
            if text:
                labels.add(text)
    window_summaries = job.get("window_summaries")
    if not isinstance(window_summaries, list) and isinstance(job.get("selection_meta"), dict):
        window_summaries = job["selection_meta"].get("window_summaries")
    if isinstance(window_summaries, list):
        for window in window_summaries:
            if not isinstance(window, dict):
                continue
            for item in window.get("site_labels") or []:
                text = str(item or "").strip()
                if text:
                    labels.add(text)
    return labels


def _routing_job_requested_site_kind(job: Dict[str, Any]) -> str:
    inferred = program_rules._infer_design_program_site_kind(job)
    return inferred if inferred in {"acceptor", "donor"} else ""


def _routing_entry_site_kind(entry: Dict[str, Any]) -> str:
    if not isinstance(entry, dict):
        return ""
    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    return site_kind if site_kind in {"acceptor", "donor"} else ""


def _routing_entry_source_direction(entry: Dict[str, Any]) -> str:
    if not isinstance(entry, dict):
        return ""
    for key in ("source_delta_direction", "delta_direction"):
        direction = str(entry.get(key) or "").strip().lower()
        if direction:
            return direction
    return ""


def _routing_entry_is_direct_route_target(entry: Dict[str, Any]) -> bool:
    return _routing_entry_source_direction(entry) in {"increase", "decrease"}


def _prefer_direct_requested_route_entries(
    entries: List[Dict[str, Any]],
    requested_site_kind: str,
) -> List[Dict[str, Any]]:
    if requested_site_kind not in {"acceptor", "donor"} or not isinstance(entries, list) or not entries:
        return entries
    direct_entries = [
        entry
        for entry in entries
        if isinstance(entry, dict)
        if _routing_entry_site_kind(entry) in {"", requested_site_kind}
        if _routing_entry_is_direct_route_target(entry)
    ]
    return direct_entries or entries


def _splice_entry_has_route_signal(entry: Dict[str, Any]) -> bool:
    if not isinstance(entry, dict):
        return False
    direction = str(entry.get("delta_direction") or "").strip().lower()
    if direction in {"increase", "decrease"}:
        return True
    delta_per_isoform = entry.get("delta_per_isoform")
    if isinstance(delta_per_isoform, dict):
        directions = {
            str(value or "").strip().lower()
            for value in delta_per_isoform.values()
            if str(value or "").strip().lower() in {"increase", "decrease"}
        }
        if len(directions) >= 2:
            return True
    return False


def _splice_plan_objectives_from_goal(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    source = structured_goal.get("splice_isoform_objectives")
    direction_key = "desired_abundance"
    if not isinstance(source, list) or not source:
        source = structured_goal.get("evaluation_targets")
        direction_key = "desired_delta"
    objectives: List[Dict[str, Any]] = []
    for item in source if isinstance(source, list) else []:
        if not isinstance(item, dict):
            continue
        label = str(
            item.get("isoform_label")
            or item.get("transcript_id")
            or ""
        ).strip()
        direction = str(item.get(direction_key) or "").strip().lower()
        if direction not in {"increase", "decrease"}:
            direction = ""
        if not label and not direction:
            continue
        objective = dict(item)
        if label:
            objective["isoform_label"] = label
        if direction:
            objective["desired_abundance"] = direction
        objectives.append(objective)
    return objectives


def _repair_splice_site_plan_from_resolved_isoforms(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    existing_plan = structured_goal.get("splice_site_plan")
    if isinstance(existing_plan, list) and existing_plan:
        return existing_plan

    isoform_transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    if not isoform_transcripts:
        return []

    try:
        runtime = runtime_services._goal_runtime_module()
    except Exception:
        return []

    if structured_goal.get("explicit_splice_targets"):
        explicit_context_builder = getattr(runtime, "_ensure_explicit_splice_target_context", None)
        if callable(explicit_context_builder):
            try:
                explicit_context_builder(structured_goal, {})
            except Exception:
                pass
            isoform_transcripts = (
                structured_goal.get("isoform_transcripts")
                if isinstance(structured_goal.get("isoform_transcripts"), dict)
                else isoform_transcripts
            )

    compute_splice_plan = getattr(runtime, "_compute_splice_site_plan", None)
    if not callable(compute_splice_plan):
        return []
    objectives = _splice_plan_objectives_from_goal(structured_goal)
    try:
        repaired_plan, repaired_comparisons = compute_splice_plan(
            objectives,
            isoform_transcripts,
            structured_goal,
        )
    except Exception:
        return []
    if not isinstance(repaired_plan, list) or not repaired_plan:
        return []
    structured_goal["splice_site_plan"] = repaired_plan
    if isinstance(repaired_comparisons, list):
        structured_goal["splice_site_comparisons"] = repaired_comparisons
    return repaired_plan


def _explicit_splice_targets_have_coordinates(structured_goal: Any) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    raw_targets = structured_goal.get("explicit_splice_targets")
    targets = raw_targets if isinstance(raw_targets, list) else [raw_targets] if isinstance(raw_targets, dict) else []
    for target in targets:
        if not isinstance(target, dict):
            continue
        if not str(target.get("chrom") or "").strip():
            continue
        start = _coerce_positive_int(target.get("start"))
        end = _coerce_positive_int(target.get("end"))
        if start is not None and end is not None and start != end:
            return True
    return False


def _structured_goal_has_user_transcript_scope(structured_goal: Any) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    transcript_lock = structured_goal.get("transcript_lock")
    if isinstance(transcript_lock, dict) and str(transcript_lock.get("value") or "").strip():
        return True
    for key in ("transcript_id", "target_transcript_id", "reference_transcript_id", "requested_isoform_labels"):
        value = structured_goal.get(key)
        if isinstance(value, str) and re.search(r"\bENST\d+", value, flags=re.IGNORECASE):
            return True
        if isinstance(value, list) and any(re.search(r"\bENST\d+", str(item), flags=re.IGNORECASE) for item in value):
            return True
    for field in ("splice_isoform_objectives", "site_direction_hints", "design_programs",
                  "evaluation_targets", "explicit_splice_targets"):
        entries = structured_goal.get(field)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for key in ("transcript_id", "reference_transcript_id", "isoform_label",
                        "from_transcript_id", "to_transcript_id"):
                if re.search(r"\b(?:ENS[A-Z]*T|NM_|NR_)\d+", str(entry.get(key) or ""), flags=re.IGNORECASE):
                    return True
    return False


def _seed_explicit_coordinate_splice_resolution(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    runtime: Optional[Any] = None,
) -> Dict[str, Any]:
    if not _explicit_splice_targets_have_coordinates(structured_goal):
        return {}
    if _structured_goal_has_user_transcript_scope(structured_goal):
        return {}
    runtime = runtime or runtime_services._goal_runtime_module()
    explicit_context_builder = getattr(runtime, "_ensure_explicit_splice_target_context", None)
    if callable(explicit_context_builder):
        try:
            explicit_context_builder(structured_goal, final_payload)
        except Exception:
            pass
    isoform_transcripts = (
        structured_goal.get("isoform_transcripts")
        if isinstance(structured_goal.get("isoform_transcripts"), dict)
        else {}
    )
    compute_splice_plan = getattr(runtime, "_compute_splice_site_plan", None)
    if not callable(compute_splice_plan):
        return {}
    try:
        splice_plan, splice_comparisons = compute_splice_plan(
            _splice_plan_objectives_from_goal(structured_goal),
            isoform_transcripts,
            structured_goal,
        )
    except Exception:
        return {}
    if not isinstance(splice_plan, list) or not splice_plan:
        return {}
    structured_goal["splice_site_plan"] = splice_plan
    final_payload["splice_site_plan"] = deepcopy(splice_plan)
    if isinstance(splice_comparisons, list):
        structured_goal["splice_site_comparisons"] = splice_comparisons
        final_payload["splice_site_comparisons"] = deepcopy(splice_comparisons)

    result: Dict[str, Any] = {
        "splice_site_plan": splice_plan,
        "resolved_transcript_strategy": {
            "mode": "explicit_coordinate_splice_target",
            "source": str(structured_goal.get("explicit_splice_targets_source") or "explicit_splice_targets"),
            "requires_transcript_scope": False,
        },
    }
    if isinstance(splice_comparisons, list):
        result["splice_site_comparisons"] = splice_comparisons
    if isoform_transcripts:
        final_payload["isoform_transcripts"] = deepcopy(isoform_transcripts)
        result["isoform_transcripts"] = deepcopy(isoform_transcripts)

    compute_steric_regions = getattr(runtime, "_compute_steric_regions", None)
    if callable(compute_steric_regions):
        try:
            steric_regions = compute_steric_regions(splice_plan, isoform_transcripts, structured_goal)
            if not steric_regions:
                steric_regions = compute_steric_regions([], isoform_transcripts, structured_goal)
        except Exception:
            steric_regions = None
        if isinstance(steric_regions, dict) and steric_regions:
            structured_goal["steric_regions"] = steric_regions
            final_payload["steric_regions"] = deepcopy(steric_regions)
            result["steric_regions"] = steric_regions

    notes = final_payload.setdefault("isoform_resolution_notes", {})
    if isinstance(notes, dict):
        notes["explicit_coordinate_splice_target"] = {
            "status": "seeded",
            "splice_site_count": len(splice_plan),
            "requires_transcript_scope": False,
        }
    return result


def _effective_routing_splice_site_plan(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    local_plan = structured_goal.get("routing_local_splice_site_plan")
    if isinstance(local_plan, list) and local_plan:
        return local_plan
    full_plan = structured_goal.get("splice_site_plan")
    return full_plan if isinstance(full_plan, list) and full_plan else []


def _job_scoped_routing_entries(
    entries: List[Dict[str, Any]],
    job: Dict[str, Any],
    runtime: Any,
) -> List[Dict[str, Any]]:
    if not isinstance(entries, list) or not entries:
        return []
    region_rows = design_jobs._normalize_region_rows(job.get("region_rows"))
    candidate_labels = _job_candidate_site_labels(job)
    requested_site_kind = _routing_job_requested_site_kind(job)

    label_matches: List[Dict[str, Any]] = []
    overlap_matches: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
        if requested_site_kind and entry_kind and entry_kind != requested_site_kind:
            continue
        if candidate_labels:
            primary_label = _routing_candidate_label(entry, runtime)
            if primary_label in candidate_labels:
                label_matches.append(entry)
        if region_rows and _routing_region_rows_overlap(entry, region_rows):
            overlap_matches.append(entry)

    if candidate_labels and region_rows:
        overlap_ids = {id(entry) for entry in overlap_matches}
        intersected = [entry for entry in label_matches if id(entry) in overlap_ids]
        if intersected:
            return _prefer_direct_requested_route_entries(intersected, requested_site_kind)
    if label_matches:
        return _prefer_direct_requested_route_entries(label_matches, requested_site_kind)
    if overlap_matches:
        return _prefer_direct_requested_route_entries(overlap_matches, requested_site_kind)
    if not candidate_labels and not region_rows:
        filtered: List[Dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            entry_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
            if requested_site_kind and entry_kind and entry_kind != requested_site_kind:
                continue
            filtered.append(entry)
        return _prefer_direct_requested_route_entries(filtered, requested_site_kind)
    return []


def _goal_for_routing_job(
    *,
    structured_goal: Dict[str, Any],
    job: Dict[str, Any],
) -> Dict[str, Any]:
    from . import route_planning
    job_goal = deepcopy(structured_goal) if isinstance(structured_goal, dict) else {}
    if not isinstance(job_goal, dict):
        return {}

    # A resumed job can retain its original annotation index after the user
    # selects a different physical exon. Resolve the copy before scoping sites.
    instruction = (job_goal.get("transcript_rule_resolution") or {}).get("numbering_instruction") or {}
    if instruction.get("ordinal_confirmation"):
        from ..transcript_rules import bind_confirmed_exon_ordinals
        job = deepcopy(job)
        bind_confirmed_exon_ordinals(job_goal, job)
    runtime = runtime_services._goal_runtime_module()
    splice_plan = _effective_routing_splice_site_plan(job_goal)
    strategy_analysis = (
        job_goal.get("splice_strategy_analysis")
        if isinstance(job_goal.get("splice_strategy_analysis"), dict)
        else {}
    )
    context_payload = (
        strategy_analysis.get("context_payload")
        if isinstance(strategy_analysis.get("context_payload"), dict)
        else {}
    )
    steric_candidates = context_payload.get("steric_site_candidates")
    if not isinstance(steric_candidates, list):
        steric_candidates = job_goal.get("steric_site_candidates") if isinstance(job_goal.get("steric_site_candidates"), list) else []

    requested_site_kind = _routing_job_requested_site_kind(job)
    routing_job_scope = dict(job)
    if requested_site_kind:
        routing_job_scope["site_kind"] = requested_site_kind
    local_splice_plan = _job_scoped_routing_entries(splice_plan, routing_job_scope, runtime)
    local_steric_candidates = _job_scoped_routing_entries(steric_candidates, routing_job_scope, runtime)
    routing_job = deepcopy(job)
    routing_job.update(
        {
            "job_id": str(job.get("job_id") or "").strip(),
            "job_label": str(job.get("label") or "").strip(),
            "program_id": str(job.get("program_id") or "").strip(),
            "site_kind": requested_site_kind,
            "targeting_policy": program_rules._normalize_steric_targeting_policy(
                job.get("targeting_policy") or job.get("steric_targeting_policy")
            ),
            "region_rows": design_jobs._normalize_region_rows(job.get("region_rows")),
            "candidate_sites": sorted(_job_candidate_site_labels(job)),
        }
    )
    job_goal["routing_job"] = routing_job
    if local_splice_plan:
        scoped_splice_plan = deepcopy(local_splice_plan)
        for entry in scoped_splice_plan:
            if not isinstance(entry, dict):
                continue
            direction = route_planning._routing_context_expected_site_direction(entry, job_goal)
            if direction in {"increase", "decrease"}:
                entry["decision_direction"] = direction
        job_goal["routing_local_splice_site_plan"] = scoped_splice_plan
    else:
        job_goal.pop("routing_local_splice_site_plan", None)
    if local_steric_candidates:
        scoped_steric_candidates = deepcopy(local_steric_candidates)
        for entry in scoped_steric_candidates:
            if not isinstance(entry, dict):
                continue
            direction = route_planning._routing_context_expected_site_direction(entry, job_goal)
            if direction in {"increase", "decrease"}:
                entry["decision_direction"] = direction
        job_goal["routing_local_steric_site_candidates"] = scoped_steric_candidates
    else:
        job_goal.pop("routing_local_steric_site_candidates", None)
    return job_goal


def _routing_catalog_entries(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    sources: List[Any] = [
        structured_goal.get("routing_local_splice_site_plan"),
        structured_goal.get("routing_local_steric_site_candidates"),
        structured_goal.get("steric_site_candidates"),
    ]
    strategy_analysis = structured_goal.get("splice_strategy_analysis")
    if isinstance(strategy_analysis, dict):
        context_payload = strategy_analysis.get("context_payload")
        if isinstance(context_payload, dict):
            sources.extend(
                [
                    context_payload.get("steric_site_candidates"),
                    context_payload.get("splice_site_plan"),
                ]
            )
    sources.extend(
        [
            structured_goal.get("splice_site_plan"),
        ]
    )
    merged: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    runtime = runtime_services._goal_runtime_module()
    for source in sources:
        if not isinstance(source, list):
            continue
        for entry in source:
            if not isinstance(entry, dict):
                continue
            label = _routing_candidate_label(entry, runtime)
            if not label:
                continue
            if label in seen:
                # A short candidate projection must not erase the provenance
                # that distinguishes requested abundance from predicted effect.
                prior = next(item for item in merged if _routing_candidate_label(item, runtime) == label)
                for key in ("delta_per_isoform_scope", "isoform_abundance_objectives",
                            "directional_evidence_status", "directional_evidence_note"):
                    if key in entry:
                        prior.setdefault(key, deepcopy(entry[key]))
                continue
            seen.add(label)
            merged.append(deepcopy(entry))
    return merged


def _route_site_effect_value(del_val: Optional[float], rep_val: Optional[float]) -> Optional[float]:
    from ..splice_prediction_records import numeric_prediction
    candidates = [float(value) for value in (del_val, rep_val) if numeric_prediction(value)]
    if not candidates:
        return None
    return max(candidates, key=lambda value: abs(float(value)))


def _routing_label_site_parts(label: str) -> Tuple[str, Optional[int]]:
    text = str(label or "").strip()
    match = re.match(r"^(acceptor|donor)@(-?\d+)$", text)
    if not match:
        return "", None
    try:
        return match.group(1), int(match.group(2))
    except Exception:
        return "", None


def _routing_entry_exon_indices(entry: Dict[str, Any]) -> Set[int]:
    indices: Set[int] = set()
    if not isinstance(entry, dict):
        return indices
    exon_indices = entry.get("exon_indices")
    values: List[Any] = []
    if isinstance(exon_indices, dict):
        values = list(exon_indices.values())
    elif isinstance(exon_indices, list):
        values = list(exon_indices)
    for value in values:
        try:
            index = int(value)
        except Exception:
            continue
        if index >= 0:
            indices.add(index)
    return indices


def _routing_entry_position(entry: Dict[str, Any]) -> Optional[int]:
    if not isinstance(entry, dict):
        return None
    value = entry.get("position")
    try:
        return int(value)
    except Exception:
        return None


def _routing_anchor_source_entries(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    local_sources: List[Any] = [
        structured_goal.get("routing_local_splice_site_plan"),
        structured_goal.get("routing_local_steric_site_candidates"),
    ]
    sources: List[Any] = [
        structured_goal.get("steric_site_candidates"),
    ]
    strategy_analysis = structured_goal.get("splice_strategy_analysis")
    if isinstance(strategy_analysis, dict):
        context_payload = strategy_analysis.get("context_payload")
        if isinstance(context_payload, dict):
            sources.extend(
                [
                    context_payload.get("steric_site_candidates"),
                    context_payload.get("splice_site_plan"),
                ]
            )
    sources.extend(
        [
            structured_goal.get("splice_site_plan"),
        ]
    )
    # A local job is an execution boundary. Otherwise candidate projections
    # and the selected site plan are complementary: a projection of primary
    # sites must not erase an explicitly selected secondary route. Preserve
    # source order for same-site direction precedence and retain risk metadata.
    if any(isinstance(source, list) and source for source in local_sources):
        sources = local_sources
    runtime = runtime_services._goal_runtime_module()
    anchors: List[Dict[str, Any]] = []
    seen_labels: Set[str] = set()
    for source in sources:
        if not isinstance(source, list):
            continue
        for entry in source:
            if not isinstance(entry, dict):
                continue
            label = _routing_candidate_label(entry, runtime)
            if not label or label in seen_labels:
                continue
            direction = _routing_candidate_direction(entry)
            delta_direction = str(entry.get("delta_direction") or "").strip().lower()
            if direction not in {"increase", "decrease"} and delta_direction not in {"increase", "decrease"}:
                continue
            seen_labels.add(label)
            anchors.append(dict(entry))
    return anchors


def _objective_exon_label_set(objective: Dict[str, Any]) -> Set[int]:
    labels: Set[int] = set()
    if not isinstance(objective, dict):
        return labels
    raw_values: List[Any] = []
    for key in ("exon_labels", "target_exons", "exons", "focus_exons"):
        value = objective.get(key)
        if isinstance(value, list):
            raw_values.extend(value)
        elif value not in (None, "", [], {}):
            raw_values.append(value)
    for key in ("exon_label", "target_exon", "focus_exon"):
        value = objective.get(key)
        if value not in (None, "", [], {}):
            raw_values.append(value)
    for value in raw_values:
        try:
            label = int(value)
        except Exception:
            continue
        if label >= 0:
            labels.add(label)
    return labels


def _strategy_label_for_exon_set(exon_labels: Set[int], objective: Dict[str, Any]) -> str:
    explicit = str(
        objective.get("strategy_label")
        or objective.get("route_strategy_label")
        or objective.get("label")
        or ""
    ).strip()
    if explicit:
        return explicit
    ordered = sorted(int(item) for item in exon_labels)
    if len(ordered) >= 2:
        return "exons " + "-".join(str(item) for item in ordered) + " co-skipping"
    if len(ordered) == 1:
        return f"exon {ordered[0]} skipping"
    return "explicit splice objective"


def _explicit_splice_objective_fallback_routing_entries(
    structured_goal: Dict[str, Any],
    runtime: Any,
    observed: dict,
    row_count: int,
) -> List[Dict[str, Any]]:
    """Build low-confidence route targets from explicit exon objectives when model deltas are flat."""
    if not isinstance(structured_goal, dict):
        return []
    splice_plan = _effective_routing_splice_site_plan(structured_goal)
    if not splice_plan:
        return []

    entries: List[Dict[str, Any]] = []
    entries_by_label_direction: Dict[Tuple[str, str], Dict[str, Any]] = {}
    objectives = _splice_plan_objectives_from_goal(structured_goal)
    for objective_index, objective in enumerate(objectives):
        if not isinstance(objective, dict):
            continue
        exon_labels = _objective_exon_label_set(objective)
        if not exon_labels:
            continue
        direction = str(
            objective.get("desired_abundance")
            or objective.get("desired_delta")
            or ""
        ).strip().lower()
        if direction not in {"increase", "decrease"}:
            effect = str(
                objective.get("desired_effect")
                or objective.get("direction")
                or objective.get("objective_kind")
                or ""
            ).strip().lower()
            direction = "decrease" if "skip" in effect or "decrease" in effect else ""
        if direction not in {"increase", "decrease"}:
            continue
        effect_text = " ".join(
            str(objective.get(key) or "")
            for key in ("desired_effect", "direction", "objective_kind", "rationale")
        ).lower()
        multi_exon = len(exon_labels) >= 2
        if not multi_exon:
            objective_kind = str(objective.get("objective_kind") or "").strip().lower()
            objective_scope = str(objective.get("objective_scope") or "").strip().lower()
            if objective_kind == "default_exon_splice_context" or objective_scope == "specific_transcript":
                continue
            if "skip" not in effect_text:
                continue
        strategy_label = _strategy_label_for_exon_set(exon_labels, objective)
        for plan_index, entry in enumerate(splice_plan):
            if not isinstance(entry, dict):
                continue
            entry_exons = _routing_entry_exon_indices(entry)
            if not entry_exons or not (entry_exons & exon_labels):
                continue
            label = _routing_candidate_label(entry, runtime)
            if not label:
                continue
            key = (label, direction)
            existing = entries_by_label_direction.get(key)
            if isinstance(existing, dict):
                strategy_labels = existing.get("target_strategy_labels")
                if not isinstance(strategy_labels, list):
                    strategy_labels = [str(existing.get("target_strategy_label") or "").strip()]
                strategy_labels = [item for item in strategy_labels if item]
                if strategy_label and strategy_label not in strategy_labels:
                    strategy_labels.append(strategy_label)
                if strategy_labels:
                    existing["target_strategy_labels"] = strategy_labels
                    existing["target_strategy_label"] = "; ".join(strategy_labels)
                existing_exons = set(_objective_exon_label_set({"exon_labels": existing.get("target_exon_labels")}))
                merged_exons = sorted(existing_exons | exon_labels)
                if merged_exons:
                    existing["target_exon_labels"] = merged_exons
                continue
            annotated = dict(entry)
            annotated["decision_direction"] = direction
            annotated["delta_direction"] = direction
            annotated["routing_selection_source"] = "explicit_splice_objective_fallback"
            annotated["explicit_objective_fallback"] = True
            annotated["allow_zero_delta_fallback"] = True
            annotated["target_strategy_label"] = strategy_label
            annotated["target_strategy_labels"] = [strategy_label] if strategy_label else []
            annotated["target_exon_labels"] = sorted(exon_labels)
            annotated["strategy_objective_index"] = objective_index
            annotated["strategy_plan_index"] = plan_index
            stats = observed.get(label)
            support = stats["support"] if stats else 0
            toward, away = ("positive", "negative") if direction == "increase" else ("negative", "positive")
            annotated.update(
                observed_support=support, measurement_count=support, candidate_count_assessed=row_count,
                observed_directional_support=stats[toward + "_support"] if stats else 0,
                observed_opposite_support=stats[away + "_support"] if stats else 0,
                observed_mean_effect=stats["sum_effect"] / support if stats else None,
                observed_max_abs_delta=stats["max_abs"] if stats else None,
                observed_directional_max_delta=stats["max_" + toward] if stats else None,
                observed_opposite_max_delta=stats["max_" + away] if stats else None,
                ranking_confidence="low", allow_zero_delta_fallback=bool(support),
                ranking_rationale=("Measured effects did not qualify for this route."
                                   if support else "No candidate has a recorded prediction at this site."))
            entries.append(annotated)
            entries_by_label_direction[key] = annotated

    entries.sort(
        key=lambda entry: (
            int(entry.get("strategy_objective_index") or 0),
            int(entry.get("strategy_plan_index") or 0),
            str(_routing_candidate_label(entry, runtime) or ""),
        )
    )
    return entries


def _routing_anchor_priority_group(entry: Dict[str, Any]) -> int:
    if not isinstance(entry, dict):
        return 9
    direction = _routing_candidate_direction(entry)
    pathogenic_isoforms = entry.get("pathogenic_isoforms") if isinstance(entry.get("pathogenic_isoforms"), list) else []
    beneficial_isoforms = entry.get("beneficial_isoforms") if isinstance(entry.get("beneficial_isoforms"), list) else []
    unique_to_pathogenic = bool(entry.get("unique_to_pathogenic"))
    unique_to_beneficial = bool(entry.get("unique_to_beneficial"))
    net_effect_hint = str(entry.get("net_effect_hint") or "").strip().lower()
    if direction == "decrease" and (
        unique_to_pathogenic
        or pathogenic_isoforms
        or net_effect_hint in {"pathogenic_only", "pathogenic_shared"}
    ):
        return 0
    if direction == "increase" and (
        unique_to_beneficial
        or beneficial_isoforms
        or net_effect_hint in {"beneficial_only", "beneficial_shared"}
    ):
        return 2
    return 1


def _routing_contextual_distance_to_anchors(
    entry: Dict[str, Any],
    anchors: List[Dict[str, Any]],
) -> Tuple[Optional[int], Optional[int]]:
    if not isinstance(entry, dict) or not isinstance(anchors, list) or not anchors:
        return None, None
    entry_chrom = str(entry.get("chrom") or "").strip()
    entry_pos = _routing_entry_position(entry)
    entry_exons = _routing_entry_exon_indices(entry)
    best_exon_distance: Optional[int] = None
    best_position_distance: Optional[int] = None
    for anchor in anchors:
        if not isinstance(anchor, dict):
            continue
        anchor_chrom = str(anchor.get("chrom") or "").strip()
        if entry_chrom and anchor_chrom and entry_chrom != anchor_chrom:
            continue
        anchor_pos = _routing_entry_position(anchor)
        anchor_exons = _routing_entry_exon_indices(anchor)
        if entry_exons and anchor_exons:
            exon_distance = min(abs(int(a) - int(b)) for a in entry_exons for b in anchor_exons)
            if best_exon_distance is None or exon_distance < best_exon_distance:
                best_exon_distance = exon_distance
        if entry_pos is not None and anchor_pos is not None:
            pos_distance = abs(int(entry_pos) - int(anchor_pos))
            if best_position_distance is None or pos_distance < best_position_distance:
                best_position_distance = pos_distance
    return best_exon_distance, best_position_distance


def _objective_relevant_routing_entries(
    structured_goal: Dict[str, Any],
    observed_entries: List[Dict[str, Any]],
    runtime: Any,
) -> List[Dict[str, Any]]:
    if not isinstance(observed_entries, list) or not observed_entries:
        return []
    anchor_sources = _routing_anchor_source_entries(structured_goal)
    if not anchor_sources:
        return observed_entries

    observed_by_label: Dict[str, Dict[str, Any]] = {}
    for entry in observed_entries:
        if not isinstance(entry, dict):
            continue
        label = _routing_candidate_label(entry, runtime)
        if label and label not in observed_by_label:
            observed_by_label[label] = entry

    anchor_entries: List[Dict[str, Any]] = []
    for source_entry in anchor_sources:
        label = _routing_candidate_label(source_entry, runtime)
        if not label:
            continue
        if observed_by_label and label not in observed_by_label:
            continue
        merged = dict(observed_by_label.get(label) or source_entry)
        for key, value in source_entry.items():
            merged.setdefault(key, value)
        merged["routing_selection_source"] = "anchor_candidate"
        anchor_entries.append(merged)
    if not anchor_entries:
        return observed_entries

    anchor_entries = sorted(
        anchor_entries,
        key=lambda entry: (
            _routing_anchor_priority_group(entry),
            str(_routing_candidate_label(entry, runtime) or ""),
        ),
    )
    routing_job = structured_goal.get("routing_job") if isinstance(structured_goal.get("routing_job"), dict) else {}
    requested_site_kind = _routing_job_requested_site_kind(routing_job)
    direct_requested_anchor_entries = _prefer_direct_requested_route_entries(anchor_entries, requested_site_kind)
    suppress_contextual_fallback = (
        requested_site_kind in {"acceptor", "donor"}
        and any(_routing_entry_is_direct_route_target(entry) for entry in direct_requested_anchor_entries)
    )
    anchor_entries = direct_requested_anchor_entries
    primary_anchors = [entry for entry in anchor_entries if _routing_anchor_priority_group(entry) == 0]
    secondary_anchors = [entry for entry in anchor_entries if _routing_anchor_priority_group(entry) != 0]
    anchor_reference = primary_anchors or anchor_entries
    preferred_context_directions = {
        _routing_candidate_direction(entry)
        for entry in anchor_reference
        if _routing_candidate_direction(entry) in {"increase", "decrease"}
    }
    anchor_exon_indices: Set[int] = set()
    dominant_anchor_site_kind = ""
    for entry in anchor_reference:
        anchor_exon_indices.update(_routing_entry_exon_indices(entry))
    anchor_site_kinds = [
        str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
        for entry in anchor_reference
        if str(entry.get("site") or entry.get("site_kind") or "").strip().lower() in {"acceptor", "donor"}
    ]
    if len(set(anchor_site_kinds)) == 1 and anchor_site_kinds:
        dominant_anchor_site_kind = anchor_site_kinds[0]
    max_contextual_goals = _coerce_positive_int(structured_goal.get("routing_contextual_goal_limit")) or 3
    max_exon_distance = _coerce_positive_int(structured_goal.get("routing_contextual_exon_distance")) or 1
    max_position_distance = _coerce_positive_int(structured_goal.get("routing_contextual_position_window_bp")) or 1000
    anchor_labels = {
        _routing_candidate_label(entry, runtime)
        for entry in anchor_entries
        if _routing_candidate_label(entry, runtime)
    }

    contextual_groups: Dict[Any, List[Dict[str, Any]]] = {}
    contextual_group_order: Dict[Any, Tuple[int, int, str]] = {}
    for entry in observed_entries:
        if suppress_contextual_fallback:
            break
        if not isinstance(entry, dict):
            continue
        label = _routing_candidate_label(entry, runtime)
        if not label or label in anchor_labels:
            continue
        source_delta_direction = str(
            entry.get("source_delta_direction") or entry.get("delta_direction") or ""
        ).strip().lower()
        if source_delta_direction != "context":
            continue
        direction = _routing_candidate_direction(entry)
        if preferred_context_directions and direction not in preferred_context_directions:
            continue
        exon_distance, position_distance = _routing_contextual_distance_to_anchors(entry, anchor_reference)
        if exon_distance is None and position_distance is None:
            continue
        if exon_distance is not None and exon_distance > max_exon_distance:
            if position_distance is None or position_distance > max_position_distance:
                continue
        elif exon_distance is None and position_distance is not None and position_distance > max_position_distance:
            continue
        entry_with_meta = dict(entry)
        entry_with_meta["routing_selection_source"] = "contextual_fallback"
        entry_exons = _routing_entry_exon_indices(entry)
        if entry_exons and anchor_exon_indices:
            representative_exon = min(
                entry_exons,
                key=lambda idx: min(abs(int(idx) - int(anchor_idx)) for anchor_idx in anchor_exon_indices),
            )
            group_key: Any = ("exon", representative_exon)
            contextual_group_order[group_key] = (
                representative_exon,
                _routing_entry_position(entry) if _routing_entry_position(entry) is not None else 999999999,
                label,
            )
        else:
            group_key = ("label", label)
            contextual_group_order[group_key] = (
                exon_distance if exon_distance is not None else 999999,
                _routing_entry_position(entry) if _routing_entry_position(entry) is not None else 999999999,
                label,
            )
        contextual_groups.setdefault(group_key, []).append(entry_with_meta)

    contextual_entries: List[Dict[str, Any]] = []
    for group_key in sorted(contextual_groups.keys(), key=lambda item: contextual_group_order.get(item, (999999, 999999999, str(item)))):
        group_entries = contextual_groups.get(group_key) or []
        if not group_entries:
            continue
        representative_exon = group_key[1] if isinstance(group_key, tuple) and len(group_key) > 1 and group_key[0] == "exon" else None
        preferred_site_kind = ""
        if (
            isinstance(representative_exon, int)
            and dominant_anchor_site_kind in {"acceptor", "donor"}
            and anchor_exon_indices
        ):
            anchor_min_exon = min(anchor_exon_indices)
            if representative_exon < anchor_min_exon:
                preferred_site_kind = dominant_anchor_site_kind
            else:
                preferred_site_kind = "acceptor" if dominant_anchor_site_kind == "donor" else "donor"
        def _group_rank(entry: Dict[str, Any]) -> Tuple[int, float, float, str]:
            entry_exons = _routing_entry_exon_indices(entry)
            site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
            preferred_kind_rank = 1
            if preferred_site_kind and site_kind in {"acceptor", "donor"} and site_kind == preferred_site_kind:
                preferred_kind_rank = 0
            elif (
                dominant_anchor_site_kind
                and entry_exons
                and anchor_exon_indices
                and (entry_exons & anchor_exon_indices)
                and site_kind in {"acceptor", "donor"}
                and site_kind != dominant_anchor_site_kind
            ):
                preferred_kind_rank = 0
            return (
                preferred_kind_rank,
                -float(entry.get("observed_support") or 0.0),
                -float(entry.get("observed_max_abs_delta") or 0.0),
                str(_routing_candidate_label(entry, runtime) or ""),
            )
        contextual_entries.append(sorted(group_entries, key=_group_rank)[0])
        if len(contextual_entries) >= max_contextual_goals:
            break

    job_candidate_labels = _job_candidate_site_labels(routing_job)
    additional_job_candidate_entries: List[Dict[str, Any]] = []
    if job_candidate_labels:
        for entry in observed_entries:
            if not isinstance(entry, dict):
                continue
            label = _routing_candidate_label(entry, runtime)
            if not label or label in anchor_labels or label not in job_candidate_labels:
                continue
            direction = _routing_candidate_direction(entry)
            if direction not in {"increase", "decrease"}:
                continue
            entry_with_meta = dict(entry)
            entry_with_meta["routing_selection_source"] = "job_candidate_observed"
            additional_job_candidate_entries.append(entry_with_meta)
        additional_job_candidate_entries.sort(
            key=lambda entry: (
                -float(entry.get("observed_max_abs_delta") or 0.0),
                -int(entry.get("observed_support") or 0),
                str(_routing_candidate_label(entry, runtime) or ""),
            )
        )

    selected: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str]] = set()
    for entry in [*primary_anchors, *contextual_entries, *additional_job_candidate_entries, *secondary_anchors]:
        if not isinstance(entry, dict):
            continue
        label = _routing_candidate_label(entry, runtime)
        direction = _routing_candidate_direction(entry)
        if not label or direction not in {"increase", "decrease"}:
            continue
        key = (label, direction)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        selected.append(entry)
    return selected


def _routing_effect_thresholds(structured_goal: Dict[str, Any]) -> Tuple[float, int]:
    min_abs = structured_goal.get("routing_site_effect_min_abs")
    min_support = structured_goal.get("routing_site_effect_min_support")
    try:
        min_abs_value = float(min_abs) if min_abs not in (None, "") else 0.001
    except Exception:
        min_abs_value = 0.001
    try:
        min_support_value = int(min_support) if min_support not in (None, "") else 2
    except Exception:
        min_support_value = 2
    return max(0.0, min_abs_value), max(1, min_support_value)


def _routing_measurements(rows, measurement_coverage=None):
    """Aggregate finite signed observations at each measured site, including measured zeros."""
    from ..splice_strategy_router_agent import _parse_site_metrics
    observed: Dict[str, Dict[str, Any]] = {}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            continue
        skipped = str(row.get("splice_eval_status") or "").startswith("skipped")
        if skipped and measurement_coverage is None:
            continue
        metrics = _parse_site_metrics(row)
        if measurement_coverage is not None:
            measurement_coverage.add(index, metrics, skipped=skipped)
        if skipped:
            continue
        for record in metrics:
            label = record["label"]
            effect_value = _route_site_effect_value(record["delta_deletion"], record["delta_replacement"])
            if effect_value is None:
                continue
            stats = observed.setdefault(
                label,
                {
                    "support": 0,
                    "positive_support": 0,
                    "negative_support": 0,
                    "sum_effect": 0.0,
                    "max_positive": 0.0,
                    "max_negative": 0.0,
                    "max_abs": 0.0,
                },
            )
            stats["support"] += 1
            stats["sum_effect"] += float(effect_value)
            stats["max_abs"] = max(float(stats["max_abs"]), abs(float(effect_value)))
            if float(effect_value) > 0:
                stats["positive_support"] += 1
                stats["max_positive"] = max(float(stats["max_positive"]), float(effect_value))
            elif float(effect_value) < 0:
                stats["negative_support"] += 1
                stats["max_negative"] = max(float(stats["max_negative"]), abs(float(effect_value)))

    return observed


def _observed_routing_targets(
    *,
    structured_goal: Dict[str, Any],
    observed: dict,
    row_count: int,
    runtime: Any,
) -> List[Dict[str, Any]]:
    from . import route_planning
    min_abs_effect, min_support = _routing_effect_thresholds(structured_goal)
    catalog_entries = _routing_catalog_entries(structured_goal)
    catalog_by_label: Dict[str, Dict[str, Any]] = {}
    for entry in catalog_entries:
        label = _routing_candidate_label(entry, runtime)
        if label and label not in catalog_by_label:
            catalog_by_label[label] = entry

    routed_entries: List[Dict[str, Any]] = []
    for label, stats in observed.items():
        support = int(stats["support"])
        max_abs = float(stats["max_abs"])
        if max_abs < min_abs_effect:
            continue
        if support < min_support and max_abs < (min_abs_effect * 5.0):
            continue
        base_entry = dict(catalog_by_label.get(label) or {})
        preferred_direction = route_planning._routing_context_expected_site_direction(base_entry, structured_goal)
        if preferred_direction not in {"increase", "decrease"}:
            preferred_direction = _routing_candidate_direction(base_entry)
        original_delta_direction = str(base_entry.get("delta_direction") or "").strip().lower()
        max_positive = float(stats["max_positive"])
        max_negative = float(stats["max_negative"])
        mean_effect = float(stats["sum_effect"]) / max(1, support)
        direction = ""
        directional_max = 0.0
        opposite_max = 0.0
        directional_support = 0
        opposite_support = 0
        if preferred_direction == "increase" and max_positive >= min_abs_effect:
            direction = "increase"
            directional_max = max_positive
            opposite_max = max_negative
            directional_support = int(stats["positive_support"])
            opposite_support = int(stats["negative_support"])
        elif preferred_direction == "decrease" and max_negative >= min_abs_effect:
            direction = "decrease"
            directional_max = max_negative
            opposite_max = max_positive
            directional_support = int(stats["negative_support"])
            opposite_support = int(stats["positive_support"])
        elif preferred_direction in {"increase", "decrease"}:
            continue
        elif max_positive >= min_abs_effect and max_positive > (max_negative * 1.1):
            direction = "increase"
            directional_max = max_positive
            opposite_max = max_negative
            directional_support = int(stats["positive_support"])
            opposite_support = int(stats["negative_support"])
        elif max_negative >= min_abs_effect and max_negative > (max_positive * 1.1):
            direction = "decrease"
            directional_max = max_negative
            opposite_max = max_positive
            directional_support = int(stats["negative_support"])
            opposite_support = int(stats["positive_support"])
        elif abs(mean_effect) >= min_abs_effect:
            direction = "increase" if mean_effect > 0 else "decrease"
            if direction == "increase":
                directional_max = max_positive
                opposite_max = max_negative
                directional_support = int(stats["positive_support"])
                opposite_support = int(stats["negative_support"])
            else:
                directional_max = max_negative
                opposite_max = max_positive
                directional_support = int(stats["negative_support"])
                opposite_support = int(stats["positive_support"])
        if direction not in {"increase", "decrease"}:
            continue

        site_kind, position = _routing_label_site_parts(label)
        if "canonical_label" not in base_entry:
            base_entry["canonical_label"] = label
        if "label" not in base_entry:
            base_entry["label"] = label
        if site_kind:
            base_entry.setdefault("site", site_kind)
            base_entry.setdefault("site_kind", site_kind)
        if isinstance(position, int):
            base_entry.setdefault("position", position)
        base_entry["decision_direction"] = direction
        if original_delta_direction:
            base_entry["source_delta_direction"] = original_delta_direction
        else:
            base_entry["source_delta_direction"] = direction
            base_entry["delta_direction"] = direction
        base_entry["measurement_count"] = support
        base_entry["candidate_count_assessed"] = row_count
        base_entry["observed_support"] = support
        base_entry["observed_directional_support"] = directional_support
        base_entry["observed_opposite_support"] = opposite_support
        base_entry["observed_mean_effect"] = mean_effect
        base_entry["observed_max_abs_delta"] = max_abs
        base_entry["observed_directional_max_delta"] = directional_max
        base_entry["observed_opposite_max_delta"] = opposite_max
        routed_entries.append(base_entry)

    routed_entries.sort(
        key=lambda entry: (
            -float(entry.get("observed_directional_max_delta") or 0.0),
            -int(entry.get("observed_support") or 0),
            str(_routing_candidate_label(entry, runtime) or ""),
        )
    )
    return routed_entries
