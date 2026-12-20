"""Prepare per-program regions, job metadata and execution requirements."""

import hashlib
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import programs as program_rules, stage as stage_control, state as run_state
from .runtime import _coerce_bool, _coerce_positive_int
from aso_agents.goal_values import (
    has_splice_objective_signal as _has_splice_objective_signal,
    normalize_design_program_site_context as _normalize_design_program_site_context,
)


def _normalize_region_rows(rows: Any) -> List[List[Any]]:
    normalized: List[List[Any]] = []
    if not isinstance(rows, list):
        return normalized
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, list) or len(row) < 3:
            continue
        try:
            start0 = int(row[1])
            end = int(row[2])
        except Exception:
            continue
        if end <= start0:
            continue
        chrom = str(row[0]) if row[0] is not None else ""
        label = str(row[3]) if len(row) > 3 and row[3] is not None else f"region_{idx}"
        score = row[4] if len(row) > 4 else 0
        strand = row[5] if len(row) > 5 else "+"
        normalized.append([chrom, start0, end, label, score, strand])
    return normalized


def _sanitize_region_rows_for_tiling(
    rows: Any,
    *,
    prefix: str,
    label_override: str = "",
) -> List[List[Any]]:
    from aso_agents import pipeline_tools as pipeline_api
    sanitized: List[List[Any]] = []
    normalized_rows = _normalize_region_rows(rows)
    for idx, row in enumerate(normalized_rows, start=1):
        row_copy = list(row[:6])
        raw_label = label_override or str(row_copy[3] or f"{prefix}_{idx}")
        row_copy[3] = pipeline_api._slugify_job_id(raw_label, prefix)
        sanitized.append(row_copy)
    return sanitized


def _region_row_identity(row: List[Any]) -> Tuple[str, int, int, str]:
    normalized = _normalize_region_rows([row])
    if not normalized:
        return ("", 0, 0, "+")
    first = normalized[0]
    strand = str(first[5] or "+").strip() if len(first) > 5 else "+"
    if strand not in {"+", "-"}:
        strand = "+"
    return (
        str(first[0] or "").strip(),
        int(first[1]),
        int(first[2]),
        strand,
    )


def _region_rows_signature(rows: Any) -> Tuple[Tuple[str, int, int, str], ...]:
    identities = {_region_row_identity(row) for row in _normalize_region_rows(rows)}
    identities.discard(("", 0, 0, "+"))
    return tuple(sorted(identities))


def _dedupe_region_rows(rows: Any) -> List[List[Any]]:
    deduped: List[List[Any]] = []
    seen: Set[Tuple[str, int, int, str]] = set()
    for row in _normalize_region_rows(rows):
        identity = _region_row_identity(row)
        if identity in seen:
            continue
        seen.add(identity)
        deduped.append(row)
    return deduped


def _apply_shared_region_constraints(
    *,
    runtime: Any,
    structured_goal: Dict[str, Any],
    base_rows: Any,
    output_space: str,
    program: Optional[Dict[str, Any]] = None,
    base_overlap_requirement: str = "",
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    normalized_rows = _normalize_region_rows(base_rows)
    from ..mature_steric import uses_mature_rna, compile_regions
    if output_space == 'genomic' and uses_mature_rna(program):
        return compile_regions(runtime, structured_goal, program, normalized_rows)
    apply_constraints = getattr(runtime, "_apply_region_constraints_to_rows", None)
    if not callable(apply_constraints):
        return normalized_rows, {}
    constrained_rows, constraint_meta = apply_constraints(
        structured_goal,
        normalized_rows,
        output_space=output_space,
        program=program,
    )
    if not isinstance(constrained_rows, list):
        constrained_rows = normalized_rows
    if not isinstance(constraint_meta, dict):
        constraint_meta = {}
    # A program's reference feature and its nominated binding sites have
    # independent predicates. For example, an ASO can overlap a short site
    # while still having to fit completely inside an annotated UTR. Keep
    # that base predicate when a pooled result is filtered back to this job;
    # replacing the site's overlap rule would instead overconstrain it.
    filters = constraint_meta.get("tile_constraint_filters")
    if normalized_rows and filters and base_overlap_requirement in {
        "any_overlap", "full_containment", "contains_feature"
    }:
        base_filter = {
            "rows": deepcopy(normalized_rows),
            "operator": "intersect",
            "aso_overlap_requirement": base_overlap_requirement,
            "minimum_overlap_bp": 1,
        }
        constraint_meta = deepcopy(constraint_meta)
        constraint_meta["base_region_filter"] = base_filter
        constraint_meta["tile_constraint_filters"].append(deepcopy(base_filter))
    return _dedupe_region_rows(constrained_rows), constraint_meta


def _materialized_exon_entry_is_empty(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    if str(entry.get("source_type") or "").strip() != "exon":
        return False
    return not (
        _normalize_region_rows(entry.get("materialized_rows"))
        or _normalize_region_rows(entry.get("materialized_cdna_rows"))
    )


def _refresh_empty_exon_region_constraints(
    *,
    runtime: Any,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    run_dir: str,
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
    iso_label_primary: Optional[str] = None,
) -> bool:
    """Refresh stale exon constraints after transcript structures become available."""
    if not isinstance(structured_goal, dict):
        return False
    materialized = structured_goal.get("materialized_region_constraints")
    if not isinstance(materialized, dict):
        return False
    materialize_entry = getattr(runtime, "_materialize_region_constraint_entry", None)
    if not callable(materialize_entry):
        return False

    isoforms = isoform_transcripts if isinstance(isoform_transcripts, dict) else structured_goal.get("isoform_transcripts")
    if not isinstance(isoforms, dict) or not isoforms:
        return False
    if not iso_label_primary:
        select_primary = getattr(runtime, "_select_constraint_primary_isoform", None)
        if callable(select_primary):
            try:
                iso_label_primary, isoforms = select_primary(structured_goal, isoforms)
            except Exception:
                iso_label_primary = next(iter(isoforms.keys()), None)
        else:
            iso_label_primary = next(iter(isoforms.keys()), None)

    changed = False

    def _refresh_entries(entries: Any) -> Any:
        nonlocal changed
        if not isinstance(entries, list):
            return entries
        refreshed_entries: List[Any] = []
        for entry in entries:
            if not _materialized_exon_entry_is_empty(entry):
                refreshed_entries.append(entry)
                continue
            try:
                refreshed = materialize_entry(
                    structured_goal=structured_goal,
                    final_payload=final_payload,
                    run_dir=run_dir,
                    constraint=entry,
                    isoform_transcripts=isoforms,
                    iso_label_primary=iso_label_primary,
                )
            except Exception:
                refreshed = entry
            if (
                isinstance(refreshed, dict)
                and (
                    _normalize_region_rows(refreshed.get("materialized_rows"))
                    or _normalize_region_rows(refreshed.get("materialized_cdna_rows"))
                )
            ):
                refreshed_entries.append(refreshed)
                changed = True
            else:
                refreshed_entries.append(entry)
        return refreshed_entries

    materialized["global"] = _refresh_entries(materialized.get("global"))
    by_program = materialized.get("by_program")
    if isinstance(by_program, dict):
        for program_id, entries in list(by_program.items()):
            by_program[program_id] = _refresh_entries(entries)

    if changed:
        structured_goal["materialized_region_constraints"] = materialized
        final_payload["materialized_region_constraints"] = deepcopy(materialized)
    return changed


def _propagate_materialized_constraints_to_derived_programs(
    *,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    programs: List[Dict[str, Any]],
) -> None:
    if not isinstance(programs, list):
        return
    for scope in (structured_goal, final_payload):
        if not isinstance(scope, dict):
            continue
        materialized = scope.get("materialized_region_constraints")
        if not isinstance(materialized, dict):
            continue
        by_program = materialized.get("by_program")
        if not isinstance(by_program, dict):
            continue
        for program in programs:
            if not isinstance(program, dict):
                continue
            program_id = str(program.get("program_id") or "").strip()
            parent_program_id = str(program.get("parent_program_id") or "").strip()
            if not program_id or not parent_program_id or program_id == parent_program_id:
                continue
            if isinstance(by_program.get(program_id), list):
                continue
            inherited_entries = by_program.get(parent_program_id)
            if isinstance(inherited_entries, list) and inherited_entries:
                by_program[program_id] = deepcopy(inherited_entries)


def _collapse_redundant_steric_jobs(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(jobs, list) or len(jobs) <= 1:
        return jobs

    # Reuse an exploratory job only when it is another materialization of the
    # same requested program. Identical genomic windows do not make distinct
    # requested programs semantically interchangeable.
    collapsible_policies = {"exploratory_derived"}
    grouped: Dict[Tuple[Tuple[str, int, int, str], ...], List[Dict[str, Any]]] = {}
    for job in jobs:
        if not isinstance(job, dict):
            continue
        targeting_policy = program_rules._normalize_steric_targeting_policy(
            job.get("targeting_policy") or job.get("steric_targeting_policy")
        )
        if targeting_policy not in collapsible_policies:
            continue
        signature = _region_rows_signature(job.get("region_rows"))
        if signature:
            grouped.setdefault(signature, []).append(job)

    collapsed_groups: Dict[Tuple[Tuple[str, int, int, str], ...], List[Dict[str, Any]]] = {}
    for signature, group in grouped.items():
        if len(group) <= 1:
            collapsed_groups[signature] = group
            continue
        policies = {
            program_rules._normalize_steric_targeting_policy(item.get("targeting_policy") or item.get("steric_targeting_policy"))
            for item in group
        }
        if len(policies) != 1:
            collapsed_groups[signature] = group
            continue
        targeting_policy = next(iter(policies))
        splice_eval_flags = {_coerce_bool(item.get("run_splice_eval")) for item in group}
        splice_router_flags = {_coerce_bool(item.get("run_splice_router")) for item in group}
        intents = {str(item.get("intent") or "").strip().lower() for item in group}
        target_regions = {stage_control._normalize_target_region(item.get("target_region")) for item in group}
        requested_lengths = {_coerce_positive_int(item.get("length")) for item in group}
        full_copy_flags = {bool(item.get("allow_full_copy")) for item in group}
        parent_program_ids = {
            str(item.get("parent_program_id") or "").strip()
            for item in group
            if str(item.get("parent_program_id") or "").strip()
        }
        inferred_site_kinds = {
            program_rules._infer_design_program_site_kind(item)
            for item in group
            if program_rules._infer_design_program_site_kind(item) in {"acceptor", "donor"}
        }
        if (
            len(splice_eval_flags) > 1
            or len(splice_router_flags) > 1
            or len(intents) > 1
            or len(target_regions) > 1
            or len(requested_lengths) > 1
            or len(full_copy_flags) > 1
            or len(parent_program_ids) > 1
            or len(inferred_site_kinds) > 1
        ):
            collapsed_groups[signature] = group
            continue

        preferred = sorted(
            group,
            key=lambda item: (
                0 if not program_rules._infer_design_program_site_kind(item) else 1,
                0 if not str(item.get("site_context") or "").strip() else 1,
                len(str(item.get("label") or item.get("objective") or item.get("program_id") or "")),
            ),
        )[0]
        merged = deepcopy(preferred)
        merged["region_rows"] = _dedupe_region_rows(preferred.get("region_rows"))

        site_kinds = {
            program_rules._infer_design_program_site_kind(item)
            for item in group
            if program_rules._infer_design_program_site_kind(item)
        }
        if len(site_kinds) > 1:
            merged["site_kind"] = "both"
        elif len(site_kinds) == 1:
            merged["site_kind"] = next(iter(site_kinds))

        site_contexts = {
            _normalize_design_program_site_context(item.get("site_context"))
            for item in group
            if _normalize_design_program_site_context(item.get("site_context"))
        }
        if len(site_contexts) > 1:
            merged.pop("site_context", None)
        elif len(site_contexts) == 1:
            merged["site_context"] = next(iter(site_contexts))

        merged_labels = list(
            dict.fromkeys(
                str(item.get("label") or item.get("objective") or item.get("program_id") or "").strip()
                for item in group
                if str(item.get("label") or item.get("objective") or item.get("program_id") or "").strip()
            )
        )
        merged_objectives = list(
            dict.fromkeys(
                str(item.get("objective") or item.get("label") or item.get("program_id") or "").strip()
                for item in group
                if str(item.get("objective") or item.get("label") or item.get("program_id") or "").strip()
            )
        )
        merged_candidate_sites = list(
            dict.fromkeys(
                str(label).strip()
                for item in group
                for label in (item.get("candidate_sites") if isinstance(item.get("candidate_sites"), list) else [])
                if str(label).strip()
            )
        )
        merged_routing_candidate_sites = list(
            dict.fromkeys(
                str(label).strip()
                for item in group
                for label in (
                    item.get("routing_candidate_sites")
                    if isinstance(item.get("routing_candidate_sites"), list)
                    else []
                )
                if str(label).strip()
            )
        )
        merged_window_summaries: List[Dict[str, Any]] = []
        seen_window_keys: Set[Tuple[Any, ...]] = set()
        for item in group:
            window_summaries = item.get("window_summaries") if isinstance(item.get("window_summaries"), list) else []
            for summary in window_summaries:
                if not isinstance(summary, dict):
                    continue
                window_key = (
                    str(summary.get("chrom") or "").strip(),
                    int(summary.get("start") or 0),
                    int(summary.get("end") or 0),
                    str(summary.get("strand") or "").strip(),
                    tuple(
                        str(label).strip()
                        for label in (summary.get("site_labels") if isinstance(summary.get("site_labels"), list) else [])
                        if str(label).strip()
                    ),
                )
                if window_key in seen_window_keys:
                    continue
                seen_window_keys.add(window_key)
                merged_window_summaries.append(dict(summary))
        if merged_candidate_sites:
            merged["candidate_sites"] = merged_candidate_sites
        if merged_routing_candidate_sites:
            merged["routing_candidate_sites"] = merged_routing_candidate_sites
        if merged_window_summaries:
            merged["window_summaries"] = merged_window_summaries
        if len(group) > 1:
            merged["merged_labels"] = merged_labels
            merged["merged_objectives"] = merged_objectives
        if targeting_policy == "exploratory_derived" and len(group) > 1:
            collapse_suffix = hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()[:10]
            merged["job_id"] = f"shared_exploratory_{collapse_suffix}"
            merged["program_id"] = f"shared_exploratory_{collapse_suffix}"
            merged["label"] = "Shared exploratory steric windows"
            merged["objective"] = (
                "Shared exploratory steric windows reused across multiple splice objectives."
            )

        selection_meta = merged.get("selection_meta") if isinstance(merged.get("selection_meta"), dict) else {}
        selection_meta = dict(selection_meta)
        selection_meta["collapse_reason"] = f"identical_{targeting_policy}_region_rows"
        selection_meta["collapsed_job_ids"] = [
            str(item.get("job_id") or "").strip()
            for item in group
            if str(item.get("job_id") or "").strip()
        ]
        selection_meta["collapsed_program_ids"] = [
            str(item.get("program_id") or "").strip()
            for item in group
            if str(item.get("program_id") or "").strip()
        ]
        selection_meta["collapsed_labels"] = [
            str(item.get("label") or item.get("objective") or item.get("program_id") or "").strip()
            for item in group
            if str(item.get("label") or item.get("objective") or item.get("program_id") or "").strip()
        ]
        selection_meta["collapsed_targeting_policy"] = targeting_policy
        selection_meta["collapsed_count"] = len(group)
        merged["selection_meta"] = selection_meta
        collapsed_groups[signature] = [merged]

    collapsed: List[Dict[str, Any]] = []
    emitted_signatures: Set[Tuple[Tuple[str, int, int, str], ...]] = set()
    for job in jobs:
        if not isinstance(job, dict):
            continue
        targeting_policy = program_rules._normalize_steric_targeting_policy(
            job.get("targeting_policy") or job.get("steric_targeting_policy")
        )
        signature = _region_rows_signature(job.get("region_rows"))
        if targeting_policy not in collapsible_policies or not signature or signature not in collapsed_groups:
            collapsed.append(job)
            continue
        if signature in emitted_signatures:
            continue
        collapsed.extend(collapsed_groups.get(signature) or [])
        emitted_signatures.add(signature)
    return collapsed


def _derive_design_jobs(
    *,
    rows: Any,
    modality: str,
    run_dir: str,
    allow_empty: bool = False,
    empty_label: str = "all_targets",
) -> List[Dict[str, Any]]:
    from aso_agents import pipeline_tools as pipeline_api
    normalized_rows = _normalize_region_rows(rows)
    grouped: Dict[str, List[List[Any]]] = {}
    label_order: List[str] = []
    for idx, row in enumerate(normalized_rows, start=1):
        label = str(row[3] or f"{modality}_target_{idx}")
        if label not in grouped:
            grouped[label] = []
            label_order.append(label)
        grouped[label].append(row)

    jobs: List[Dict[str, Any]] = []
    for idx, label in enumerate(label_order, start=1):
        job_id = pipeline_api._slugify_job_id(f"{modality}_{idx:02d}_{label}", f"{modality}_job")
        jobs.append(
            {
                "job_id": job_id,
                "label": label,
                "modality": modality,
                "region_rows": grouped[label],
                "region_count": len(grouped[label]),
                "output_dir": str(run_state._write_run_path(run_dir, f"{modality}_jobs", job_id)),
            }
        )
    if not jobs and allow_empty:
        job_id = pipeline_api._slugify_job_id(f"{modality}_{empty_label}", f"{modality}_job")
        jobs.append(
            {
                "job_id": job_id,
                "label": empty_label,
                "modality": modality,
                "region_rows": [],
                "region_count": 0,
                "output_dir": str(run_state._write_run_path(run_dir, f"{modality}_jobs", job_id)),
            }
        )
    return jobs


def _normalize_design_job_override(
    *,
    job: Dict[str, Any],
    modality: str,
    run_dir: str,
    ordinal: int,
) -> Optional[Dict[str, Any]]:
    from aso_agents import pipeline_tools as pipeline_api
    if not isinstance(job, dict):
        return None
    label = str(job.get("label") or job.get("objective") or job.get("program_id") or f"{modality}_target_{ordinal}").strip()
    if not label:
        label = f"{modality}_target_{ordinal}"
    job_id_seed = job.get("job_id") or job.get("program_id") or label
    job_id = pipeline_api._slugify_job_id(job_id_seed, f"{modality}_job")
    output_dir = str(job.get("output_dir") or "").strip() or str(run_state._write_run_path(run_dir, f"{modality}_jobs", job_id))
    region_rows = _normalize_region_rows(job.get("region_rows"))
    tile_filter_rows = _normalize_region_rows(job.get("tile_filter_rows"))
    if not tile_filter_rows and region_rows:
        tile_filter_rows = list(region_rows)
    normalized = dict(job)
    normalized["job_id"] = job_id
    normalized["label"] = label
    normalized["modality"] = modality
    normalized["output_dir"] = output_dir
    normalized["region_rows"] = region_rows
    normalized["region_count"] = len(region_rows)
    normalized["tile_filter_rows"] = tile_filter_rows
    normalized["tile_overlap_requirement"] = str(job.get("tile_overlap_requirement") or "").strip().lower() or "any_overlap"
    skip_reason = _design_job_skip_reason(normalized)
    if skip_reason:
        normalized["status"] = "skipped"
        normalized["reason"] = skip_reason
        normalized["skipped"] = True
    else:
        normalized.pop("skipped", None)
    return normalized


def _ensure_design_jobs_metadata(
    *,
    run_dir: str,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    modality: str,
    rows: Any,
    jobs_override: Optional[List[Dict[str, Any]]] = None,
    allow_empty: bool = False,
    empty_label: str = "all_targets",
) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    if isinstance(jobs_override, list) and jobs_override:
        for ordinal, job in enumerate(jobs_override, start=1):
            normalized = _normalize_design_job_override(
                job=job,
                modality=modality,
                run_dir=run_dir,
                ordinal=ordinal,
            )
            if isinstance(normalized, dict):
                jobs.append(normalized)
    if not jobs:
        jobs = _derive_design_jobs(
            rows=rows,
            modality=modality,
            run_dir=run_dir,
            allow_empty=allow_empty,
            empty_label=empty_label,
        )
    jobs_key = program_rules._design_jobs_key(modality)
    final_payload[jobs_key] = jobs
    if isinstance(structured_goal, dict):
        structured_goal[jobs_key] = jobs
    return jobs


def _get_design_jobs(final_payload: Dict[str, Any], modality: str) -> List[Dict[str, Any]]:
    jobs = final_payload.get(program_rules._design_jobs_key(modality))
    if not isinstance(jobs, list):
        return []
    return [job for job in jobs if isinstance(job, dict) and str(job.get("job_id") or "").strip()]


def _active_design_jobs(final_payload: Dict[str, Any], modality: str) -> List[Dict[str, Any]]:
    return [job for job in _get_design_jobs(final_payload, modality) if not _design_job_is_skipped(job)]


def _mark_unresolved_splice_switch_gapmer_jobs_skipped(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Skip stale synthetic gapmer jobs whose target isoform is no longer resolved."""
    if not isinstance(structured_goal, dict) or not isinstance(final_payload, dict):
        return {"skipped_job_count": 0, "skipped_isoforms": []}
    jobs = final_payload.get(program_rules._design_jobs_key("gapmer"))
    if not isinstance(jobs, list) or not jobs:
        return {"skipped_job_count": 0, "skipped_isoforms": []}
    statuses, has_resolution_context = program_rules._isoform_resolution_status_by_label(structured_goal)
    if not has_resolution_context:
        return {"skipped_job_count": 0, "skipped_isoforms": []}

    support_plan = (
        structured_goal.get("splice_switch_gapmer_plan")
        if isinstance(structured_goal.get("splice_switch_gapmer_plan"), dict)
        else {}
    )
    omitted_labels = {
        str(item.get("isoform_label") or "").strip()
        for item in support_plan.get("omitted_target_isoforms") or []
        if isinstance(item, dict) and str(item.get("isoform_label") or "").strip()
    }
    skipped_count = 0
    skipped_isoforms: List[str] = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        selection_meta = job.get("selection_meta") if isinstance(job.get("selection_meta"), dict) else {}
        isoform_label = str(
            selection_meta.get("isoform_label") or job.get("isoform_label") or ""
        ).strip()
        uniqueness_mode = str(selection_meta.get("gapmer_uniqueness_mode") or "").strip().lower()
        target_role = str(selection_meta.get("gapmer_target_role") or "").strip().lower()
        synthetic_support_job = uniqueness_mode == "pathogenic_preferred" and target_role in {"", "pathogenic"}
        status = statuses.get(isoform_label, "unknown")
        if not synthetic_support_job:
            continue
        if isoform_label not in omitted_labels and status not in {"skipped", "unresolved", "pending"}:
            continue
        reason = f"Skipped splice-switching support branch because isoform '{isoform_label}' is {status}."
        job["status"] = "skipped"
        job["skipped"] = True
        job["reason"] = reason
        skipped_count += 1
        if isoform_label:
            skipped_isoforms.append(isoform_label)
    if skipped_count:
        structured_goal[program_rules._design_jobs_key("gapmer")] = jobs
        final_payload[program_rules._design_jobs_key("gapmer")] = jobs
    return {
        "skipped_job_count": skipped_count,
        "skipped_isoforms": list(dict.fromkeys(skipped_isoforms)),
    }


def _design_job_skip_reason(job: Optional[Dict[str, Any]]) -> str:
    if not isinstance(job, dict):
        return ""
    explicit_status = str(job.get("status") or "").strip().lower()
    explicit_reason = str(job.get("reason") or "").strip()
    if explicit_status == "skipped" and explicit_reason:
        return explicit_reason

    region_rows = _normalize_region_rows(job.get("region_rows"))
    if region_rows or bool(job.get("allow_full_copy")):
        return ""

    selection_meta = job.get("selection_meta") if isinstance(job.get("selection_meta"), dict) else {}
    region_constraints = (
        selection_meta.get("region_constraints")
        if isinstance(selection_meta.get("region_constraints"), dict)
        else {}
    )
    applied_constraints = (
        region_constraints.get("applied_constraints")
        if isinstance(region_constraints.get("applied_constraints"), list)
        else []
    )
    constraint_exhausted = bool(selection_meta.get("constraint_exhausted"))
    try:
        constraint_count = int(region_constraints.get("constraint_count") or 0)
    except Exception:
        constraint_count = 0

    if constraint_exhausted or constraint_count > 0:
        detail_parts: List[str] = []

        def _coerce_optional_int(value: Any) -> Optional[int]:
            if value in (None, ""):
                return None
            try:
                return int(value)
            except Exception:
                return None

        base_row_count = _coerce_optional_int(region_constraints.get("base_row_count"))
        constrained_row_count = _coerce_optional_int(region_constraints.get("constrained_row_count"))
        if base_row_count is not None or constrained_row_count is not None:
            start_count = base_row_count if base_row_count is not None else "unknown"
            end_count = constrained_row_count if constrained_row_count is not None else 0
            detail_parts.append(f"Constraint collapse: {start_count} starting region(s) to {end_count}.")

        constraint_summaries: List[str] = []
        for constraint in applied_constraints[:4]:
            if not isinstance(constraint, dict):
                continue
            label = str(constraint.get("label") or constraint.get("constraint_id") or "constraint").strip()
            if not label:
                label = "constraint"
            try:
                candidate_row_count = int(constraint.get("candidate_row_count") or 0)
            except Exception:
                candidate_row_count = 0
            try:
                source_row_count = int(constraint.get("source_row_count") or 0)
            except Exception:
                source_row_count = 0
            constraint_summaries.append(
                f"{label}: {candidate_row_count} candidate region(s) from {source_row_count} source row(s)"
            )
        if constraint_summaries:
            detail_parts.append("Constraint results: " + "; ".join(constraint_summaries) + ".")

        reason = "Requested region constraints left no targetable regions for this job."
        if detail_parts:
            return reason + " " + " ".join(detail_parts)
        return reason

    return "No targetable regions were derived for this job."


def _design_job_empty_reason_code(job: Optional[Dict[str, Any]]) -> str:
    """Classify why an empty design job cannot execute."""
    if not isinstance(job, dict):
        return "planning_missing"
    explicit = str(job.get("empty_reason_code") or job.get("skip_code") or "").strip().lower()
    if explicit:
        return explicit
    selection_meta = job.get("selection_meta") if isinstance(job.get("selection_meta"), dict) else {}
    region_constraints = (
        selection_meta.get("region_constraints")
        if isinstance(selection_meta.get("region_constraints"), dict)
        else {}
    )
    try:
        constraint_count = int(region_constraints.get("constraint_count") or 0)
    except Exception:
        constraint_count = 0
    if bool(selection_meta.get("constraint_exhausted")) or constraint_count > 0:
        return "constraints_exhausted"
    reason = str(job.get("reason") or "").strip().lower()
    if "user" in reason and any(token in reason for token in ("skip", "omit", "declin")):
        return "user_skipped"
    if not selection_meta and not str(job.get("program_id") or "").strip():
        return "planning_missing"
    return "region_build_failed"


def _design_job_is_skipped(
    job: Optional[Dict[str, Any]],
    job_result: Optional[Dict[str, Any]] = None,
) -> bool:
    for source in (job_result, job):
        if not isinstance(source, dict):
            continue
        status = str(source.get("status") or "").strip().lower()
        if status == "skipped":
            return True
        skipped = _coerce_bool(source.get("skipped"))
        if skipped is True:
            return True
    return bool(_design_job_skip_reason(job))


def _design_request_requires_splice_eval(
    request_meta: Optional[Dict[str, Any]],
    *,
    fallback_goal: Optional[Dict[str, Any]] = None,
) -> bool:
    if isinstance(request_meta, dict):
        intent = str(request_meta.get("intent") or (fallback_goal or {}).get("intent") or "").strip().lower()
        target_region = stage_control._normalize_target_region(request_meta.get("target_region") or (fallback_goal or {}).get("target_region"))
        if intent == "binding" and target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
            return False
        explicit = _coerce_bool(request_meta.get("run_splice_eval"))
        if explicit is not None:
            return explicit
        has_program_signal = any(
            request_meta.get(key) not in (None, "", [])
            for key in ("program_id", "intent", "target_region", "site_kind", "site_context")
        )
        if has_program_signal:
            if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
                return False
            if _has_splice_objective_signal(request_meta) or _has_splice_objective_signal(fallback_goal):
                return True
            return intent in {"splice_modulation", "knockdown"}
    if not isinstance(fallback_goal, dict):
        return False
    explicit_goal = _coerce_bool(fallback_goal.get("run_splice_eval"))
    if explicit_goal is not None:
        return explicit_goal
    target_region = stage_control._normalize_target_region(fallback_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False
    if _has_splice_objective_signal(fallback_goal):
        return True
    intent = str(fallback_goal.get("intent") or "").strip().lower()
    return intent in {"splice_modulation", "knockdown"}


def _design_request_requires_splice_router(
    request_meta: Optional[Dict[str, Any]],
    *,
    fallback_goal: Optional[Dict[str, Any]] = None,
) -> bool:
    if isinstance(request_meta, dict):
        # Effect routing consumes predictions; biological splice intent is separate.
        if _coerce_bool(request_meta.get("run_splice_eval")) is False:
            return False
        intent = str(request_meta.get("intent") or (fallback_goal or {}).get("intent") or "").strip().lower()
        target_region = stage_control._normalize_target_region(request_meta.get("target_region") or (fallback_goal or {}).get("target_region"))
        if intent == "binding" and target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
            return False
        explicit = _coerce_bool(request_meta.get("run_splice_router"))
        if explicit is not None:
            return explicit
        has_program_signal = any(
            request_meta.get(key) not in (None, "", [])
            for key in ("program_id", "intent", "target_region", "site_kind", "site_context")
        )
        if has_program_signal:
            if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
                return False
            if _has_splice_objective_signal(request_meta) or _has_splice_objective_signal(fallback_goal):
                return True
            return intent == "splice_modulation"
    if not isinstance(fallback_goal, dict):
        return False
    if _coerce_bool(fallback_goal.get("run_splice_eval")) is False:
        return False
    explicit_goal = _coerce_bool(fallback_goal.get("run_splice_router"))
    if explicit_goal is not None:
        return explicit_goal
    target_region = stage_control._normalize_target_region(fallback_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "translation_start", "cds"}:
        return False
    if _has_splice_objective_signal(fallback_goal):
        return True
    intent = str(fallback_goal.get("intent") or "").strip().lower()
    return intent == "splice_modulation"


def _design_request_requires_steric_uniqueness(
    request_meta: Optional[Dict[str, Any]],
    *,
    fallback_goal: Optional[Dict[str, Any]] = None,
) -> bool:
    explicit_keys = (
        "run_steric_uniqueness",
        "run_uniqueness_scoring",
        "export_uniqueness_csv",
    )
    if isinstance(request_meta, dict):
        for key in explicit_keys:
            explicit = _coerce_bool(request_meta.get(key))
            if explicit is not None:
                return explicit
        if _design_request_requires_splice_eval(request_meta, fallback_goal=fallback_goal):
            return False
        has_program_signal = any(
            request_meta.get(key) not in (None, "", [])
            for key in ("program_id", "intent", "target_region", "site_kind", "site_context")
        )
        if has_program_signal:
            return True
    if not isinstance(fallback_goal, dict):
        return False
    for key in explicit_keys:
        explicit_goal = _coerce_bool(fallback_goal.get(key))
        if explicit_goal is not None:
            return explicit_goal
    return not _design_request_requires_splice_eval(None, fallback_goal=fallback_goal)


def _steric_jobs_requiring_uniqueness(
    final_payload: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    jobs = _get_design_jobs(final_payload, "steric")
    fallback_goal = structured_goal if isinstance(structured_goal, dict) else {}
    return [
        job
        for job in jobs
        if not _design_job_is_skipped(job)
        if _design_request_requires_steric_uniqueness(job, fallback_goal=fallback_goal)
    ]


def _steric_jobs_requiring_splice_eval(
    final_payload: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    return [
        job
        for job in _get_design_jobs(final_payload, "steric")
        if not _design_job_is_skipped(job)
        if _design_request_requires_splice_eval(job, fallback_goal=structured_goal)
    ]


def _steric_jobs_requiring_splice_router(
    final_payload: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    return [
        job
        for job in _get_design_jobs(final_payload, "steric")
        if not _design_job_is_skipped(job)
        if _design_request_requires_splice_router(job, fallback_goal=structured_goal)
    ]


def _design_program_for_job(
    structured_goal: Dict[str, Any],
    modality: str,
    job: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    programs = program_rules._design_programs(structured_goal, modality)
    if not programs:
        return None
    selection_meta = job.get("selection_meta") if isinstance(job.get("selection_meta"), dict) else {}
    program_id = str(job.get("program_id") or selection_meta.get("program_id") or "").strip()
    if program_id:
        for program in programs:
            if not isinstance(program, dict):
                continue
            if str(program.get("program_id") or "").strip() == program_id:
                return program
    job_label = str(job.get("label") or "").strip().lower()
    if job_label:
        for program in programs:
            if not isinstance(program, dict):
                continue
            program_label = str(program.get("label") or program.get("objective") or "").strip().lower()
            if program_label and program_label == job_label:
                return program
    return None


def _resolve_gapmer_job_iso_label(
    *,
    job: Dict[str, Any],
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    fallback_iso_label: Optional[str],
    runtime: Any,
) -> str:
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return str(fallback_iso_label or "")

    def _match_isoform_label(candidate: Any) -> str:
        text = str(candidate or "").strip()
        if not text:
            return ""
        if text in isoform_transcripts:
            return text
        for label, entry in isoform_transcripts.items():
            if not isinstance(entry, dict):
                continue
            transcript_id = str(entry.get("transcript_id") or entry.get("id") or "").strip()
            if transcript_id and transcript_id == text:
                return str(label)
        return ""

    selection_meta = job.get("selection_meta") if isinstance(job.get("selection_meta"), dict) else {}
    for candidate in (
        selection_meta.get("isoform_label"),
        job.get("isoform_label"),
        job.get("transcript_id"),
    ):
        matched = _match_isoform_label(candidate)
        if matched:
            return matched

    program = _design_program_for_job(structured_goal, "gapmer", job)
    selector = getattr(runtime, "_select_design_program_isoform_label", None)
    if callable(selector) and isinstance(program, dict):
        try:
            matched = _match_isoform_label(selector(isoform_transcripts, program, fallback_iso_label))
        except Exception:
            matched = ""
        if matched:
            return matched

    matched_fallback = _match_isoform_label(fallback_iso_label)
    if matched_fallback:
        return matched_fallback
    return str(next(iter(isoform_transcripts.keys()), ""))


def _merge_design_job_jsons(
    *,
    final_payload: Dict[str, Any],
    modality: str,
    result_key: str,
    output_path: str,
    notes: str,
) -> Dict[str, Any]:
    from aso_agents import pipeline_tools as pipeline_api
    results = final_payload.get(program_rules._design_results_key(modality))
    results_by_job = results if isinstance(results, dict) else {}
    source_paths: List[str] = []
    source_annotations: List[Dict[str, Any]] = []
    for job in _get_design_jobs(final_payload, modality):
        if not isinstance(job, dict):
            continue
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            continue
        job_result = results_by_job.get(job_id)
        if not isinstance(job_result, dict):
            continue
        result_path = str(job_result.get(result_key) or "").strip()
        if result_path and Path(result_path).exists():
            source_paths.append(result_path)
            source_annotations.append({key: value for key, value in {
                "job_id": job_id, "program_id": job.get("program_id"),
                "job_label": job.get("label"), "source_modality": modality,
                "executed_reference": job_result.get("executed_reference"),
            }.items() if value not in (None, "")})
    if not source_paths:
        return {"error": f"no_{modality}_job_paths_for_{result_key}"}
    return pipeline_api._merge_tiles_json_outputs(
        source_paths=source_paths,
        output_path=output_path,
        notes=notes,
        source_annotations=source_annotations,
    )
