"""Materialize region constraints in the requested coordinate system."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    constraints as constraint_rules, construction as region_builder, intake as goal_intake,
    motifs as motif_rules, overlap as overlap_rules, programs as program_rules,
    region_rows as row_geometry, splice_plan as splice_planning, splice_sites as site_mapping,
    strategy as strategy_rules, tile_files, transcript_choice as reference_choice,
)
from aso_agents.goal_values import (
    normalize_design_program_site_kind as _normalize_design_program_site_kind, parse_bool as _coerce_bool,
)


def _build_exon_constraint_rows(
    *,
    constraint: Dict[str, Any],
    iso_label: str,
    transcript_entry: Dict[str, Any],
) -> Tuple[List[List[Any]], List[List[Any]], Dict[str, Any]]:
    from aso_agents.exon_identity_clarification import execution_exon_identity
    identity = execution_exon_identity(transcript_entry or {}, constraint.get('exon_label'))
    exon_label = (constraint.get('exon_index') or (identity or {}).get('resolved_transcript_ordinal')
                  or constraint_rules._coerce_standard_exon_constraint_label(constraint.get("exon_label")))
    fallback_label = f"exon_{exon_label}" if exon_label else "exon_region"
    label = str(constraint.get("label") or fallback_label).strip()
    if exon_label is None or not isinstance(transcript_entry, dict):
        return [], [], {"status": "empty", "reason": "exon_label_or_transcript_missing"}
    exons_tx = region_builder._ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    exon_entry = None
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            if int(exon.get("index")) == int(exon_label):
                exon_entry = exon
                break
        except Exception:
            continue
    if not isinstance(exon_entry, dict):
        return [], [], {
            "status": "empty",
            "reason": "exon_not_found",
            "exon_label": exon_label,
            "isoform_label": iso_label,
        }
    try:
        cdna_start = int(exon_entry.get("cdna_start"))
        cdna_end = int(exon_entry.get("cdna_end"))
    except Exception:
        return [], [], {
            "status": "empty",
            "reason": "exon_cdna_coordinates_missing",
            "exon_label": exon_label,
            "isoform_label": iso_label,
        }
    if cdna_end < cdna_start:
        cdna_start, cdna_end = cdna_end, cdna_start
    strand = row_geometry._strand_char(transcript_entry.get("strand") or (transcript_entry.get("metadata") or {}).get("strand"), "+")
    tx_label = str(transcript_entry.get("transcript_id") or transcript_entry.get("id") or iso_label).strip() or str(iso_label)
    cdna_rows = [[tx_label, max(0, cdna_start - 1), cdna_end, label, 0, strand]]

    genomic_rows: List[List[Any]] = []
    try:
        exon_start = int(exon_entry.get("start"))
        exon_end = int(exon_entry.get("end"))
    except Exception:
        exon_start = exon_end = 0
    chrom_raw = (
        transcript_entry.get("chrom")
        or (transcript_entry.get("metadata") or {}).get("seq_region_name")
        or exon_entry.get("seq_region_name")
    )
    chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
    chrom = chrom_norm or chrom_short or chrom_raw
    if chrom and exon_start and exon_end:
        genomic_start = min(exon_start, exon_end)
        genomic_end = max(exon_start, exon_end)
        genomic_rows.append([str(chrom), max(0, genomic_start - 1), genomic_end, label, 0, strand])

    summary = {
        "status": "materialized" if cdna_rows or genomic_rows else "empty",
        "source_type": "exon",
        "exon_label": exon_label,
        "isoform_label": iso_label,
        "transcript_id": tx_label,
        "cdna_rows": len(cdna_rows),
        "genomic_rows": len(genomic_rows),
    }
    return genomic_rows, cdna_rows, summary


def _constraint_reference_isoform_labels(
    constraint: Dict[str, Any],
    *,
    iso_label: str,
    transcript_entry: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]],
) -> List[str]:
    labels: List[str] = []
    if iso_label:
        labels.append(str(iso_label))
    transcript_keys = {
        row_geometry._constraint_transcript_id_key(constraint.get("transcript_id")),
        row_geometry._constraint_transcript_id_key(constraint.get("exon_numbering_transcript_id")),
        row_geometry._constraint_transcript_id_key(
            (constraint.get("splice_relative_window") or {}).get("reference_transcript_id")
            if isinstance(constraint.get("splice_relative_window"), dict)
            else None
        ),
        row_geometry._constraint_transcript_id_key(transcript_entry.get("transcript_id") if isinstance(transcript_entry, dict) else None),
        row_geometry._constraint_transcript_id_key(transcript_entry.get("id") if isinstance(transcript_entry, dict) else None),
    }
    transcript_keys.discard("")
    if isinstance(isoform_transcripts, dict):
        for label, entry in isoform_transcripts.items():
            if not isinstance(entry, dict):
                continue
            candidate_keys = {
                row_geometry._constraint_transcript_id_key(label),
                row_geometry._constraint_transcript_id_key(entry.get("transcript_id")),
                row_geometry._constraint_transcript_id_key(entry.get("id")),
                row_geometry._constraint_transcript_id_key(
                    (entry.get("metadata") or {}).get("id") if isinstance(entry.get("metadata"), dict) else None
                ),
            }
            candidate_keys.discard("")
            if transcript_keys and transcript_keys & candidate_keys:
                labels.append(str(label))
    return list(dict.fromkeys(label for label in labels if label))


def _splice_relative_reference_direction(
    structured_goal: Optional[Dict[str, Any]],
    reference_labels: List[str],
) -> str:
    if not isinstance(structured_goal, dict) or not reference_labels:
        return ""
    reference_set = {str(label) for label in reference_labels if label}
    reference_tx_keys = {row_geometry._constraint_transcript_id_key(label) for label in reference_set}
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list):
        objectives = []
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        objective_labels = {
            str(objective.get("isoform_label") or "").strip(),
            str(objective.get("transcript_id") or "").strip(),
            str(objective.get("target_transcript_id") or "").strip(),
        }
        objective_labels.discard("")
        objective_tx_keys = {row_geometry._constraint_transcript_id_key(label) for label in objective_labels}
        if not (reference_set & objective_labels or reference_tx_keys & objective_tx_keys):
            continue
        direction = str(objective.get("desired_abundance") or objective.get("desired_delta") or "").strip().lower()
        if direction in {"increase", "decrease"}:
            return direction
    desired_effect = str(structured_goal.get("desired_effect") or "").strip().lower()
    if desired_effect == "inclusion":
        return "increase"
    if desired_effect == "skipping":
        return "decrease"
    return ""


def _find_transcript_exon_entry(exons_tx: List[Dict[str, Any]], exon_label: int) -> Optional[Dict[str, Any]]:
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            if int(exon.get("index")) == int(exon_label):
                return exon
        except Exception:
            continue
    return None


def _explicit_target_mapped_exon(
    *,
    structured_goal: Dict[str, Any],
    iso_label: str,
    transcript_entry: Dict[str, Any],
    requested_exon_label: int,
) -> Tuple[Optional[int], Dict[str, Any]]:
    targets = structured_goal.get("explicit_splice_targets")
    if not isinstance(targets, list) or not targets:
        return None, {}
    transcript_keys = {
        row_geometry._constraint_transcript_id_key(iso_label),
        row_geometry._constraint_transcript_id_key(transcript_entry.get("transcript_id")),
        row_geometry._constraint_transcript_id_key(transcript_entry.get("id")),
    }
    transcript_keys.discard("")
    exons_tx = region_builder._ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    candidate_exons: Dict[int, List[int]] = {}
    for target_index, target in enumerate(targets):
        if not isinstance(target, dict):
            continue
        target_requested_exon = constraint_rules._coerce_standard_exon_constraint_label(
            target.get("requested_exon_label")
        )
        if (
            target_requested_exon is None
            or int(target_requested_exon) != int(requested_exon_label)
        ):
            continue
        target_transcript_keys = {
            row_geometry._constraint_transcript_id_key(target.get("transcript_id")),
            row_geometry._constraint_transcript_id_key(target.get("base_isoform_label")),
        }
        target_transcript_keys.discard("")
        if target_transcript_keys and not transcript_keys.intersection(
            target_transcript_keys
        ):
            continue
        try:
            target_start = min(int(target.get("start")), int(target.get("end")))
            target_end = max(int(target.get("start")), int(target.get("end")))
        except (TypeError, ValueError):
            continue
        for exon in exons_tx:
            if not isinstance(exon, dict):
                continue
            try:
                exon_index = int(exon.get("index"))
                exon_start = min(int(exon.get("start")), int(exon.get("end")))
                exon_end = max(int(exon.get("start")), int(exon.get("end")))
            except (TypeError, ValueError):
                continue
            if max(target_start, exon_start) > min(target_end, exon_end):
                continue
            candidate_exons.setdefault(exon_index, []).append(target_index)
    if len(candidate_exons) != 1:
        return None, {}
    exon_index, target_indexes = next(iter(candidate_exons.items()))
    return exon_index, {
        "source": "explicit_splice_target_mapping",
        "requested_exon_label": int(requested_exon_label),
        "resolved_exon_label": int(exon_index),
        "explicit_target_indexes": sorted(set(target_indexes)),
    }


def _resolve_splice_relative_effective_exon(
    *,
    constraint: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]],
    iso_label: str,
    transcript_entry: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]],
    requested_exon_label: int,
    requested_site: str,
) -> Tuple[int, Dict[str, Any]]:
    from aso_agents.exon_identity_clarification import execution_exon_identity
    identity = execution_exon_identity(transcript_entry, requested_exon_label)
    explicit_index = constraint.get('exon_index') or (constraint.get('splice_relative_window') or {}).get('exon_index')
    if type(explicit_index) is int and explicit_index > 0:
        return explicit_index, {'source': 'explicit_transcript_ordinal', 'requested_exon_label': requested_exon_label,
                                'resolved_exon_label': explicit_index}
    if identity:
        return identity['resolved_transcript_ordinal'], {'source': identity['status'],
            'requested_exon_label': requested_exon_label,
            'resolved_exon_label': identity['resolved_transcript_ordinal']}
    from aso_agents.curated_exon_nomenclature import VERIFIED_NOMENCLATURE_STATUSES
    metadata: Dict[str, Any] = {
        "source": "transcript_exon_index",
        "requested_exon_label": int(requested_exon_label),
    }
    if isinstance(structured_goal, dict):
        explicitly_mapped_exon, explicit_metadata = _explicit_target_mapped_exon(
            structured_goal=structured_goal,
            iso_label=iso_label,
            transcript_entry=transcript_entry,
            requested_exon_label=int(requested_exon_label),
        )
        if explicitly_mapped_exon is not None:
            return int(explicitly_mapped_exon), explicit_metadata

    nomenclature_resolution = splice_planning._cached_authoritative_exon_nomenclature_mapping(
        transcript_entry,
        int(requested_exon_label),
    )
    if nomenclature_resolution.get("status") in VERIFIED_NOMENCLATURE_STATUSES:
        resolved_ordinal = nomenclature_resolution.get(
            "resolved_transcript_ordinal"
        )
        if isinstance(resolved_ordinal, int) and not isinstance(
            resolved_ordinal, bool
        ):
            mapping_metadata = {
                "source": "authoritative_exon_nomenclature_mapping",
                "requested_exon_label": int(requested_exon_label),
                "resolved_exon_label": int(resolved_ordinal),
                "authoritative_relation_mapping": True,
            }
            for field in (
                "refseq_accession",
                "evidence_quote",
                "evidence_refs",
                "xref_sha256",
                "source_sha256",
                "ordered_biological_labels",
                "reason",
                "checker_reason",
            ):
                if nomenclature_resolution.get(field) is not None:
                    mapping_metadata[field] = deepcopy(
                        nomenclature_resolution.get(field)
                    )
            return int(resolved_ordinal), mapping_metadata

    if not isinstance(structured_goal, dict):
        return int(requested_exon_label), metadata

    splice_plan = structured_goal.get("splice_site_plan")
    if not isinstance(splice_plan, list) or not splice_plan:
        return int(requested_exon_label), metadata

    reference_labels = _constraint_reference_isoform_labels(
        constraint,
        iso_label=iso_label,
        transcript_entry=transcript_entry,
        isoform_transcripts=isoform_transcripts,
    )
    target_direction = _splice_relative_reference_direction(structured_goal, reference_labels)
    if target_direction not in {"increase", "decrease"}:
        return int(requested_exon_label), metadata

    candidates: List[Tuple[Tuple[int, int, int, int, str], Dict[str, Any], int]] = []
    for entry in splice_plan:
        if not isinstance(entry, dict):
            continue
        exon_indices = entry.get("exon_indices")
        if not isinstance(exon_indices, dict):
            continue
        ref_exon_idx = None
        matched_ref = ""
        for ref_label in reference_labels:
            if ref_label not in exon_indices:
                continue
            try:
                ref_exon_idx = int(exon_indices.get(ref_label))
            except Exception:
                ref_exon_idx = None
            if ref_exon_idx is not None:
                matched_ref = ref_label
                break
        if ref_exon_idx is None:
            continue

        delta_per_isoform = entry.get("delta_per_isoform")
        ref_direction = ""
        if isinstance(delta_per_isoform, dict):
            for ref_label in reference_labels:
                direction = str(delta_per_isoform.get(ref_label) or "").strip().lower()
                if direction in {"increase", "decrease"}:
                    ref_direction = direction
                    break
        if not ref_direction:
            ref_direction = str(entry.get("delta_direction") or "").strip().lower()
        if ref_direction != target_direction:
            continue

        uniqueness = str(entry.get("uniqueness") or "").strip().lower()
        non_shared = uniqueness == "unique" or entry.get("covers_all_isoforms") is False
        if not non_shared:
            continue

        site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
        try:
            position = int(entry.get("position"))
        except Exception:
            position = 0
        score = (
            0 if site_kind == requested_site else 1,
            0 if ref_exon_idx != int(requested_exon_label) else 1,
            position,
            ref_exon_idx,
            str(site_kind),
        )
        candidate = dict(entry)
        candidate["_matched_reference_label"] = matched_ref
        candidates.append((score, candidate, ref_exon_idx))

    if not candidates:
        return int(requested_exon_label), metadata

    candidates.sort(key=lambda item: item[0])
    _score, entry, resolved_exon_label = candidates[0]
    metadata.update(
        {
            "source": "splice_site_plan_route_signal",
            "resolved_exon_label": int(resolved_exon_label),
            "anchor_site_label": site_mapping._canonical_site_label(entry),
            "anchor_site": entry.get("site") or entry.get("site_kind"),
            "anchor_position": entry.get("position"),
            "anchor_delta_direction": entry.get("delta_direction"),
            "matched_reference_label": entry.get("_matched_reference_label"),
            "target_direction": target_direction,
        }
    )
    return int(resolved_exon_label), metadata


def _build_splice_relative_window_rows(
    *,
    constraint: Dict[str, Any],
    iso_label: str,
    transcript_entry: Dict[str, Any],
    structured_goal: Optional[Dict[str, Any]] = None,
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    window = constraint.get("splice_relative_window") if isinstance(constraint.get("splice_relative_window"), dict) else {}
    exon_label = constraint_rules._coerce_standard_exon_constraint_label(
        window.get("exon_label")
        if window.get("exon_label") is not None
        else constraint.get("exon_label", window.get('exon_index', constraint.get('exon_index')))
    )
    site = constraint_rules._normalize_splice_anchor_site(window.get("anchor_site") or window.get("splice_site") or constraint.get("anchor_site"))
    rel_start = constraint_rules._coerce_relative_offset(window.get("relative_start_nt"))
    rel_end = constraint_rules._coerce_relative_offset(window.get("relative_end_nt"))
    fallback_label = f"{site or 'splice'}_relative_window_exon_{exon_label}" if exon_label else "splice_relative_window"
    label = str(constraint.get("label") or window.get("feature_name") or fallback_label).strip()
    if exon_label is None or site not in {"acceptor", "donor"} or rel_start is None or rel_end is None:
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "relative_window_fields_missing",
            "exon_label": exon_label,
            "anchor_site": site,
        }
    if not isinstance(transcript_entry, dict):
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "transcript_missing",
            "exon_label": exon_label,
            "anchor_site": site,
        }
    exons_tx = region_builder._ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    effective_exon_label, anchor_resolution = _resolve_splice_relative_effective_exon(
        constraint=constraint,
        structured_goal=structured_goal,
        iso_label=iso_label,
        transcript_entry=transcript_entry,
        isoform_transcripts=isoform_transcripts,
        requested_exon_label=int(exon_label),
        requested_site=site,
    )
    exon_entry = _find_transcript_exon_entry(exons_tx, effective_exon_label)
    if not isinstance(exon_entry, dict):
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "exon_not_found",
            "exon_label": exon_label,
            "resolved_exon_label": effective_exon_label,
            "anchor_resolution": anchor_resolution,
            "anchor_site": site,
            "isoform_label": iso_label,
        }
    try:
        exon_start = int(exon_entry.get("start"))
        exon_end = int(exon_entry.get("end"))
    except Exception:
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "exon_genomic_coordinates_missing",
            "exon_label": exon_label,
            "resolved_exon_label": effective_exon_label,
            "anchor_resolution": anchor_resolution,
            "anchor_site": site,
            "isoform_label": iso_label,
        }
    start_bp = min(exon_start, exon_end)
    end_bp = max(exon_start, exon_end)
    strand = row_geometry._strand_char(transcript_entry.get("strand") or (transcript_entry.get("metadata") or {}).get("strand"), "+")
    if strand == "-":
        anchor_pos = end_bp if site == "acceptor" else start_bp
        genomic_a = anchor_pos - int(rel_end)
        genomic_b = anchor_pos - int(rel_start)
    else:
        anchor_pos = start_bp if site == "acceptor" else end_bp
        genomic_a = anchor_pos + int(rel_start)
        genomic_b = anchor_pos + int(rel_end)
    span_start = max(1, min(genomic_a, genomic_b))
    span_end = max(genomic_a, genomic_b)
    if span_end < span_start:
        span_end = span_start
    chrom_raw = (
        transcript_entry.get("chrom")
        or (transcript_entry.get("metadata") or {}).get("seq_region_name")
        or exon_entry.get("seq_region_name")
    )
    chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
    chrom = chrom_norm or chrom_short or chrom_raw
    if not chrom:
        return [], {
            "status": "empty",
            "source_type": "splice_relative_window",
            "reason": "chromosome_missing",
            "exon_label": exon_label,
            "anchor_site": site,
            "isoform_label": iso_label,
        }
    rows = [[str(chrom), max(0, int(span_start) - 1), int(span_end), label, 0, strand]]
    summary = {
        "status": "materialized",
        "source_type": "splice_relative_window",
        "exon_label": exon_label,
        "resolved_exon_label": int(effective_exon_label),
        "anchor_site": site,
        "anchor_position": int(anchor_pos),
        "anchor_resolution": anchor_resolution,
        "relative_start_nt": int(rel_start),
        "relative_end_nt": int(rel_end),
        "isoform_label": iso_label,
        "transcript_id": str(transcript_entry.get("transcript_id") or transcript_entry.get("id") or iso_label),
        "genomic_rows": len(rows),
    }
    if bool(anchor_resolution.get("authoritative_relation_mapping")):
        summary["authoritative_relation_mapping"] = True
    if window.get("feature_name"):
        summary["feature_name"] = window.get("feature_name")
    return rows, summary


def _materialize_user_provided_interval_rows(
    constraint: Dict[str, Any], *, default_transcript_id: Optional[str] = None,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    intervals = constraint.get("intervals_bed0_half_open")
    if not isinstance(intervals, list) or not intervals:
        return [], {}
    default_strand = row_geometry._strand_char(constraint.get("strand"), "+")
    convention = str(constraint.get("coordinate_convention") or "").strip().lower()
    transcript_space = (constraint.get("coordinate_space") == "cdna"
                        or convention.startswith(("mature_transcript_", "cdna_")))
    constraint_reference = str(
        constraint.get("transcript_id") or constraint.get("reference_transcript") or ""
    ).strip()
    rows: List[List[Any]] = []
    for idx, interval in enumerate(intervals, start=1):
        if not isinstance(interval, dict):
            continue
        chrom = str(
            interval.get("chrom") or interval.get("transcript_id")
            or interval.get("reference_transcript") or ""
        ).strip()
        if transcript_space:
            # Intake can retain the interval bounds but omit a redundant
            # transcript reference from each row. Inherit only an explicit,
            # unambiguous reference from the enclosing constraint/program.
            if chrom and constraint_reference and chrom != constraint_reference:
                continue
            chrom = chrom or constraint_reference or str(default_transcript_id or "").strip()
        try:
            start = int(interval.get("start"))
            end = int(interval.get("end"))
        except Exception:
            continue
        if not chrom or end <= start:
            continue
        name = str(
            interval.get("name")
            or interval.get("label")
            or constraint.get("label")
            or constraint.get("constraint_id")
            or f"user_interval_{idx}"
        ).strip()
        try:
            score = int(interval.get("score") if interval.get("score") is not None else constraint.get("score") or 0)
        except Exception:
            score = 0
        strand = row_geometry._strand_char(interval.get("strand") or default_strand, default_strand)
        rows.append([chrom, start, end, name, score, strand])
    summary = {
        "status": "materialized" if rows else "empty",
        "source": "user_provided_intervals",
        "interval_count": len(intervals),
        "row_count": len(rows),
        "coordinate_space": "genomic",
    }
    return rows, summary


def _materialize_region_constraint_entry(
    *,
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    run_dir: str,
    constraint: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
    iso_label_primary: Optional[str] = None,
) -> Dict[str, Any]:
    materialized = deepcopy(constraint) if isinstance(constraint, dict) else {}
    source_type = str(materialized.get("source_type") or "").strip()
    summary: Dict[str, Any] = {}
    if source_type == "transcript_feature":
        from aso_agents.transcript_features import materialize_feature
        return materialize_feature(materialized, isoform_transcripts or {}, iso_label_primary)

    # An empty explicit interval list is not a genomic interval. Intake may
    # nevertheless emit one alongside two agreeing, typed exon selectors. In
    # that narrow case recover the already requested exon rather than letting
    # the empty interval erase the valid target. Conflicting or absent typed
    # selectors, and any supplied interval rows, retain their usual behavior.
    if (
        source_type == "explicit_rows"
        and materialized.get("rows") in (None, [])
        and materialized.get("intervals_bed0_half_open") in (None, [])
    ):
        program_exons = {
            (row_geometry._constraint_transcript_id_key(program.get("transcript_id")),
             constraint_rules._coerce_standard_exon_constraint_label(program.get("exon_label")))
            for program in program_rules._iter_design_programs(structured_goal)
            if isinstance(program, dict)
            and str(program.get("target_type") or "").strip() == "exon"
            and _coerce_bool(program.get("focus_exons_only")) is True
        }
        evaluation_exons = {
            (row_geometry._constraint_transcript_id_key(target.get("transcript_id")),
             constraint_rules._coerce_standard_exon_constraint_label(target.get("exon_label")))
            for target in structured_goal.get("evaluation_targets", [])
            if isinstance(target, dict)
            and str(target.get("target_type") or "").strip() == "exon"
        }
        if len(program_exons) == 1 and program_exons == evaluation_exons:
            transcript_key, exon_label = next(iter(program_exons))
            hint_tx = row_geometry._constraint_transcript_id_key(
                materialized.get("transcript_id") or materialized.get("exon_numbering_transcript_id")
            )
            hint_exon = constraint_rules._coerce_standard_exon_constraint_label(materialized.get("exon_label"))
            if (transcript_key and exon_label is not None
                    and (not hint_tx or hint_tx == transcript_key)
                    and (hint_exon is None or hint_exon == exon_label)):
                materialized.pop("rows", None)
                materialized.pop("intervals_bed0_half_open", None)
                materialized["source_type"] = "exon"
                materialized["transcript_id"] = next(
                    str(program.get("transcript_id"))
                    for program in program_rules._iter_design_programs(structured_goal)
                    if row_geometry._constraint_transcript_id_key(program.get("transcript_id")) == transcript_key
                )
                materialized["exon_label"] = exon_label
                materialized["empty_explicit_rows_recovered_from_typed_exon"] = True
                source_type = "exon"

    program_transcripts = {
        str(program.get("transcript_id") or "").strip()
        for program in program_rules._iter_design_programs(structured_goal)
        if isinstance(program, dict) and str(program.get("transcript_id") or "").strip()
    }
    default_transcript_id = next(iter(program_transcripts)) if len(program_transcripts) == 1 else None
    explicit_interval_rows, explicit_interval_summary = _materialize_user_provided_interval_rows(
        materialized, default_transcript_id=default_transcript_id,
    )
    if explicit_interval_rows or explicit_interval_summary:
        convention = str(materialized.get("coordinate_convention") or "").strip().lower()
        from aso_agents.gapmer_selectivity import resolve_catalog_label
        catalog = isoform_transcripts if isinstance(isoform_transcripts, dict) else {}
        from aso_agents.region_projection import bind_transcript_interval_reference
        explicit_interval_rows, reference_binding = bind_transcript_interval_reference(
            explicit_interval_rows, materialized, catalog, default_transcript_id)
        reference_labels = [resolve_catalog_label(row[0], catalog, catalog)
                            for row in explicit_interval_rows]
        reference_bound = bool(reference_labels) and all(
            label and str(row[0]).casefold() in {
                str(value).casefold() for value in (
                    catalog[label].get('transcript_id'), catalog[label].get('id'),
                    catalog[label].get('versioned_id'),
                    (catalog[label].get('metadata') or {}).get('versioned_id')) if value}
            for row, label in zip(explicit_interval_rows, reference_labels))
        if (materialized.get("coordinate_space") == "cdna"
                or convention.startswith(("mature_transcript_", "cdna_")) or reference_bound):
            # Interval dictionaries carry BED0 bounds even when their reference is
            # a mature transcript. Keep that coordinate space; chromosome-span
            # checks and assembly liftover apply only to genomic intervals.
            valid_rows = []
            rejected = []
            for row in explicit_interval_rows:
                reference = str(row[0])
                matched = resolve_catalog_label(reference, catalog, catalog)
                matches = [catalog[matched]] if matched else []
                cdna_length = sum(int(exon['end']) - int(exon['start']) + 1
                                  for entry in matches for exon in entry.get('exons_tx') or [])
                if len(matches) == 1 and 0 <= int(row[1]) < int(row[2]) <= cdna_length:
                    valid_rows.append(row)
                else:
                    rejected.append({"row": row, "reason": "transcript_identity_or_cdna_bounds_unresolved"})
            materialized["coordinate_space"] = "cdna"
            materialized["materialized_rows"] = valid_rows
            materialized["materialized_cdna_rows"] = deepcopy(valid_rows)
            materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
                materialized.get("aso_overlap_requirement")
            ) or "any_overlap"
            materialized["materialization_summary"] = {
                **explicit_interval_summary,
                "status": "materialized" if len(valid_rows) == len(explicit_interval_rows) else "partially_materialized" if valid_rows else "unresolved",
                "coordinate_space": "cdna", "validated_reference_rows": len(valid_rows),
                "reference_identity_resolution": reference_labels,
                "transcript_reference_binding": reference_binding,
                "original_declared_coordinate_space": constraint.get("coordinate_space"),
                "rejected_rows": rejected, "row_count": len(valid_rows),
            }
            materialized["row_count"] = len(valid_rows)
            return materialized
        from aso_agents.coordinate_conversion import convert_rows
        explicit_interval_rows, conversion_summary = convert_rows(
            explicit_interval_rows, materialized, structured_goal, run_dir)
        explicit_interval_summary.update(conversion_summary)
        explicit_interval_summary["row_count"] = len(explicit_interval_rows)
        rbp_request = materialized.get("rbp_binding") if isinstance(materialized.get("rbp_binding"), dict) else {}
        mirna_request = materialized.get("mirna_binding") if isinstance(materialized.get("mirna_binding"), dict) else {}
        overlap_requirement = (
            materialized.get("aso_overlap_requirement")
            or rbp_request.get("aso_overlap_requirement")
            or mirna_request.get("aso_overlap_requirement")
        )
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = explicit_interval_rows
        materialized["materialized_cdna_rows"] = []
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(overlap_requirement) or "any_overlap"
        materialized["materialization_summary"] = explicit_interval_summary
        materialized["row_count"] = len(explicit_interval_rows)
        return materialized

    if source_type == "rbp_binding":
        rbp_request = materialized.get("rbp_binding") if isinstance(materialized.get("rbp_binding"), dict) else {}
        rows, summary = row_geometry._materialize_rbp_binding_rows(rbp_request, structured_goal, run_dir)
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = rows
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement") or rbp_request.get("aso_overlap_requirement")
        )
        materialized["materialization_summary"] = summary
        materialized["row_count"] = len(rows)
        return materialized

    if source_type == "mirna_binding":
        mirna_request = materialized.get("mirna_binding") if isinstance(materialized.get("mirna_binding"), dict) else {}
        rows, cdna_rows, summary = row_geometry._materialize_mirna_binding_rows(mirna_request, structured_goal, run_dir)
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = rows
        materialized["materialized_cdna_rows"] = cdna_rows
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement") or mirna_request.get("aso_overlap_requirement")
        ) or "any_overlap"
        materialized["materialization_summary"] = summary
        materialized["row_count"] = len(rows)
        return materialized

    if source_type == "exon":
        iso_label, transcript_entry = row_geometry._select_exon_constraint_isoform(
            materialized,
            isoform_transcripts or {},
            iso_label_primary,
        )
        rows, cdna_rows, summary = _build_exon_constraint_rows(
            constraint=materialized,
            iso_label=str(iso_label or ""),
            transcript_entry=transcript_entry or {},
        )
        materialized["coordinate_space"] = "cdna"
        materialized["materialized_rows"] = rows
        materialized["materialized_cdna_rows"] = cdna_rows
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement")
        ) or "any_overlap"
        materialized["materialization_summary"] = summary
        if materialized.get("empty_explicit_rows_recovered_from_typed_exon"):
            materialized["materialization_summary"]["empty_explicit_rows_recovered_from_typed_exon"] = True
        materialized["row_count"] = len(cdna_rows) or len(rows)
        return materialized

    if source_type == "splice_relative_window":
        iso_label, transcript_entry = row_geometry._select_exon_constraint_isoform(
            materialized,
            isoform_transcripts or {},
            iso_label_primary,
        )
        rows, summary = _build_splice_relative_window_rows(
            constraint=materialized,
            iso_label=str(iso_label or ""),
            transcript_entry=transcript_entry or {},
            structured_goal=structured_goal,
            isoform_transcripts=isoform_transcripts or {},
        )
        materialized["coordinate_space"] = "genomic"
        materialized["materialized_rows"] = rows
        materialized["materialized_cdna_rows"] = []
        materialized["aso_overlap_requirement"] = overlap_rules._normalize_aso_overlap_requirement(
            materialized.get("aso_overlap_requirement")
        ) or "full_containment"
        materialized["materialization_summary"] = summary
        materialized["row_count"] = len(rows)
        return materialized

    if source_type == "motif_tiling":
        motif_request = materialized.get("motif_tiling") if isinstance(materialized.get("motif_tiling"), dict) else {}
        target_level = overlap_rules._normalize_motif_target_level(motif_request.get("target_level"))
        goal_for_motif = deepcopy(structured_goal)
        goal_for_motif["motif_tiling"] = deepcopy(motif_request)
        materialized["materialization_summary"] = {
            "motifs": motif_request.get("motifs") or [],
            "motifs_input": motif_request.get("motifs_input") or motif_request.get("motifs") or [],
            "motif_input_alphabet": motif_request.get("motif_input_alphabet"),
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(
                materialized.get("aso_overlap_requirement") or motif_request.get("aso_overlap_requirement")
            ),
            "target_level": target_level,
            "status": "deferred",
        }
        if target_level == "mature_mrna" and isinstance(isoform_transcripts, dict) and isoform_transcripts:
            cdna_rows, cdna_summary = motif_rules._build_motif_cdna_rows(goal_for_motif, isoform_transcripts, iso_label_primary)
            genomic_rows, _, genomic_summary = region_builder._build_mature_motif_projected_rows(goal_for_motif)
            materialized["materialized_cdna_rows"] = cdna_rows
            materialized["materialized_rows"] = genomic_rows
            materialized["coordinate_space"] = "cdna"
            materialized["materialization_summary"] = {
                "motifs": motif_request.get("motifs") or [],
                "motifs_input": motif_request.get("motifs_input") or motif_request.get("motifs") or [],
                "motif_input_alphabet": motif_request.get("motif_input_alphabet"),
                "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(
                    materialized.get("aso_overlap_requirement") or motif_request.get("aso_overlap_requirement")
                ),
                "target_level": target_level,
                "status": "materialized",
                "cdna_summary": cdna_summary,
                "genomic_projection_summary": genomic_summary,
            }
            materialized["row_count"] = len(cdna_rows) or len(genomic_rows)
            if motif_request == structured_goal.get("motif_tiling"):
                if cdna_rows:
                    structured_goal["motif_cdna_rows"] = cdna_rows
                    final_payload["motif_cdna_rows"] = deepcopy(cdna_rows)
                if cdna_summary:
                    structured_goal["motif_tiling_result_cdna"] = cdna_summary
                    final_payload["motif_tiling_result_cdna"] = deepcopy(cdna_summary)
                    structured_goal["motif_tiling_result"] = cdna_summary
                    final_payload["motif_tiling_result"] = deepcopy(cdna_summary)
            return materialized
        return materialized

    if source_type == "explicit_rows":
        rows = constraint_rules._normalize_constraint_rows_payload(
            materialized.get("rows"),
            coordinate_space=str(materialized.get("coordinate_space") or "genomic"),
            coordinate_convention=materialized.get("coordinate_convention"),
        )
        conversion_summary = {}
        if str(materialized.get("coordinate_space") or "genomic") == "genomic":
            from aso_agents.coordinate_conversion import convert_rows
            rows, conversion_summary = convert_rows(rows, materialized, structured_goal, run_dir)
        # Preserve source coordinates and their declared convention. All
        # executable materialized rows use BED0, including mature RNA.
        materialized["materialized_rows"] = rows
        materialized["materialized_coordinate_convention"] = "bed0_half_open"
        materialized["row_count"] = len(rows)
        materialized["materialization_summary"] = {
            "status": "materialized" if rows else "empty",
            "coordinate_space": str(materialized.get("coordinate_space") or "genomic"),
            **conversion_summary,
        }
        return materialized

    materialized["materialization_summary"] = {"status": "unsupported_source_type"}
    return materialized


def _select_constraint_primary_isoform(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Optional[str], Dict[str, Dict[str, Any]]]:
    isoforms = isoform_transcripts if isinstance(isoform_transcripts, dict) else structured_goal.get("isoform_transcripts")
    if not isinstance(isoforms, dict):
        isoforms = {}
    iso_label_primary = None
    if isoforms:
        try:
            _tx_id, iso_label_primary = reference_choice._select_primary_transcript(
                {"isoform_transcripts": isoforms, "transcript_lock": structured_goal.get("transcript_lock")},
            )
        except Exception:
            iso_label_primary = next(iter(isoforms.keys()), None)
        if not iso_label_primary or iso_label_primary not in isoforms:
            iso_label_primary = next(iter(isoforms.keys()), None)
    return iso_label_primary, isoforms


def _materialize_region_constraints(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    run_dir: str,
) -> Dict[str, Any]:
    from . import explicit_targets as declared_targets
    if not isinstance(structured_goal, dict):
        return {"constraint_count": 0, "status": "skipped"}
    audit = final_payload.get("request_obligation_audit") if isinstance(final_payload, dict) else None
    if (isinstance(audit, dict) and audit.get("status") == "accepted"
            and strategy_rules._normalize_target_region((audit.get("target_feature") or {}).get("feature")) == "translation_start"
            and isinstance(audit.get("target_window"), dict)
            and strategy_rules._normalize_target_region(structured_goal.get("target_region")) == "translation_start"):
        # Scoped intake or a later planning revision can reintroduce inferred
        # exon/absolute windows after the first quoted-obligation audit. Apply
        # the same provenance rule immediately before physical materialization.
        request_file = Path(run_dir) / "request.txt"
        source_text = request_file.read_text(encoding="utf-8", errors="replace") if request_file.is_file() else ""
        if source_text:
            goal_intake._remove_unattested_absolute_start_windows(structured_goal, source_text)
            goal_intake._remove_unattested_splice_windows_for_start(structured_goal, source_text)
            for field in ("region_constraints", "design_programs"):
                if field in structured_goal:
                    final_payload[field] = deepcopy(structured_goal[field])
                else:
                    final_payload.pop(field, None)
    goal_constraints = row_geometry._goal_region_constraints(structured_goal)
    programs = program_rules._iter_design_programs(structured_goal)
    program_constraints_present = any(row_geometry._program_region_constraints(program) for program in programs)
    # A typed target identity needs verification even when there are no
    # additional region predicates (for example a whole-transcript gapmer).
    declared_targets._ensure_isoform_transcripts_for_target_region(structured_goal, final_payload)
    if not goal_constraints and not program_constraints_present:
        structured_goal.pop("materialized_region_constraints", None)
        final_payload.pop("materialized_region_constraints", None)
        return {"constraint_count": 0, "status": "skipped"}

    iso_label_primary, isoform_transcripts = _select_constraint_primary_isoform(structured_goal)
    materialized: Dict[str, Any] = {
        "version": 1,
        "global": [],
        "by_program": {},
    }

    for constraint in goal_constraints:
        materialized_entry = _materialize_region_constraint_entry(
            structured_goal=structured_goal,
            final_payload=final_payload,
            run_dir=run_dir,
            constraint=constraint,
            isoform_transcripts=isoform_transcripts,
            iso_label_primary=iso_label_primary,
        )
        if str(materialized_entry.get("source_type") or "").strip() == "rbp_binding":
            rbp_rows = materialized_entry.get("materialized_rows")
            rbp_summary = materialized_entry.get("materialization_summary")
            if isinstance(rbp_rows, list) and rbp_rows:
                structured_goal["rbp_bed_rows"] = deepcopy(rbp_rows)
                final_payload["rbp_bed_rows"] = deepcopy(rbp_rows)
            if isinstance(rbp_summary, dict):
                structured_goal["rbp_binding_result"] = deepcopy(rbp_summary)
                final_payload["rbp_binding_result"] = deepcopy(rbp_summary)
        elif str(materialized_entry.get("source_type") or "").strip() == "mirna_binding":
            mirna_rows = materialized_entry.get("materialized_rows")
            mirna_cdna_rows = materialized_entry.get("materialized_cdna_rows")
            mirna_summary = materialized_entry.get("materialization_summary")
            if isinstance(mirna_rows, list) and mirna_rows:
                structured_goal["mirna_bed_rows"] = deepcopy(mirna_rows)
                final_payload["mirna_bed_rows"] = deepcopy(mirna_rows)
            if isinstance(mirna_cdna_rows, list) and mirna_cdna_rows:
                structured_goal["mirna_cdna_rows"] = deepcopy(mirna_cdna_rows)
                final_payload["mirna_cdna_rows"] = deepcopy(mirna_cdna_rows)
            if isinstance(mirna_summary, dict):
                structured_goal["mirna_binding_result"] = deepcopy(mirna_summary)
                final_payload["mirna_binding_result"] = deepcopy(mirna_summary)
        elif str(materialized_entry.get("source_type") or "").strip() == "motif_tiling":
            motif_summary = materialized_entry.get("materialization_summary")
            motif_rows = materialized_entry.get("materialized_rows")
            motif_cdna_rows = materialized_entry.get("materialized_cdna_rows")
            if isinstance(motif_rows, list) and motif_rows:
                structured_goal["motif_bed_rows"] = deepcopy(motif_rows)
                final_payload["motif_bed_rows"] = deepcopy(motif_rows)
            if isinstance(motif_cdna_rows, list) and motif_cdna_rows:
                structured_goal["motif_cdna_rows"] = deepcopy(motif_cdna_rows)
                final_payload["motif_cdna_rows"] = deepcopy(motif_cdna_rows)
            if isinstance(motif_summary, dict):
                structured_goal["motif_tiling_result"] = deepcopy(motif_summary)
                final_payload["motif_tiling_result"] = deepcopy(motif_summary)
        materialized["global"].append(materialized_entry)

    for program in programs:
        program_id = str(program.get("program_id") or "").strip()
        if not program_id:
            continue
        program_constraints = row_geometry._program_region_constraints(program)
        if not program_constraints:
            continue
        materialized_entries: List[Dict[str, Any]] = []
        goal_for_constraint_program = region_builder._design_program_goal_copy(structured_goal, program)
        # The scoped goal copy intentionally omits sibling programs. Keep its
        # own typed program available to constraint materialization: an empty
        # model-emitted explicit interval placeholder can then be reconciled
        # with the same program's independently typed exon target.
        goal_for_constraint_program["design_programs"] = [deepcopy(program)]
        for constraint in program_constraints:
            materialized_entries.append(
                _materialize_region_constraint_entry(
                    structured_goal=goal_for_constraint_program,
                    final_payload=final_payload,
                    run_dir=run_dir,
                    constraint=constraint,
                    isoform_transcripts=isoform_transcripts,
                    iso_label_primary=iso_label_primary,
                )
            )
        if materialized_entries:
            materialized["by_program"][program_id] = materialized_entries

    if structured_goal.get("rbp_bed_rows") and not structured_goal.get("rbp_binding_result"):
        structured_goal["rbp_binding_result"] = {"status": "materialized", "peak_count": len(structured_goal.get("rbp_bed_rows") or [])}
    if structured_goal.get("mirna_bed_rows") and not structured_goal.get("mirna_binding_result"):
        structured_goal["mirna_binding_result"] = {
            "status": "materialized",
            "site_count": len(structured_goal.get("mirna_bed_rows") or []),
        }

    summary = {
        "status": "materialized",
        "constraint_count": len(materialized["global"]) + sum(len(items) for items in materialized["by_program"].values()),
        "global_constraint_count": len(materialized["global"]),
        "program_constraint_counts": {
            program_id: len(items) for program_id, items in materialized["by_program"].items()
        },
    }
    materialized["summary"] = summary
    structured_goal["materialized_region_constraints"] = deepcopy(materialized)
    final_payload["materialized_region_constraints"] = deepcopy(materialized)
    from aso_agents.region_source_exports import export_region_sources
    source_exports = export_region_sources(structured_goal, run_dir)
    structured_goal["region_source_exports"] = source_exports
    final_payload["region_source_exports"] = deepcopy(source_exports)
    return summary


def _constraint_entries_for_scope(
    structured_goal: Dict[str, Any],
    program: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    inherit_global = False
    if isinstance(program, dict):
        inherit_global = _coerce_bool(
            program.get("inherit_global_region_constraints")
            or program.get("include_global_region_constraints")
            or program.get("apply_global_region_constraints")
        ) is True

    def _program_is_splice_site_route_scope(program_value: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(program_value, dict):
            return False
        constraints = row_geometry._program_region_constraints(program_value)
        if any(
            isinstance(constraint, dict)
            and str(constraint.get("source_type") or "").strip() == "splice_relative_window"
            for constraint in constraints
        ):
            return True
        site_kind = _normalize_design_program_site_kind(
            program_value.get("site_kind") or program_value.get("site")
        )
        target_region = strategy_rules._normalize_target_region(program_value.get("target_region"))
        site_context = str(program_value.get("site_context") or "").strip().lower().replace("-", "_").replace(" ", "_")
        text = program_rules._design_program_text(program_value).lower()
        has_site_signal = site_kind in {"acceptor", "donor", "both"} or any(
            token in text
            for token in ("acceptor", "donor", "splice site", "splice-site", "junction", "route")
        )
        has_splice_signal = (
            target_region == "splice"
            or site_context in {"site_window", "splice_window", "junction_window"}
            or _coerce_bool(program_value.get("run_splice_eval")) is True
            or _coerce_bool(program_value.get("run_splice_router")) is True
            or "splice" in text
        )
        return bool(has_site_signal and has_splice_signal)

    def _is_exon_focus_constraint(constraint: Dict[str, Any]) -> bool:
        return str(constraint.get("source_type") or "").strip() == "exon"

    def _filter_global_entries_for_program(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if inherit_global or not _program_is_splice_site_route_scope(program):
            return entries
        return [
            entry
            for entry in entries
            if not (isinstance(entry, dict) and _is_exon_focus_constraint(entry))
        ]

    materialized = structured_goal.get("materialized_region_constraints")
    if isinstance(materialized, dict):
        global_entries: List[Dict[str, Any]] = []
        if isinstance(materialized.get("global"), list):
            global_entries.extend(deepcopy(materialized.get("global") or []))
        program_entries: List[Dict[str, Any]] = []
        program_id = str(program.get("program_id") or "").strip() if isinstance(program, dict) else ""
        parent_program_id = str(program.get("parent_program_id") or "").strip() if isinstance(program, dict) else ""
        by_program = materialized.get("by_program") if isinstance(materialized.get("by_program"), dict) else {}
        if program_id and isinstance(by_program.get(program_id), list):
            program_entries.extend(deepcopy(by_program.get(program_id) or []))
        elif parent_program_id and isinstance(by_program.get(parent_program_id), list):
            program_entries.extend(deepcopy(by_program.get(parent_program_id) or []))
        if isinstance(program, dict) and program_entries and not inherit_global:
            return program_entries
        if isinstance(program, dict):
            global_entries = _filter_global_entries_for_program(global_entries)
        return global_entries + program_entries

    entries = row_geometry._goal_region_constraints(structured_goal)
    if isinstance(program, dict):
        program_entries = row_geometry._program_region_constraints(program)
        if program_entries and not inherit_global:
            return program_entries
        entries = _filter_global_entries_for_program(entries)
        entries.extend(program_entries)
    return entries


def _constraint_rows_in_output_space(
    *,
    structured_goal: Dict[str, Any],
    constraint: Dict[str, Any],
    output_space: str,
    base_rows: List[List[Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> List[List[Any]]:
    source_type = str(constraint.get("source_type") or "").strip()
    output_space_norm = constraint_rules._normalize_region_coordinate_space(output_space) or "genomic"
    if source_type == "transcript_feature":
        from aso_agents.transcript_features import materialize_feature
        resolved = materialize_feature(constraint, isoform_transcripts, iso_label_primary)
        key = "materialized_cdna_rows" if output_space_norm == "cdna" else "materialized_genomic_rows"
        return deepcopy(resolved[key])
    if source_type == "rbp_binding":
        genomic_rows = constraint_rules._normalize_region_rows(constraint.get("materialized_rows"))
        if output_space_norm == "genomic":
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return tile_files._map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "mirna_binding":
        genomic_rows = constraint_rules._normalize_region_rows(constraint.get("materialized_rows"))
        if output_space_norm == "genomic":
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return tile_files._map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "exon":
        cdna_rows = constraint_rules._normalize_region_rows(constraint.get("materialized_cdna_rows"))
        genomic_rows = constraint_rules._normalize_region_rows(constraint.get("materialized_rows"))
        if not cdna_rows and not genomic_rows and isoform_transcripts:
            iso_label, transcript_entry = row_geometry._select_exon_constraint_isoform(
                constraint,
                isoform_transcripts,
                iso_label_primary,
            )
            built_genomic_rows, built_cdna_rows, _summary = _build_exon_constraint_rows(
                constraint=constraint,
                iso_label=str(iso_label or ""),
                transcript_entry=transcript_entry or {},
            )
            cdna_rows = constraint_rules._normalize_region_rows(built_cdna_rows)
            genomic_rows = constraint_rules._normalize_region_rows(built_genomic_rows)
        if output_space_norm == "cdna":
            if cdna_rows:
                return cdna_rows
            if iso_label_primary and iso_label_primary in isoform_transcripts:
                return tile_files._map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
            return []
        if genomic_rows:
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return tile_files._map_cdna_bed_rows_to_genomic(cdna_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "splice_relative_window":
        genomic_rows = constraint_rules._normalize_region_rows(constraint.get("materialized_rows"))
        if output_space_norm == "genomic":
            return genomic_rows
        if iso_label_primary and iso_label_primary in isoform_transcripts:
            return tile_files._map_genomic_bed_rows_to_cdna(genomic_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "motif_tiling":
        motif_request = constraint.get("motif_tiling") if isinstance(constraint.get("motif_tiling"), dict) else {}
        target_level = overlap_rules._normalize_motif_target_level(motif_request.get("target_level"))
        if target_level == "mature_mrna":
            if output_space_norm == "cdna":
                return constraint_rules._normalize_region_rows(constraint.get("materialized_cdna_rows"))
            return constraint_rules._normalize_region_rows(constraint.get("materialized_rows"))

        if target_level == "pre_mrna":
            goal_for_motif = deepcopy(structured_goal)
            goal_for_motif["motif_tiling"] = deepcopy(motif_request)
            if output_space_norm == "genomic":
                motif_rows, _summary = motif_rules._build_motif_bed_rows(goal_for_motif, base_rows)
                return constraint_rules._normalize_region_rows(motif_rows)
            if output_space_norm == "cdna" and iso_label_primary and iso_label_primary in isoform_transcripts:
                genomic_base = tile_files._map_cdna_bed_rows_to_genomic(base_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
                motif_rows, _summary = motif_rules._build_motif_bed_rows(goal_for_motif, genomic_base)
                return tile_files._map_genomic_bed_rows_to_cdna(motif_rows, isoform_transcripts[iso_label_primary], iso_label_primary)
        return []

    if source_type == "explicit_rows":
        source_space = constraint_rules._normalize_region_coordinate_space(constraint.get("coordinate_space")) or "genomic"
        rows = constraint_rules._normalize_region_rows(constraint.get("materialized_rows") if "materialized_rows" in constraint else constraint.get("rows"))
        if source_space == output_space_norm:
            return rows
        if source_space == "genomic" and output_space_norm == "cdna":
            if iso_label_primary and iso_label_primary in isoform_transcripts:
                return tile_files._map_genomic_bed_rows_to_cdna(rows, isoform_transcripts[iso_label_primary], iso_label_primary)
            return []
        if source_space == "cdna" and output_space_norm == "genomic":
            from aso_agents.region_projection import genomic_sources
            sources = genomic_sources(
                {"isoform_transcripts": isoform_transcripts},
                {**constraint, "materialized_rows": rows})
            return [row for source in sources for row in source["genomic_rows"]]
    return []


def _constraint_scope_overlap_requirement(constraint_entries: List[Dict[str, Any]]) -> Optional[str]:
    requirements: Set[str] = set()
    for constraint in constraint_entries:
        if not isinstance(constraint, dict):
            continue
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            constraint.get("aso_overlap_requirement")
        )
        if overlap_requirement:
            requirements.add(overlap_requirement)
    if not requirements:
        return None
    if len(requirements) > 1:
        return "mixed"
    return next(iter(requirements))


def _iter_target_feature_constraints(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    materialized = structured_goal.get("materialized_region_constraints")
    if isinstance(materialized, dict):
        global_entries = materialized.get("global")
        if isinstance(global_entries, list):
            entries.extend(entry for entry in global_entries if isinstance(entry, dict))
        by_program = materialized.get("by_program")
        if isinstance(by_program, dict):
            for value in by_program.values():
                if isinstance(value, list):
                    entries.extend(entry for entry in value if isinstance(entry, dict))

    if not entries:
        rbp_rows = structured_goal.get("rbp_bed_rows")
        if isinstance(rbp_rows, list) and rbp_rows:
            entries.append(
                {
                    "source_type": "rbp_binding",
                    "materialized_rows": deepcopy(rbp_rows),
                    "rbp_binding": deepcopy(structured_goal.get("rbp_binding"))
                    if isinstance(structured_goal.get("rbp_binding"), dict)
                    else {},
                    "materialization_summary": deepcopy(structured_goal.get("rbp_binding_result"))
                    if isinstance(structured_goal.get("rbp_binding_result"), dict)
                    else {},
                }
            )
        motif_rows = structured_goal.get("motif_bed_rows")
        if isinstance(motif_rows, list) and motif_rows:
            entries.append(
                {
                    "source_type": "motif_tiling",
                    "materialized_rows": deepcopy(motif_rows),
                    "materialized_cdna_rows": deepcopy(structured_goal.get("motif_cdna_rows"))
                    if isinstance(structured_goal.get("motif_cdna_rows"), list)
                    else [],
                    "motif_tiling": deepcopy(structured_goal.get("motif_tiling"))
                    if isinstance(structured_goal.get("motif_tiling"), dict)
                    else {},
                    "materialization_summary": deepcopy(structured_goal.get("motif_tiling_result"))
                    if isinstance(structured_goal.get("motif_tiling_result"), dict)
                    else {},
                }
            )
        mirna_rows = structured_goal.get("mirna_bed_rows")
        if isinstance(mirna_rows, list) and mirna_rows:
            entries.append(
                {
                    "source_type": "mirna_binding",
                    "materialized_rows": deepcopy(mirna_rows),
                    "materialized_cdna_rows": deepcopy(structured_goal.get("mirna_cdna_rows"))
                    if isinstance(structured_goal.get("mirna_cdna_rows"), list)
                    else [],
                    "mirna_binding": deepcopy(structured_goal.get("mirna_binding"))
                    if isinstance(structured_goal.get("mirna_binding"), dict)
                    else {},
                    "materialization_summary": deepcopy(structured_goal.get("mirna_binding_result"))
                    if isinstance(structured_goal.get("mirna_binding_result"), dict)
                    else {},
                }
            )

    feature_entries: List[Dict[str, Any]] = []
    for entry in entries:
        source_type = str(entry.get("source_type") or "").strip()
        if source_type in {"rbp_binding", "motif_tiling", "mirna_binding", "exon", "explicit_rows", "splice_relative_window", "transcript_feature"}:
            feature_entries.append(entry)
    return feature_entries


def _normalize_overlap_chromosome(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    chrom_short, chrom_pref = motif_rules._normalize_chromosome_label(text)
    return str(chrom_pref or chrom_short or text)
