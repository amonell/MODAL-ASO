"""Map declared splice targets to the selected transcript."""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import motifs as motif_rules, region_rows as row_geometry, transcript_choice as reference_choice
from .normalization import _coerce_positive_int, _safe_int
from aso_agents.goal_contract import (
    canonical_gapmer_programs_exclude_splicing, evaluation_target_direction_issues,
    explicit_target_metadata,
)
from aso_agents.reference_exon_identity import verified_reference_exon
from aso_agents.splice_safeguards import DEFAULT_GUARD_TOLERANCE


def _resolve_explicit_desired_delta(structured_goal: Dict[str, Any], target: Dict[str, Any]) -> Optional[str]:
    # Typed targets carry their own direction contract. Missing or inconsistent
    # values remain for validation on the original request, never a default.
    if str(target.get("objective_type") or "").strip():
        if evaluation_target_direction_issues(target):
            return None
        return str(target.get("desired_delta") or "").strip().lower() or None
    raw = target.get("desired_delta")
    if isinstance(raw, str):
        delta = raw.strip().lower()
        if delta in {"increase", "decrease"}:
            return delta
    desired_effect = (structured_goal.get("desired_effect") or "").strip().lower()
    if desired_effect == "skipping":
        return "decrease"
    if desired_effect == "inclusion":
        return "increase"
    return None


def _infer_explicit_target_delta_from_goal(structured_goal: Dict[str, Any], target: Dict[str, Any]) -> Optional[str]:
    delta = _resolve_explicit_desired_delta(structured_goal, target)
    if delta is not None or str(target.get("objective_type") or "").strip():
        return delta

    target_transcript = reference_choice._normalize_transcript_id(target.get("transcript_id") or target.get("isoform_label"))
    target_label = str(target.get("isoform_label") or target.get("transcript_id") or "").strip().lower()
    objectives = structured_goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list):
        objectives = []
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        objective_transcript = reference_choice._normalize_transcript_id(
            objective.get("transcript_id") or objective.get("isoform_label")
        )
        objective_label = str(objective.get("isoform_label") or objective.get("transcript_id") or "").strip().lower()
        if target_transcript and objective_transcript and target_transcript != objective_transcript:
            continue
        if target_label and objective_label and target_label != objective_label and not (target_transcript and objective_transcript):
            continue
        raw_direction = str(objective.get("desired_abundance") or "").strip().lower()
        if raw_direction in {"increase", "decrease"}:
            return raw_direction
    return None


def _evaluation_targets_to_explicit_splice_targets(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not _evaluation_targets_are_splice_scoped(structured_goal):
        return []
    raw_targets = structured_goal.get("evaluation_targets")
    candidates = raw_targets if isinstance(raw_targets, list) else [raw_targets] if isinstance(raw_targets, dict) else []
    explicit_targets: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()
    for item in candidates:
        if not isinstance(item, dict):
            continue
        # Only a complete exon can supply boundaries for a reconstructed exon
        # model. Typed sites/windows remain identity or region evidence. Keep
        # legacy untyped explicit spans compatible with the original contract.
        target_type = str(item.get("target_type") or "").strip().lower()
        if target_type and target_type != "exon":
            continue
        chrom = str(item.get("chrom") or "").strip()
        start = _coerce_positive_int(item.get("start"))
        end = _coerce_positive_int(item.get("end"))
        if not chrom or start is None or end is None or start == end:
            continue
        transcript_id = str(item.get("transcript_id") or "").strip()
        isoform_label = str(item.get("isoform_label") or transcript_id or "").strip()
        strand = row_geometry._strand_char(item.get("strand") or structured_goal.get("strand") or "+", default="+")
        metadata = explicit_target_metadata(item)
        desired_delta = _infer_explicit_target_delta_from_goal(structured_goal, item)
        # One span may be requested for distinct reasons or in different references.
        key = (chrom, min(start, end), max(start, end), strand, isoform_label,
               tuple(metadata.items()), desired_delta)
        if key in seen:
            continue
        seen.add(key)
        target: Dict[str, Any] = {
            "chrom": chrom,
            "start": min(start, end),
            "end": max(start, end),
            "strand": strand,
            "source": "evaluation_targets",
            **metadata,
        }
        if isoform_label:
            target["isoform_label"] = isoform_label
        label = str(item.get("label") or item.get("name") or "").strip()
        if label:
            target["label"] = label
        requested_exon = item.get("exon_label")
        if requested_exon not in (None, "", [], {}):
            target["requested_exon_label"] = requested_exon
        if desired_delta in {"increase", "decrease"}:
            target["desired_delta"] = desired_delta
        explicit_targets.append(target)
    return explicit_targets


def _evaluation_targets_are_splice_scoped(structured_goal: Dict[str, Any]) -> bool:
    """Return whether evaluation targets define splice execution rather than binding."""

    if not isinstance(structured_goal, dict):
        return False
    if canonical_gapmer_programs_exclude_splicing(structured_goal):
        return False
    if str(structured_goal.get("intent") or "").strip().lower() == "splice_modulation":
        return True
    if structured_goal.get("run_splice_router") is True or structured_goal.get("run_splice_eval") is True:
        return True
    for field in ("splice_isoform_objectives", "site_direction_hints"):
        if isinstance(structured_goal.get(field), list) and structured_goal[field]:
            return True
    splice_objective = structured_goal.get("splice_objective")
    if isinstance(splice_objective, dict) and splice_objective:
        return True
    for program in structured_goal.get("design_programs") or []:
        if not isinstance(program, dict):
            continue
        if str(program.get("intent") or "").strip().lower() == "splice_modulation":
            return True
        if program.get("run_splice_router") is True or program.get("run_splice_eval") is True:
            return True
        if str(program.get("desired_effect") or "").strip().lower() in {
            "inclusion",
            "skipping",
        }:
            return True
    for target in structured_goal.get("evaluation_targets") or []:
        if not isinstance(target, dict):
            continue
        if str(target.get("desired_effect") or "").strip().lower() in {
            "inclusion",
            "skipping",
        }:
            return True
        if str(target.get("site_kind") or "").strip().lower() in {
            "acceptor",
            "donor",
            "both",
        }:
            return True
    return False


def _find_transcript_exon_by_index(
    iso_entry: Optional[Dict[str, Any]],
    exon_label: Optional[int],
) -> Optional[Dict[str, Any]]:
    if not isinstance(iso_entry, dict) or not isinstance(exon_label, int):
        return None
    exons = iso_entry.get("exons_tx")
    if not isinstance(exons, list):
        return None
    for exon in exons:
        if not isinstance(exon, dict):
            continue
        try:
            exon_idx = int(exon.get("index"))
        except Exception:
            continue
        if exon_idx == exon_label:
            return exon
    return None


def _match_explicit_target_to_exon(
    target: Dict[str, Any],
    iso_entry: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(target, dict) or not isinstance(iso_entry, dict):
        return None
    target_start = _coerce_positive_int(target.get("start"))
    target_end = _coerce_positive_int(target.get("end"))
    if target_start is None or target_end is None:
        return None
    span_start = min(target_start, target_end)
    span_end = max(target_start, target_end)
    target_chrom_raw = target.get("chrom") or iso_entry.get("chrom") or iso_entry.get("seq_region_name")
    target_chrom_short, target_chrom_norm = motif_rules._normalize_chromosome_label(target_chrom_raw)
    target_chrom = target_chrom_norm or target_chrom_short or target_chrom_raw

    best_match: Optional[Dict[str, Any]] = None
    best_score: Optional[Tuple[int, int, int, int]] = None
    for exon in iso_entry.get("exons_tx") or []:
        if not isinstance(exon, dict):
            continue
        try:
            exon_idx = int(exon.get("index"))
            exon_start = int(exon.get("start"))
            exon_end = int(exon.get("end"))
        except Exception:
            continue
        exon_span_start = min(exon_start, exon_end)
        exon_span_end = max(exon_start, exon_end)
        exon_chrom_raw = exon.get("seq_region_name") or iso_entry.get("chrom") or iso_entry.get("seq_region_name")
        exon_chrom_short, exon_chrom_norm = motif_rules._normalize_chromosome_label(exon_chrom_raw)
        exon_chrom = exon_chrom_norm or exon_chrom_short or exon_chrom_raw
        if target_chrom and exon_chrom and str(target_chrom) != str(exon_chrom):
            continue

        overlap_start = max(span_start, exon_span_start)
        overlap_end = min(span_end, exon_span_end)
        overlap_bp = overlap_end - overlap_start + 1
        if overlap_bp <= 0:
            continue

        exact_boundary_match = int(span_start == exon_span_start and span_end == exon_span_end)
        boundary_delta = abs(span_start - exon_span_start) + abs(span_end - exon_span_end)
        exon_span_len = exon_span_end - exon_span_start + 1
        score = (
            exact_boundary_match,
            overlap_bp,
            -boundary_delta,
            -abs(exon_span_len - (span_end - span_start + 1)),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_match = {
                "exon_label": exon_idx,
                "mapped_start": exon_span_start,
                "mapped_end": exon_span_end,
                "chrom": exon_chrom,
                "mapping_mode": "transcript_exon_overlap",
            }
    return best_match


def _explicit_target_effective_span(target: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    mapped_start = _coerce_positive_int(target.get("mapped_start"))
    mapped_end = _coerce_positive_int(target.get("mapped_end"))
    if mapped_start is not None and mapped_end is not None:
        return min(mapped_start, mapped_end), max(mapped_start, mapped_end)
    start = _coerce_positive_int(target.get("start"))
    end = _coerce_positive_int(target.get("end"))
    if start is None or end is None:
        return None, None
    return min(start, end), max(start, end)


def _opposite_splice_direction(direction: Optional[str]) -> Optional[str]:
    normalized = str(direction or "").strip().lower()
    if normalized == "increase":
        return "decrease"
    if normalized == "decrease":
        return "increase"
    return None


def _explicit_target_base_isoform_label(
    target: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    default_isoform_label: Optional[str],
) -> Optional[str]:
    if not isinstance(target, dict) or not isinstance(isoform_transcripts, dict):
        return default_isoform_label
    if "reference_exon_index" in target:
        match = verified_reference_exon(target, isoform_transcripts)
        return match[0] if match else None
    for key in ("base_isoform_label", "original_isoform_label"):
        label = str(target.get(key) or "").strip()
        if label and label in isoform_transcripts:
            return label
    iso_label = str(target.get("isoform_label") or "").strip()
    if iso_label:
        entry = isoform_transcripts.get(iso_label)
        if isinstance(entry, dict):
            metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
            base_label = str(metadata.get("base_isoform_label") or "").strip()
            if base_label and base_label in isoform_transcripts:
                return base_label
            return iso_label
    return default_isoform_label


def _build_modified_explicit_target_transcript(
    *,
    base_label: str,
    base_entry: Dict[str, Any],
    modified_label: str,
    targets: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    from aso_agents.explicit_target_identity import bind_target_to_reference
    for target in targets:
        bind_target_to_reference(target, base_entry)
    base_exons = deepcopy(base_entry.get("exons_tx") or [])
    try:
        exons_sorted = sorted(base_exons, key=lambda exon: int(exon.get("index") or 0))
    except Exception:
        exons_sorted = base_exons
    strand_char = row_geometry._strand_char(
        base_entry.get("strand")
        if base_entry.get("strand") is not None
        else (base_entry.get("metadata") or {}).get("strand"),
        default="+",
    )
    chrom_raw = base_entry.get("chrom") or (base_entry.get("metadata") or {}).get("seq_region_name")
    chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
    chrom_value = chrom_norm or chrom_short or chrom_raw

    target_descriptors: List[Dict[str, Any]] = []
    removed_positions: Set[int] = set()
    for order_idx, raw_target in enumerate(targets):
        if not isinstance(raw_target, dict):
            continue
        span_start = _coerce_positive_int(raw_target.get("start"))
        span_end = _coerce_positive_int(raw_target.get("end"))
        if span_start is None or span_end is None:
            continue
        span_left = min(span_start, span_end)
        span_right = max(span_start, span_end)
        overlap_positions: List[int] = []
        overlap_exon_indices: List[int] = []
        for pos, exon in enumerate(exons_sorted):
            if not isinstance(exon, dict):
                continue
            try:
                exon_start = int(exon.get("start"))
                exon_end = int(exon.get("end"))
            except Exception:
                continue
            exon_left = min(exon_start, exon_end)
            exon_right = max(exon_start, exon_end)
            if exon_right < span_left or exon_left > span_right:
                continue
            overlap_positions.append(pos)
            try:
                overlap_exon_indices.append(int(exon.get("index")))
            except Exception:
                continue
        if overlap_positions:
            insert_order = min(overlap_positions)
            removed_positions.update(overlap_positions)
        else:
            if strand_char == "+":
                insert_order = sum(
                    1
                    for exon in exons_sorted
                    if isinstance(exon, dict)
                    and _coerce_positive_int(exon.get("end")) is not None
                    and int(exon.get("end")) < span_left
                )
            else:
                insert_order = sum(
                    1
                    for exon in exons_sorted
                    if isinstance(exon, dict)
                    and _coerce_positive_int(exon.get("start")) is not None
                    and min(int(exon.get("start")), int(exon.get("end"))) > span_right
                )
        target_descriptors.append(
            {
                "raw_target": raw_target,
                "span_start": span_left,
                "span_end": span_right,
                "insert_order": insert_order,
                "overlap_exon_indices": sorted(set(overlap_exon_indices)),
                "order_idx": order_idx,
            }
        )

    gap_buckets: Dict[int, List[Dict[str, Any]]] = {}
    for desc in target_descriptors:
        gap_buckets.setdefault(int(desc["insert_order"]), []).append(desc)
    for bucket in gap_buckets.values():
        bucket.sort(
            key=lambda item: (
                item["span_start"] if strand_char == "+" else -item["span_end"],
                item["order_idx"],
            )
        )

    emitted_exons: List[Dict[str, Any]] = []
    per_target_updates: Dict[int, Dict[str, Any]] = {}
    for pos in range(len(exons_sorted) + 1):
        for synthetic_rank, desc in enumerate(gap_buckets.get(pos) or [], start=1):
            raw_target = desc["raw_target"]
            span_left = int(desc["span_start"])
            span_right = int(desc["span_end"])
            overlap_exon_indices = list(desc["overlap_exon_indices"])
            synthetic_exon = {
                "start": span_left,
                "end": span_right,
                "seq_region_name": chrom_value,
                "contains_coding": False,
                "coding_start": None,
                "coding_end": None,
                "coding_start_genomic": None,
                "coding_end_genomic": None,
                "force_splice_sites": True,
                "source": "explicit_splice_target",
                "base_isoform_label": base_label,
                "explicit_target_modified": True,
                "overlaps_exon_indices": overlap_exon_indices,
                "synthetic_target_rank": synthetic_rank,
            }
            emitted_exons.append(synthetic_exon)
            per_target_updates[id(raw_target)] = {
                "base_isoform_label": base_label,
                "overlapped_exon_labels": overlap_exon_indices,
                "synthetic_exon_created": True,
            }
        if pos < len(exons_sorted) and pos not in removed_positions:
            exon_copy = deepcopy(exons_sorted[pos])
            if isinstance(exon_copy, dict):
                exon_copy.pop("force_splice_sites", None)
                emitted_exons.append(exon_copy)

    if not emitted_exons:
        emitted_exons = exons_sorted

    for idx, exon in enumerate(emitted_exons, start=1):
        if not isinstance(exon, dict):
            continue
        exon["index"] = idx

    rebuilt_exons: List[Dict[str, Any]] = []
    cdna_cursor = 1
    for exon in emitted_exons:
        if not isinstance(exon, dict):
            continue
        exon_copy = dict(exon)
        try:
            exon_start = int(exon_copy.get("start"))
            exon_end = int(exon_copy.get("end"))
        except Exception:
            continue
        exon_left = min(exon_start, exon_end)
        exon_right = max(exon_start, exon_end)
        exon_len = exon_right - exon_left + 1
        cdna_start = cdna_cursor
        cdna_end = cdna_start + exon_len - 1
        exon_copy["cdna_start"] = cdna_start
        exon_copy["cdna_end"] = cdna_end
        if bool(exon_copy.get("contains_coding")):
            coding_start_gen = _coerce_positive_int(exon_copy.get("coding_start_genomic"))
            coding_end_gen = _coerce_positive_int(exon_copy.get("coding_end_genomic"))
            if coding_start_gen is not None and coding_end_gen is not None:
                coding_left = min(coding_start_gen, coding_end_gen)
                coding_right = max(coding_start_gen, coding_end_gen)
                if strand_char == "+":
                    coding_start_cdna = cdna_start + max(0, coding_left - exon_left)
                    coding_end_cdna = cdna_start + max(0, coding_right - exon_left)
                else:
                    coding_start_cdna = cdna_start + max(0, exon_right - coding_right)
                    coding_end_cdna = cdna_start + max(0, exon_right - coding_left)
                exon_copy["coding_start"] = coding_start_cdna
                exon_copy["coding_end"] = coding_end_cdna
            else:
                exon_copy["coding_start"] = None
                exon_copy["coding_end"] = None
        else:
            exon_copy["coding_start"] = None
            exon_copy["coding_end"] = None
            exon_copy["coding_start_genomic"] = None
            exon_copy["coding_end_genomic"] = None
        rebuilt_exons.append(exon_copy)
        cdna_cursor = cdna_end + 1
    emitted_exons = rebuilt_exons

    from aso_agents.evaluation_feature_identity import transcript_identifier
    modified_entry = {}
    base_metadata = base_entry.get("metadata") if isinstance(base_entry.get("metadata"), dict) else {}
    metadata = {
        "base_reference_snapshot": deepcopy(base_metadata),
        "base_reference_transcript_id": transcript_identifier(base_entry, base_label),
        "reference_source": "explicit_splice_target_model",
        "seq_region_name": chrom_value,
        "strand": -1 if strand_char == "-" else 1,
        "exon_count": len(emitted_exons),
        "cdna_length": cdna_cursor - 1,
        "is_mane_select": None,
        "is_mane_plus_clinical": None,
        "annotation_features_basis": "Constructed model; annotation flags and translation are not established. Base-reference annotation is retained only in base_reference_snapshot.",
        "structural_metadata_basis": "Reconstructed explicit-target exons_tx; distinct from the annotated base reference.",
    }
    if emitted_exons:
        metadata["start"] = min(int(e["start"]) for e in emitted_exons)
        metadata["end"] = max(int(e["end"]) for e in emitted_exons)
        metadata["length"] = metadata["end"] - metadata["start"] + 1
    base_transcript_id = str(base_entry.get("transcript_id") or base_metadata.get("id") or base_label).strip()
    modified_transcript_id = f"{base_transcript_id}::explicit_target_model"
    display_name = str(base_metadata.get("display_name") or base_label).strip() or base_label
    metadata.update(
        {
            "id": modified_transcript_id,
            "display_name": f"{display_name} explicit-target model",
            "description": "Transcript model modified to include explicit user-provided splice target coordinates.",
            "source": "explicit_splice_target_modified",
            "base_transcript_id": base_transcript_id,
            "base_isoform_label": base_label,
            "explicit_target_modified": True,
            "is_canonical": False,
        }
    )
    modified_entry["transcript_id"] = modified_transcript_id
    modified_entry["metadata"] = metadata
    modified_entry["exons_tx"] = emitted_exons
    modified_entry["chrom"] = chrom_value
    modified_entry["strand"] = strand_char
    modified_entry["sites"] = reference_choice._extract_splice_sites(
        {
            "seq_region_name": chrom_value,
            "strand": -1 if strand_char == "-" else 1,
            "exons_tx": emitted_exons,
        }
    )
    modified_entry["explicit_target_original_partner"] = base_label
    modified_entry["explicit_target_modified"] = True
    modified_entry["explicit_target_replaced_exons"] = sorted(
        {
            idx
            for desc in target_descriptors
            for idx in desc.get("overlap_exon_indices") or []
            if isinstance(idx, int)
        }
    )

    for raw_target in targets:
        update = per_target_updates.get(id(raw_target))
        if update is None:
            continue
        synthetic_index = None
        span_left = _coerce_positive_int(raw_target.get("start"))
        span_right = _coerce_positive_int(raw_target.get("end"))
        if span_left is not None and span_right is not None:
            left = min(span_left, span_right)
            right = max(span_left, span_right)
            for exon in emitted_exons:
                if not isinstance(exon, dict) or exon.get("source") != "explicit_splice_target":
                    continue
                try:
                    exon_start = int(exon.get("start"))
                    exon_end = int(exon.get("end"))
                except Exception:
                    continue
                if min(exon_start, exon_end) == left and max(exon_start, exon_end) == right:
                    synthetic_index = _coerce_positive_int(exon.get("index"))
                    break
        if synthetic_index is not None:
            update["synthetic_exon_label"] = int(synthetic_index)

    return modified_entry, per_target_updates


def _normalize_explicit_splice_targets(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    raw = structured_goal.get("explicit_splice_targets")
    if not raw:
        return []
    targets = raw if isinstance(raw, list) else [raw]
    if not targets:
        return []

    isoform_labels = list(isoform_transcripts.keys()) if isinstance(isoform_transcripts, dict) else []
    default_iso = isoform_labels[0] if len(isoform_labels) == 1 else None
    default_strand = None
    if default_iso and isinstance(isoform_transcripts.get(default_iso), dict):
        default_strand = isoform_transcripts[default_iso].get("strand")

    normalized: List[Dict[str, Any]] = []
    for entry_index, entry in enumerate(targets):
        if not isinstance(entry, dict):
            continue
        chrom_raw = entry.get("chrom")
        if not chrom_raw:
            continue
        chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        if not chrom:
            continue
        start_val = _coerce_positive_int(entry.get("start"))
        end_val = _coerce_positive_int(entry.get("end"))
        if start_val is None or end_val is None or start_val == end_val:
            continue
        span_start = min(start_val, end_val)
        span_end = max(start_val, end_val)

        reference_only = "reference_exon_index" in entry
        if reference_only:
            match = verified_reference_exon(entry, isoform_transcripts)
            iso_label = match[0] if match else None
        else:
            iso_label = entry.get("isoform_label") or default_iso
        lookup_candidates = {
            row_geometry._constraint_transcript_id_key(iso_label),
            row_geometry._constraint_transcript_id_key(entry.get("base_isoform_label")),
            row_geometry._constraint_transcript_id_key(entry.get("transcript_id")),
        }
        lookup_candidates.discard("")
        # A constructed model is a separate catalog entry. Prefer its exact
        # identity before considering the annotated base used to construct it.
        iso_entry = isoform_transcripts.get(iso_label) if isinstance(isoform_transcripts, dict) else None
        if not reference_only and not isinstance(iso_entry, dict) and isinstance(isoform_transcripts, dict):
            for candidate_label, candidate_entry in isoform_transcripts.items():
                if not isinstance(candidate_entry, dict):
                    continue
                candidate_keys = {
                    row_geometry._constraint_transcript_id_key(candidate_label),
                    row_geometry._constraint_transcript_id_key(candidate_entry.get("transcript_id")),
                    row_geometry._constraint_transcript_id_key(candidate_entry.get("id")),
                }
                candidate_keys.discard("")
                if lookup_candidates.intersection(candidate_keys):
                    iso_entry = candidate_entry
                    break
        strand_raw = entry.get("strand")
        if isinstance(iso_entry, dict):
            from aso_agents.explicit_target_identity import bind_target_to_reference
            resolved_entry = bind_target_to_reference(deepcopy(entry), iso_entry)
            strand_raw = resolved_entry.get("strand")
        if strand_raw is None and isinstance(iso_entry, dict):
            strand_raw = iso_entry.get("strand")
        if strand_raw is None:
            strand_raw = default_strand or structured_goal.get("strand") or "+"
        strand = row_geometry._strand_char(strand_raw, default="+")

        exon_label = entry.get("exon_label") if not reference_only or iso_label else None
        if not isinstance(exon_label, int):
            exon_label = None
        mapped_start: Optional[int] = None
        mapped_end: Optional[int] = None
        mapping_mode: Optional[str] = None
        matched_exon: Optional[Dict[str, Any]] = None
        if isinstance(iso_entry, dict):
            if isinstance(exon_label, int):
                matched_exon = _find_transcript_exon_by_index(iso_entry, exon_label)
                if isinstance(matched_exon, dict):
                    try:
                        indexed_start = min(int(matched_exon.get("start")), int(matched_exon.get("end")))
                        indexed_end = max(int(matched_exon.get("start")), int(matched_exon.get("end")))
                        if max(span_start, indexed_start) <= min(span_end, indexed_end):
                            mapped_start = indexed_start
                            mapped_end = indexed_end
                            mapping_mode = "transcript_exon_index"
                        else:
                            matched_exon = None
                    except Exception:
                        mapped_start = None
                        mapped_end = None
                        mapping_mode = None
            if matched_exon is None:
                matched = _match_explicit_target_to_exon(
                    {
                        "chrom": chrom,
                        "start": span_start,
                        "end": span_end,
                    },
                    iso_entry,
                )
                if isinstance(matched, dict):
                    if isinstance(matched.get("exon_label"), int):
                        exon_label = int(matched["exon_label"])
                    mapped_start = _coerce_positive_int(matched.get("mapped_start"))
                    mapped_end = _coerce_positive_int(matched.get("mapped_end"))
                    mapping_mode = str(matched.get("mapping_mode") or "transcript_exon_overlap")

        desired_delta = _resolve_explicit_desired_delta(structured_goal, entry)
        label = entry.get("label") or entry.get("name")

        normalized_entry = {
            "chrom": str(chrom),
            "start": span_start,
            "end": span_end,
            "strand": strand,
            "isoform_label": iso_label,
            "base_isoform_label": entry.get("base_isoform_label"),
            "exon_label": exon_label,
            "desired_delta": desired_delta,
            "label": label,
            "source_index": entry_index,
            **explicit_target_metadata(entry),
        }
        if entry.get("requested_exon_label") not in (None, "", [], {}):
            normalized_entry["requested_exon_label"] = deepcopy(
                entry.get("requested_exon_label")
            )
        overlaps = entry.get("overlapped_exon_labels")
        if isinstance(overlaps, list):
            normalized_entry["overlapped_exon_labels"] = [
                int(value) for value in overlaps if isinstance(value, int)
            ]
        if isinstance(mapped_start, int) and isinstance(mapped_end, int):
            normalized_entry["mapped_start"] = min(mapped_start, mapped_end)
            normalized_entry["mapped_end"] = max(mapped_start, mapped_end)
        if mapping_mode:
            normalized_entry["mapping_mode"] = mapping_mode
        normalized.append(normalized_entry)

    return normalized


def _apply_explicit_exon_overrides(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    targets = _normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
    if not targets:
        return []

    overrides: List[Dict[str, Any]] = []
    for target in targets:
        if "reference_exon_index" in target:
            # A checked identity can cite annotation, never rewrite it.
            continue
        iso_label = target.get("isoform_label")
        exon_label = target.get("exon_label")
        start = target.get("start")
        end = target.get("end")
        effective_start, effective_end = _explicit_target_effective_span(target)
        if not iso_label or not isinstance(exon_label, int) or effective_start is None or effective_end is None:
            continue
        iso_entry = isoform_transcripts.get(iso_label)
        if not isinstance(iso_entry, dict):
            continue
        exons = iso_entry.get("exons_tx")
        if not isinstance(exons, list):
            exons = []
            iso_entry["exons_tx"] = exons
        span_start = min(int(effective_start), int(effective_end))
        span_end = max(int(effective_start), int(effective_end))

        chrom_raw = target.get("chrom") or iso_entry.get("chrom") or iso_entry.get("seq_region_name")
        chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
        seq_region_name = chrom_short or chrom_raw
        updated = False
        for exon in exons:
            if not isinstance(exon, dict):
                continue
            if exon.get("index") == exon_label:
                exon["start"] = span_start
                exon["end"] = span_end
                if seq_region_name:
                    exon["seq_region_name"] = seq_region_name
                if exon.get("contains_coding") is None:
                    exon["contains_coding"] = True
                if exon.get("coding_start_genomic") is None:
                    exon["coding_start_genomic"] = span_start
                if exon.get("coding_end_genomic") is None:
                    exon["coding_end_genomic"] = span_end
                updated = True
                break
        if not updated:
            exons.append({
                "index": exon_label,
                "start": span_start,
                "end": span_end,
                "seq_region_name": seq_region_name,
                "contains_coding": True,
                "coding_start_genomic": span_start,
                "coding_end_genomic": span_end,
            })
        overrides.append({
            "isoform_label": iso_label,
            "exon_label": exon_label,
            "start": span_start,
            "end": span_end,
            "chrom": chrom_norm or chrom_short or chrom_raw,
        })

    if overrides:
        structured_goal["explicit_exon_overrides"] = overrides
    return overrides


def _explicit_splice_plan_from_targets(
    targets: List[Dict[str, Any]],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    *,
    existing_plan: Optional[List[Dict[str, Any]]] = None,
    primary_focus_exons: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    from . import features as feature_rules
    plan: List[Dict[str, Any]] = []
    isoform_labels = list(isoform_transcripts.keys()) if isinstance(isoform_transcripts, dict) else []
    primary_focus_exons = {int(val) for val in (primary_focus_exons or set()) if isinstance(val, int)}
    existing_keys: Set[Tuple[str, int, str]] = set()
    for entry in existing_plan or []:
        if not isinstance(entry, dict):
            continue
        chrom_val = entry.get("chrom")
        pos_val = entry.get("position")
        site_val = str(entry.get("site") or "").strip().lower()
        try:
            pos_int = int(pos_val)
        except Exception:
            continue
        if site_val not in {"acceptor", "donor"} or chrom_val is None:
            continue
        existing_keys.add((str(chrom_val), pos_int, site_val))
    for target in targets:
        chrom = target.get("chrom")
        start, end = _explicit_target_effective_span(target)
        strand = target.get("strand") or "+"
        if chrom is None or start is None or end is None:
            continue
        if strand == "-":
            acceptor_pos = end
            donor_pos = start
        else:
            acceptor_pos = start
            donor_pos = end

        iso_label = target.get("isoform_label")
        if iso_label:
            present_in = [iso_label]
        else:
            present_in = isoform_labels[:]
        absent_in = [lab for lab in isoform_labels if lab not in present_in]
        covers_all = not absent_in
        exon_label = target.get("exon_label")
        exon_indices = {iso_label: exon_label} if iso_label and isinstance(exon_label, int) else {}
        target_delta = str(target.get("desired_delta") or "").strip().lower()
        matches_focus = bool(isinstance(exon_label, int) and int(exon_label) in primary_focus_exons)
        target_keys = {
            (str(chrom), int(acceptor_pos), "acceptor"),
            (str(chrom), int(donor_pos), "donor"),
        }
        matches_existing = bool(target_keys & existing_keys)
        is_primary_target = not existing_keys or matches_focus or matches_existing
        delta_value = target_delta if is_primary_target and target_delta in {"increase", "decrease"} else "context"
        delta_per_isoform = {lab: delta_value for lab in present_in} if present_in else {}
        uniqueness = "unique" if len(present_in) == 1 else "shared"
        explicit_role = "primary" if is_primary_target else "supplemental"

        for site_kind, pos in (("acceptor", acceptor_pos), ("donor", donor_pos)):
            if not isinstance(pos, int):
                continue
            # A coordinate-specific intervention does not erase the same
            # anatomical boundary from other real reference transcripts.
            present_in, exon_indices = [], {}
            for label, transcript in isoform_transcripts.items():
                exons = transcript.get("exons_tx") or []
                tx_strand = row_geometry._strand_char(transcript.get("strand"), "+")
                for ordinal, exon in enumerate(exons, 1):
                    tx_chrom = exon.get("seq_region_name") or transcript.get("chrom") or (transcript.get("metadata") or {}).get("seq_region_name")
                    boundary = exon.get("start") if (site_kind == "acceptor") == (tx_strand == "+") else exon.get("end")
                    internal = ordinal > 1 if site_kind == "acceptor" else ordinal < len(exons)
                    if internal and tx_strand == strand and boundary == pos and feature_rules._normalize_overlap_chromosome(tx_chrom) == feature_rules._normalize_overlap_chromosome(chrom):
                        present_in.append(label); exon_indices[label] = exon.get("index", ordinal)
                        break
            absent_in = [label for label in isoform_labels if label not in present_in]
            covers_all = not absent_in
            uniqueness = "unique" if len(present_in) == 1 else "shared"
            delta_per_isoform = {label:delta_value for label in present_in}
            if not present_in and isoform_transcripts:
                continue  # An explicit terminal end is not an internal junction.
            plan.append({
                "chrom": chrom,
                "explicit_start": start,
                "explicit_end": end,
                "requested_exon_label": target.get("requested_exon_label"),
                "position": pos,
                "site": site_kind,
                "strand": strand,
                "delta_direction": delta_value,
                "present_in": present_in,
                "absent_in": absent_in,
                "exon_indices": exon_indices,
                "uniqueness": uniqueness,
                "all_coding": None,
                "covers_all_isoforms": covers_all,
                "delta_per_isoform": delta_per_isoform,
                "explicit_target_role": explicit_role,
                "source": "explicit_splice_target",
                "anatomical_presence_status": "reference_geometry_checked" if isoform_transcripts else "unverified_request_defined_site",
            })

    plan.sort(key=lambda item: (item.get("chrom") or "", item.get("position") or 0, item.get("site") or ""))
    return plan


def _merge_explicit_splice_plan_entries(
    base_plan: List[Dict[str, Any]],
    base_comparisons: List[Dict[str, Any]],
    explicit_plan: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not explicit_plan:
        return base_plan, base_comparisons

    merged_plan = [dict(entry) for entry in base_plan if isinstance(entry, dict)]
    merged_comparisons = [dict(entry) for entry in base_comparisons if isinstance(entry, dict)]

    def _key(entry: Dict[str, Any]) -> Optional[Tuple[str, int, str]]:
        if not isinstance(entry, dict):
            return None
        chrom = entry.get("chrom")
        pos = entry.get("position")
        site = str(entry.get("site") or "").strip().lower()
        try:
            pos_int = int(pos)
        except Exception:
            return None
        if chrom is None or site not in {"acceptor", "donor"}:
            return None
        return str(chrom), pos_int, site

    plan_index = {_key(entry): idx for idx, entry in enumerate(merged_plan) if _key(entry) is not None}
    comparison_index = {
        _key(entry): idx for idx, entry in enumerate(merged_comparisons) if _key(entry) is not None
    }

    for explicit_entry in explicit_plan:
        if not isinstance(explicit_entry, dict):
            continue
        entry_key = _key(explicit_entry)
        if entry_key is None:
            continue
        existing_idx = plan_index.get(entry_key)
        if existing_idx is None:
            merged_plan.append(dict(explicit_entry))
            plan_index[entry_key] = len(merged_plan) - 1
        else:
            merged_entry = merged_plan[existing_idx]
            for field in ("explicit_start", "explicit_end", "explicit_target_role", "requested_exon_label"):
                if explicit_entry.get(field) is not None:
                    merged_entry[field] = explicit_entry.get(field)
            source_bits = [
                bit
                for bit in {
                    str(merged_entry.get("source") or "").strip(),
                    str(explicit_entry.get("source") or "").strip(),
                }
                if bit
            ]
            if source_bits:
                merged_entry["source"] = "+".join(sorted(source_bits))
            existing_delta = str(merged_entry.get("delta_direction") or "").strip().lower()
            explicit_delta = str(explicit_entry.get("delta_direction") or "").strip().lower()
            if existing_delta == "context" and explicit_delta in {"increase", "decrease"}:
                merged_entry["delta_direction"] = explicit_delta
                if isinstance(explicit_entry.get("delta_per_isoform"), dict):
                    merged_entry["delta_per_isoform"] = dict(explicit_entry["delta_per_isoform"])

        comparison_entry = {
            "chrom": explicit_entry.get("chrom"),
            "position": explicit_entry.get("position"),
            "site": explicit_entry.get("site"),
            "strand": explicit_entry.get("strand"),
            "present_in": explicit_entry.get("present_in"),
            "absent_in": explicit_entry.get("absent_in"),
            "exon_indices": explicit_entry.get("exon_indices"),
            "covers_all_isoforms": explicit_entry.get("covers_all_isoforms"),
            "explicit_start": explicit_entry.get("explicit_start"),
            "explicit_end": explicit_entry.get("explicit_end"),
            "explicit_target_role": explicit_entry.get("explicit_target_role"),
        }
        comp_idx = comparison_index.get(entry_key)
        if comp_idx is None:
            merged_comparisons.append(comparison_entry)
            comparison_index[entry_key] = len(merged_comparisons) - 1
        else:
            existing_comp = merged_comparisons[comp_idx]
            for field in ("explicit_start", "explicit_end", "explicit_target_role"):
                if comparison_entry.get(field) is not None:
                    existing_comp[field] = comparison_entry.get(field)

    merged_plan.sort(key=lambda item: (item.get("chrom") or "", item.get("position") or 0, item.get("site") or ""))
    merged_comparisons.sort(
        key=lambda item: (item.get("chrom") or "", item.get("position") or 0, item.get("site") or "")
    )
    return merged_plan, merged_comparisons


def _canonical_site_label(site_entry: Dict[str, Any]) -> Optional[str]:
    kind = str(site_entry.get("site") or "").strip().lower()
    if kind not in {"acceptor", "donor"}:
        return None
    position = site_entry.get("position")
    try:
        position_int = int(position)
    except Exception:
        return None
    return f"{kind}@{position_int}"


def _suggest_safeguard_direction(entry: Dict[str, Any]) -> Tuple[str, str]:
    if entry.get("objective_membership_complete") is False:
        return "neutral", "objective_reference_membership_unresolved"
    if entry.get("preserved_isoforms"):
        return "neutral", "preserve_requested_reference"
    if entry.get("conflict_between_objectives"):
        return "neutral", "conflict_between_objectives"
    if entry.get("shared_with_beneficial"):
        return "neutral", "shared_with_beneficial"

    decision = str(entry.get("decision_direction") or "").strip().lower()
    if decision in {"increase", "decrease"}:
        return ("no_decrease" if decision == "increase" else "no_increase"), f"decision_direction:{decision}"

    beneficial = entry.get("beneficial_isoforms") or []
    pathogenic = entry.get("pathogenic_isoforms") or []
    if beneficial and not pathogenic:
        return "no_decrease", "beneficial_only"
    if pathogenic and not beneficial:
        return "no_increase", "pathogenic_only"

    net_hint = entry.get("net_effect_hint") or "context_only"
    return "neutral", str(net_hint)


def _safeguard_entry_label(entry: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(entry, dict):
        return None
    for key in ("label", "canonical_label", "label_hint"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    site_kind = str(entry.get("site") or entry.get("site_kind") or "").strip().lower()
    position = _safe_int(entry.get("position"))
    if site_kind in {"acceptor", "donor"} and position is not None:
        return f"{site_kind}@{position}"
    return None


def _safeguard_isoform_set(entry: Optional[Dict[str, Any]], key: str) -> Set[str]:
    if not isinstance(entry, dict):
        return set()
    values = entry.get(key) or []
    if not isinstance(values, (list, tuple, set)):
        return set()
    return {str(value).strip() for value in values if str(value).strip()}


def _safeguard_entry_direction(entry: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(entry, dict):
        return None
    for key in ("decision_direction", "delta_direction"):
        value = str(entry.get(key) or "").strip().lower()
        if value in {"increase", "decrease"}:
            return value
    recommended = entry.get("recommended_directions") or []
    if isinstance(recommended, list):
        directions = {
            str(item.get("direction") or "").strip().lower()
            for item in recommended
            if isinstance(item, dict) and str(item.get("direction") or "").strip().lower() in {"increase", "decrease"}
        }
        if len(directions) == 1:
            return next(iter(directions))
    return None


def _safeguard_candidate_has_objective_signal(entry: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(entry, dict):
        return False
    beneficial = _safeguard_isoform_set(entry, "beneficial_isoforms")
    pathogenic = _safeguard_isoform_set(entry, "pathogenic_isoforms")
    return bool(
        beneficial
        or pathogenic
        or entry.get("conflict_between_objectives")
        or entry.get("shared_with_beneficial")
        or entry.get("preserved_isoforms")
        or entry.get("explicit_exon_objective_ids")
        or entry.get("paired_exon_objective")
        or entry.get("objective_membership_complete") is False
        or entry.get("required")
        or entry.get("monitoring_purpose") == "splice_neighborhood"
        or any(entry.get(key) is not None for key in ("max_abs_delta", "max_increase", "max_decrease"))
    )


def _classify_safeguard_candidate_for_target(
    primary_entry: Optional[Dict[str, Any]],
    candidate_entry: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    primary_label = _safeguard_entry_label(primary_entry)
    candidate_label = _safeguard_entry_label(candidate_entry)
    if not primary_label or not candidate_label:
        return "drop", "invalid_label"
    if primary_label == candidate_label:
        if candidate_entry.get("required") or any(candidate_entry.get(key) is not None
                                                 for key in ("max_abs_delta", "max_increase", "max_decrease")):
            return "keep", "explicit_primary_bound"
        return "drop", "derived_self_guard"

    if not _safeguard_candidate_has_objective_signal(candidate_entry):
        return "drop", "no_objective_signal"
    if candidate_entry.get("required") or any(candidate_entry.get(key) is not None
                                             for key in ("max_abs_delta", "max_increase", "max_decrease")):
        return "keep", "explicit_guard_policy"
    if candidate_entry.get("paired_exon_objective"):
        return "keep", "target_exon_reciprocal_directional_guard"
    if candidate_entry.get("objective_membership_complete") is False:
        return "keep", "objective_reference_membership_unresolved"
    if candidate_entry.get("monitoring_purpose") == "splice_neighborhood":
        return "keep", "nearby_reference_junction"
    if (set(primary_entry.get("explicit_exon_objective_ids") or [])
            & set(candidate_entry.get("explicit_exon_objective_ids") or [])):
        return "keep", "explicit_exon_reciprocal_guard"

    primary_present = _safeguard_isoform_set(primary_entry, "present_in")
    candidate_present = _safeguard_isoform_set(candidate_entry, "present_in")
    primary_absent = _safeguard_isoform_set(primary_entry, "absent_in")
    candidate_absent = _safeguard_isoform_set(candidate_entry, "absent_in")
    primary_direction = _safeguard_entry_direction(primary_entry)
    candidate_direction = _safeguard_entry_direction(candidate_entry)
    same_bundle = bool(primary_present and candidate_present and primary_present == candidate_present and primary_absent == candidate_absent)
    if same_bundle:
        # Transcript membership does not make measurements at two distinct
        # junctions interchangeable. A compatible directional guard still
        # catches reciprocal effects opposing the requested route.
        guard = candidate_entry.get("suggested_guard") or _suggest_safeguard_direction(candidate_entry)[0]
        compatible_guard = {"decrease": "no_increase", "increase": "no_decrease"}.get(primary_direction)
        if compatible_guard and guard == compatible_guard and candidate_direction in {None, primary_direction}:
            return "keep", "reciprocal_directional_guard"
        return "ambiguous", "same_bundle_guard_requires_context"

    if candidate_entry.get("unique_to_beneficial") or candidate_entry.get("unique_to_pathogenic"):
        return "keep", "unique_objective_junction"

    candidate_beneficial = _safeguard_isoform_set(candidate_entry, "beneficial_isoforms")
    candidate_pathogenic = _safeguard_isoform_set(candidate_entry, "pathogenic_isoforms")
    if candidate_beneficial and not candidate_pathogenic:
        return "keep", "beneficial_only_junction"
    if candidate_pathogenic and not candidate_beneficial:
        return "keep", "pathogenic_only_junction"

    if candidate_entry.get("conflict_between_objectives") or candidate_entry.get("shared_with_beneficial"):
        return "ambiguous", "shared_or_conflicted_junction"

    primary_beneficial = _safeguard_isoform_set(primary_entry, "beneficial_isoforms")
    primary_pathogenic = _safeguard_isoform_set(primary_entry, "pathogenic_isoforms")
    primary_objective_isoforms = primary_beneficial | primary_pathogenic
    candidate_objective_isoforms = candidate_beneficial | candidate_pathogenic
    if candidate_objective_isoforms and primary_objective_isoforms and candidate_objective_isoforms.isdisjoint(primary_objective_isoforms):
        return "keep", "distinct_objective_bundle"
    if candidate_objective_isoforms:
        return "ambiguous", "mixed_objective_bundle"

    return "drop", "no_objective_signal"


def _build_ambiguous_safeguard_case(
    primary_entry: Dict[str, Any],
    candidate_entry: Dict[str, Any],
    classification_reason: str,
) -> Dict[str, Any]:
    primary_label = _safeguard_entry_label(primary_entry) or ""
    candidate_label = _safeguard_entry_label(candidate_entry) or ""
    primary_direction = _safeguard_entry_direction(primary_entry)
    candidate_direction = _safeguard_entry_direction(candidate_entry)
    primary_present = _safeguard_isoform_set(primary_entry, "present_in")
    candidate_present = _safeguard_isoform_set(candidate_entry, "present_in")
    primary_absent = _safeguard_isoform_set(primary_entry, "absent_in")
    candidate_absent = _safeguard_isoform_set(candidate_entry, "absent_in")
    primary_beneficial = sorted(_safeguard_isoform_set(primary_entry, "beneficial_isoforms"))
    primary_pathogenic = sorted(_safeguard_isoform_set(primary_entry, "pathogenic_isoforms"))
    candidate_beneficial = sorted(_safeguard_isoform_set(candidate_entry, "beneficial_isoforms"))
    candidate_pathogenic = sorted(_safeguard_isoform_set(candidate_entry, "pathogenic_isoforms"))
    return {
        "primary_label": primary_label,
        "candidate_label": candidate_label,
        "classification_reason": classification_reason,
        "primary": {
            "direction": primary_direction,
            "present_in": sorted(primary_present),
            "absent_in": sorted(primary_absent),
            "beneficial_isoforms": primary_beneficial,
            "pathogenic_isoforms": primary_pathogenic,
        },
        "candidate": {
            "direction": candidate_direction,
            "guard_kind": candidate_entry.get("suggested_guard") or _suggest_safeguard_direction(candidate_entry)[0],
            "guard_policy": "advisory",
            "present_in": sorted(candidate_present),
            "absent_in": sorted(candidate_absent),
            "beneficial_isoforms": candidate_beneficial,
            "pathogenic_isoforms": candidate_pathogenic,
            "conflict_between_objectives": bool(candidate_entry.get("conflict_between_objectives")),
            "shared_with_beneficial": bool(candidate_entry.get("shared_with_beneficial")),
            "unique_to_pathogenic": bool(candidate_entry.get("unique_to_pathogenic")),
            "unique_to_beneficial": bool(candidate_entry.get("unique_to_beneficial")),
            "same_bundle_as_primary": (
                bool(primary_present and candidate_present)
                and primary_present == candidate_present
                and primary_absent == candidate_absent
            ),
            "same_direction_as_primary": bool(
                primary_direction
                and candidate_direction
                and primary_direction == candidate_direction
            ),
        },
    }


def _resolve_safeguard_selection_context(
    structured_goal: Optional[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    user_request = ""
    isoform_objectives: List[Dict[str, Any]] = []
    trace_log: Optional[List[Dict[str, Any]]] = None
    if not isinstance(structured_goal, dict):
        return user_request, isoform_objectives, trace_log

    raw_objectives = structured_goal.get("splice_isoform_objectives")
    if isinstance(raw_objectives, list):
        isoform_objectives = [obj for obj in raw_objectives if isinstance(obj, dict)]

    for key in ("user_request", "request_text", "request"):
        value = structured_goal.get(key)
        if isinstance(value, str) and value.strip():
            user_request = value.strip()
            break

    strategy_analysis = structured_goal.get("splice_strategy_analysis")
    if isinstance(strategy_analysis, dict):
        if not user_request:
            context_payload = strategy_analysis.get("context_payload")
            if isinstance(context_payload, dict):
                value = context_payload.get("user_request")
                if isinstance(value, str) and value.strip():
                    user_request = value.strip()
        trace_candidate = strategy_analysis.get("agent_trace")
        if isinstance(trace_candidate, list):
            trace_log = trace_candidate

    return user_request, isoform_objectives, trace_log


def _build_safeguard_candidates(candidate_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for entry in candidate_entries:
        if not isinstance(entry, dict):
            continue
        label = entry.get("canonical_label") or entry.get("label_hint")
        if not label:
            continue
        label_text = str(label)
        if label_text in seen:
            continue
        seen.add(label_text)
        suggested_guard, guard_reason = _suggest_safeguard_direction(entry)
        candidates.append(
            {
                "label": label_text,
                "site_kind": entry.get("site_kind"),
                "position": entry.get("position"),
                "present_in": entry.get("present_in"),
                "absent_in": entry.get("absent_in"),
                "beneficial_isoforms": entry.get("beneficial_isoforms"),
                "pathogenic_isoforms": entry.get("pathogenic_isoforms"),
                "neutral_isoforms": entry.get("neutral_isoforms"),
                "net_effect_hint": entry.get("net_effect_hint"),
                "conflict_between_objectives": entry.get("conflict_between_objectives"),
                "shared_with_beneficial": entry.get("shared_with_beneficial"),
                "unique_to_pathogenic": entry.get("unique_to_pathogenic"),
                "unique_to_beneficial": entry.get("unique_to_beneficial"),
                "decision_direction": entry.get("decision_direction"),
                "recommended_directions": entry.get("recommended_directions"),
                "suggested_guard": suggested_guard,
                "suggested_guard_reason": guard_reason,
            }
        )
    return candidates


def _build_safeguard_candidates_by_target(
    splice_plan: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    structured_goal: Optional[Dict[str, Any]] = None,
    measured_site_labels: Optional[Set[str]] = None,
    *,
    review_checkpoint_directory: Optional[str] = None,
    review_primary_labels: Optional[Set[str]] = None,
    measurement_coverage=None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Bind derived guards to reference objectives, not an optional cache.

    Reconstruct design-plan candidates within the supplied measured-site scope.
    Nearby reference junctions remain guards even if measurement is unavailable.
    Existing guards remain visible even when their measurements are missing.
    Explicit numeric policy is carried through separately from derived direction.
    Restrict only the primary actions. Every original site remains available as
    a safeguard on the surviving actions.
    """
    mapping: Dict[str, List[Dict[str, Any]]] = {}
    if not splice_plan:
        return mapping
    from aso_agents.splice_reference_scope import bind_safeguard_reference
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    full_plan = goal.get("splice_site_plan")
    full_plan = full_plan if isinstance(full_plan, list) else []
    from aso_agents.splice_safeguards import neighborhood_guard_sites, physical_site, target_exon_pairs, paired_exon_guard
    from aso_agents.splice_recommendations import resolve_routing_exon_objectives
    from aso_agents.preservation import protected_junctions
    exon_pairs = target_exon_pairs(goal, splice_plan)
    exon_pair_keys = set(exon_pairs) | {pair['partner_key'] for pair in exon_pairs.values()}
    protected_keys = {physical_site(ref) for refs in protected_junctions(goal).values() for ref in refs}
    explicit_objectives = [o for o in resolve_routing_exon_objectives(goal)
        if o.get("status") == "resolved" and (o.get("identity") or {}).get("status") == "verified_explicit_span"]
    context = neighborhood_guard_sites(goal, splice_plan)
    protected_labels = set()
    # Include every explicit preservation guard before model review. The final
    # executor independently reapplies these same mandatory bounds.
    if protected_keys:
        protected_refs, protected_labels = _routing_preservation_context(goal, splice_plan)
        for label in sorted(protected_labels):
            refs = protected_refs[label]
            ref = refs[0]
            context.append({**ref, 'label': label, 'canonical_label': label,
                'monitoring_purpose': 'preservation', 'delta_direction': 'context',
                'present_in': sorted({r['isoform_label'] for r in refs}),
                'exon_indices': {r['isoform_label']: r['exon_index'] for r in refs}})
    site_by_label = {_canonical_site_label(site): site for site in full_plan + context + splice_plan
                     if isinstance(site, dict) and _canonical_site_label(site)}
    reconciled: List[Dict[str, Any]] = []
    policy_changes: List[Dict[str, Any]] = []
    sources = {"cached": 0, "reconstructed": 0}

    def bind(candidate: Dict[str, Any]) -> Dict[str, Any]:
        candidate = dict(candidate)
        if candidate.pop("safeguard_review", None) is not None:
            for field in ("suggested_guard", "suggested_guard_reason", "target_guard_reason", "guard_policy_source"):
                candidate.pop(field, None)
        # This policy is scoped to one job and primary boundary. Recompute it
        # after cache reuse rather than borrowing another route's exemption.
        if candidate.pop("paired_exon_objective", None) is not None:
            for field in ("suggested_guard", "suggested_guard_reason", "target_guard_reason", "guard_policy_source"):
                candidate.pop(field, None)
        site = site_by_label.get(_safeguard_entry_label(candidate), {})
        result = bind_safeguard_reference({**site, **candidate}, site, goal)
        result.pop("explicit_exon_objective_ids", None)
        if result.get("objective_membership_scope") == "physically_inspected_transcript_catalog":
            suggestion, reason = _suggest_safeguard_direction(result)
            if suggestion != result.get("suggested_guard"):
                policy_changes.append({"label": _safeguard_entry_label(result),
                                       "previous": result.get("suggested_guard"), "reconciled": suggestion})
            result.update(suggested_guard=suggestion, suggested_guard_reason=reason,
                          guard_policy_source="reference_reconciled_objectives")
        key = physical_site(site)
        matching = [o for o in explicit_objectives if key and key[:2] ==
                    (str(o["chrom"]).removeprefix("chr"), o["strand"])
                    and key[3] == o[key[2] + "_position"]]
        if matching:
            result["explicit_exon_objective_ids"] = [o["objective_id"] for o in matching]
            directions = {o["direction"] for o in matching}
            if not any(result.get(k) for k in ("beneficial_isoforms", "pathogenic_isoforms", "preserved_isoforms")):
                suggestion = ({"increase": "no_decrease", "decrease": "no_increase"}[next(iter(directions))]
                              if len(directions) == 1 else "neutral")
                result.update(suggested_guard=suggestion,
                    suggested_guard_reason="checked_explicit_exon_objective",
                    guard_policy_source="physical_explicit_exon_objective")
        if result['label'] in protected_labels:
            from aso_agents.preservation import required_routing_safeguards
            enforced = required_routing_safeguards([result], {result['label']})[0]
            result.update(enforced)
        return result

    for candidate in candidates:
        if isinstance(candidate, dict) and _safeguard_entry_label(candidate):
            reconciled.append(bind({**candidate, "label": _safeguard_entry_label(candidate)}))
            sources["cached"] += 1
    cached_labels = {_safeguard_entry_label(candidate) for candidate in reconciled}
    for site in splice_plan + context:
        if not isinstance(site, dict):
            continue
        label = _canonical_site_label(site)
        is_context = site.get("monitoring_purpose") in {"splice_neighborhood", "target_exon_boundary", "preservation"}
        if not label or label in cached_labels:
            continue
        candidate = bind({**site, "label": label})
        if (not is_context and physical_site(site) not in exon_pair_keys and not candidate.get("explicit_exon_objective_ids")
                and measured_site_labels is not None and label not in measured_site_labels):
            continue
        # An unscoped or unrelated site must not become a guard by mere existence.
        if not is_context and physical_site(site) not in exon_pair_keys and not any(candidate.get(key) for key in ("beneficial_isoforms", "pathogenic_isoforms",
                                                  "preserved_isoforms", "conflict_between_objectives",
                                                  "shared_with_beneficial", "explicit_exon_objective_ids")):
            if candidate.get("objective_membership_complete") is not False:
                continue
        if not candidate.get("suggested_guard"):
            suggestion, reason = _suggest_safeguard_direction(candidate)
            candidate.update(suggested_guard=suggestion, suggested_guard_reason=reason,
                             guard_policy_source="resolved_site_objectives")
        reconciled.append(candidate)
        cached_labels.add(label)
        sources["reconstructed"] += 1
    candidates = reconciled
    user_request, _, trace_log = _resolve_safeguard_selection_context(structured_goal)
    candidate_by_label = {
        label: cand
        for cand in candidates
        for label in [_safeguard_entry_label(cand)]
        if label
    }
    from aso_agents.safeguard_review import review_case, review_plan, apply_decision
    review_cases = []
    reviewed_case_ids = set()
    entries = []
    for site in splice_plan:
        if not isinstance(site, dict):
            continue
        label = _canonical_site_label(site)
        if not label or (review_primary_labels is not None and label not in review_primary_labels):
            continue
        primary_entry = {**site, **(candidate_by_label.get(label) or {}), "label": label}
        mapping[label] = []
        for candidate in candidates:
            cand = paired_exon_guard(candidate, site, exon_pairs, protected_sites=protected_keys)
            if cand.get("monitoring_purpose") == "splice_neighborhood" and not (
                    cand.get("paired_exon_objective") or cand.get("required")
                    or any(cand.get(k) is not None for k in ("max_abs_delta", "max_increase", "max_decrease"))):
                primary_key, guard_key = physical_site(site), physical_site(cand)
                if (not primary_key or not guard_key or primary_key[:2] != guard_key[:2]
                        or abs(primary_key[3]-guard_key[3]) > cand["neighborhood_radius_bp"]):
                    continue
            action, reason = _classify_safeguard_candidate_for_target(primary_entry, cand)
            # Invalid identities and the route's own unconstrained score are
            # structural exclusions. Every other proposed check gets review.
            if reason in {"invalid_label", "derived_self_guard"}:
                continue
            locked = bool(cand.get("required") or physical_site(cand) in protected_keys
                or any(cand.get(k) is not None for k in ("max_abs_delta", "max_increase", "max_decrease")))
            pair = exon_pairs.get(physical_site(site))
            pair = pair if pair and pair['partner_key'] == physical_site(cand) else None
            case = review_case(primary_entry, cand, action, reason, locked=locked, paired_exon=pair)
            if case['case_id'] in reviewed_case_ids:
                continue
            review_cases.append(case)
            reviewed_case_ids.add(case['case_id'])
            entries.append((label, cand, action, reason, case))
    review = review_plan({**goal, 'user_request': user_request}, review_cases, traces=trace_log,
                         checkpoint_directory=review_checkpoint_directory, measurement_coverage=measurement_coverage)
    selections = []
    for label, cand, fallback_action, reason, case in entries:
        decision = review['decisions'].get(case['case_id'])
        # An unreviewed irrelevant-site proposal keeps its original exclusion.
        if fallback_action == 'drop' and decision is None and not case['locked']:
            action = 'drop'
        else:
            mapping[label].append(apply_decision(cand, decision, locked=case['locked']))
            action = 'observe' if decision and decision['policy'] == 'observe' else 'keep'
        selections.append({'primary_label': label, 'candidate_label': cand['label'],
            'action': action, 'source': decision.get('source', 'model_review') if decision else 'default_fallback',
            'reason': decision['rationale'] if decision else reason,
            'case_id': case['case_id'], 'locked': case['locked'],
            **({'shared_review_id': decision['shared_review_id']} if decision and decision.get('shared_review_id') else {}),
            **({'paired_exon_objective': cand['paired_exon_objective']} if cand.get('paired_exon_objective') else {})})
    if isinstance(structured_goal, dict):
        structured_goal["safeguard_selection_audit"] = {
            "candidate_sources": sources, "reference_policy_changes": policy_changes,
            "measured_site_labels": sorted(measured_site_labels) if measured_site_labels is not None else None,
            "model_review": review, "selections": selections,
        }
    return mapping


def _measured_safeguard_site_labels(scored_path: str) -> Set[str]:
    """Use the same site parser as execution to scope cache reconstruction."""
    from aso_agents.splice_strategy_router_agent import _collect_available_labels
    return _collect_available_labels(scored_path)


def _routing_preservation_context(structured_goal: Dict[str, Any], splice_plan: List[Dict[str, Any]]):
    """Share the reference-resolved preservation scope across routing modes."""
    from aso_agents.preservation import protected_junctions
    protected = protected_junctions(structured_goal)
    monitoring_labels = {_canonical_site_label(site) for site in splice_plan if isinstance(site, dict)}
    preservation_sites = (reference_choice._build_splice_sites_for_eval(structured_goal, None, window_bp=10) if protected else [])
    monitoring_labels.update(site['canonical_label'] for site in preservation_sites
                             if site.get('monitoring_purpose') == 'preservation')
    return protected, set(protected).intersection(monitoring_labels)


def _format_safeguard_reason(candidate: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(candidate, dict):
        return None
    if candidate.get("guard_policy_source") in {"model_review", "site_evidence"}:
        return candidate.get("target_guard_reason")
    if candidate.get("paired_exon_objective"):
        return candidate.get("target_guard_reason")
    if candidate.get("objective_membership_complete") is False:
        return "Objective transcript membership is unresolved in the inspected catalog; this guard does not establish isoform sparing."
    if candidate.get("reference_scope_note"):
        return str(candidate["reference_scope_note"])
    reason = str(candidate.get("target_guard_reason") or "").strip()
    if not reason:
        reason = str(candidate.get("suggested_guard_reason") or "").strip()
    if not reason:
        reason = str(candidate.get("net_effect_hint") or "").strip()
    if not reason:
        return None
    reason_map = {
        "conflict_between_objectives": "conflicts between objectives",
        "shared_with_beneficial": "shared with beneficial isoforms",
        "beneficial_only": "beneficial-only junction",
        "pathogenic_only": "pathogenic-only junction",
        "context_only": "context-only safeguard",
    }
    if reason in reason_map:
        return reason_map[reason]
    if reason.startswith("decision_direction:"):
        direction = reason.split(":", 1)[1].strip()
        if direction in {"increase", "decrease"}:
            return f"respect decision to {direction}"
    if " " not in reason and "_" in reason:
        return reason.replace("_", " ")
    return reason


def _default_safeguards_from_candidates(
    candidates: List[Dict[str, Any]],
    default_max_abs_delta: float = DEFAULT_GUARD_TOLERANCE,
) -> List[Dict[str, Any]]:
    safeguards: List[Dict[str, Any]] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        label = cand.get("label")
        if not label:
            continue
        beneficial = cand.get("beneficial_isoforms") or []
        pathogenic = cand.get("pathogenic_isoforms") or []
        include = bool(
            cand.get("conflict_between_objectives")
            or cand.get("shared_with_beneficial")
            or beneficial
            or pathogenic
            or cand.get("preserved_isoforms")
            or cand.get("explicit_exon_objective_ids")
            or cand.get("paired_exon_objective")
            or cand.get("safeguard_review")
            or cand.get("objective_membership_complete") is False
            or cand.get("required")
            or cand.get("monitoring_purpose") == "splice_neighborhood"
            or any(cand.get(key) is not None for key in ("max_abs_delta", "max_increase", "max_decrease"))
        )
        if not include:
            continue
        guard = cand.get("suggested_guard") or "neutral"
        entry: Dict[str, Any] = {"label": label}
        explicit_bounds = {key: cand[key] for key in ("max_abs_delta", "max_increase", "max_decrease")
                           if cand.get(key) is not None}
        if explicit_bounds:
            entry.update(explicit_bounds)
        elif guard == "observe" and (cand.get("safeguard_review") or {}).get("status") == "reviewed":
            entry["policy"] = "observe"
        elif guard == "no_increase":
            entry["max_increase"] = default_max_abs_delta
        elif guard == "no_decrease":
            entry["max_decrease"] = default_max_abs_delta
        else:
            entry["max_abs_delta"] = default_max_abs_delta
        note = _format_safeguard_reason(cand)
        if note:
            entry["note"] = note
        if cand.get("required") is True:
            entry["required"] = True
        if cand.get("safeguard_review"):
            entry["review"] = deepcopy(cand["safeguard_review"])
        safeguards.append(entry)
    return safeguards
