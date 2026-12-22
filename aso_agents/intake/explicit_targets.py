"""Reconcile requested splice targets with their materialized context."""

import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

from . import (
    catalog as reference_sequences, constraints as constraint_rules, construction as region_builder,
    features as feature_rules, region_rows as row_geometry, services, splice_sites as site_mapping,
    strategy as strategy_rules, transcript_choice as reference_choice,
)
from aso_agents.species_config import normalize_species
from aso_agents.transcript_chooser_agent import _source_identifier_matches
from aso_agents.transcript_metadata import resolved_transcript_metadata


def _ensure_primary_anchor_fields_from_design_programs(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> None:
    if not isinstance(structured_goal, dict):
        return
    raw_programs = structured_goal.get("design_programs")
    if not isinstance(raw_programs, list):
        return
    anchor_program: Optional[Dict[str, Any]] = None
    for entry in raw_programs:
        if isinstance(entry, dict) and entry:
            anchor_program = entry
            break
    if not isinstance(anchor_program, dict):
        return

    copied_keys: List[str] = []
    for key in (
        "intent",
        "desired_effect",
        "exon_label",
        "target_region",
        "run_splice_eval",
        "run_splice_router",
        "focus_exons_only",
        "target_scope",
        "chemistry",
    ):
        current_value = structured_goal.get(key)
        anchor_value = anchor_program.get(key)
        if current_value in (None, "", []):
            if anchor_value not in (None, "", []):
                structured_goal[key] = deepcopy(anchor_value)
                copied_keys.append(key)

    current_policy = structured_goal.get("steric_targeting_policy")
    if current_policy in (None, ""):
        anchor_policy = anchor_program.get("steric_targeting_policy") or anchor_program.get("targeting_policy")
        if anchor_policy not in (None, ""):
            structured_goal["steric_targeting_policy"] = deepcopy(anchor_policy)
            copied_keys.append("steric_targeting_policy")

    if isinstance(final_payload, dict):
        for key in copied_keys:
            final_payload[key] = deepcopy(structured_goal.get(key))


def _ensure_isoform_transcripts_for_target_region(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> None:
    region_builder._recover_translation_start_identity_anchor(structured_goal, final_payload)
    _ensure_primary_anchor_fields_from_design_programs(structured_goal, final_payload)
    allowed_regions = {"utr3", "utr5", "utrs", "translation_start", "cds"}
    target_region = strategy_rules._normalize_target_region(structured_goal.get("target_region"))
    if target_region not in allowed_regions:
        raw_programs = structured_goal.get("design_programs")
        if isinstance(raw_programs, list):
            for entry in raw_programs:
                if not isinstance(entry, dict):
                    continue
                program_region = strategy_rules._normalize_target_region(entry.get("target_region"))
                if program_region in allowed_regions:
                    target_region = program_region
                    structured_goal["target_region"] = target_region
                    if isinstance(final_payload, dict):
                        final_payload["target_region"] = target_region
                    break
    # Explicit transcript windows need their declared references even when no
    # named feature (UTR/CDS/etc.) is selected. Resolve those identities before
    # constraint materialization; a later gapmer catalog cannot repair an
    # already-cached unresolved window. The feature gate below controls only
    # the fallback that chooses an otherwise undeclared default reference.
    from . import runtime as reference_runtime
    from aso_agents.declared_reference_catalog import complete_target_references
    if complete_target_references(reference_runtime, structured_goal, final_payload):
        return

    if target_region not in allowed_regions:
        return

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if isinstance(isoform_transcripts, dict) and isoform_transcripts:
        return

    gene = structured_goal.get("gene_symbol")
    species = normalize_species(structured_goal.get("species"))
    gene_id = structured_goal.get("gene_id")
    if not gene:
        return

    transcript_id: Optional[str] = None
    transcript_lock = structured_goal.get("transcript_lock") if structured_goal.get("transcript_policy") == "user_locked" else None
    selection_record: Dict[str, Any] = {}
    if isinstance(transcript_lock, dict):
        lock_value = transcript_lock.get("value") or transcript_lock.get("transcript_id") or transcript_lock.get("reference_accession")
        if lock_value:
            lock_text = str(lock_value).strip()
            if strategy_rules._looks_like_ensembl_transcript_accession(lock_text):
                transcript_id = lock_text
            elif strategy_rules._looks_like_refseq_transcript_accession(lock_text):
                listing = services.list_transcripts(symbol=gene, species=species, gene_id=gene_id)
                selected, provenance = strategy_rules._select_locked_default_splice_context_transcript(
                    structured_goal, listing.get("transcripts") or [], species=species)
                if selected:
                    transcript_id = selected.get("id")
                    selection_record = {**selected, "reference_accession_resolution": provenance}
        # An unresolved lock is a missing reference, not permission to choose
        # an unrelated canonical transcript.
        if not transcript_id:
            return

    if not transcript_id:
        try:
            transcript_id = reference_sequences._pick_canonical_transcript_id(
                gene_symbol=gene,
                species=species,
                gene_id=gene_id,
            )
        except Exception:
            transcript_id = None

    if not transcript_id:
        return

    try:
        structure = reference_choice._fetch_transcript_structure(transcript_id)
    except Exception:
        return
    if not _source_identifier_matches(structure, transcript_id):
        return

    sites = reference_choice._extract_splice_sites(structure)
    strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
    structured_goal["isoform_transcripts"] = {
        transcript_id: {
            "transcript_id": transcript_id,
            "metadata": resolved_transcript_metadata(structure, selection_record),
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
    }
    if isinstance(final_payload, dict):
        final_payload["isoform_transcripts"] = deepcopy(structured_goal["isoform_transcripts"])


def _ensure_isoform_transcripts_for_explicit_targets(structured_goal: Dict[str, Any]) -> None:
    explicit_targets = structured_goal.get("explicit_splice_targets")
    if not explicit_targets:
        return
    target_entries = explicit_targets if isinstance(explicit_targets, list) else [explicit_targets]

    def _attach_default_isoform_label(iso_label: Optional[str]) -> None:
        if not iso_label:
            return
        for entry in target_entries:
            if not isinstance(entry, dict):
                continue
            if entry.get("isoform_label") or "reference_exon_index" in entry:
                continue
            entry["isoform_label"] = iso_label

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if isinstance(isoform_transcripts, dict) and isoform_transcripts:
        if len(isoform_transcripts) == 1:
            _attach_default_isoform_label(next(iter(isoform_transcripts.keys())))
        return

    if structured_goal.get("splice_isoform_objectives") and all(
        isinstance(t, dict) and "reference_exon_index" in t for t in target_entries
    ):
        # Product resolution will supply the catalog. A temporary default
        # can use a different ordinal for this very same physical interval.
        return

    transcript_id: Optional[str] = None
    transcript_lock = structured_goal.get("transcript_lock") if isinstance(structured_goal.get("transcript_lock"), dict) else None
    if isinstance(transcript_lock, dict):
        lock_value = transcript_lock.get("value")
        if lock_value:
            lock_text = str(lock_value).strip()
            match = re.search(r"(ENST\d+(?:\.\d+)?)", lock_text, re.IGNORECASE)
            if match:
                transcript_id = match.group(1)
            else:
                transcript_id = reference_choice._normalize_transcript_id(lock_text)

    if not transcript_id:
        target_transcript_ids = sorted(
            {
                str(candidate)
                for entry in target_entries
                if isinstance(entry, dict)
                for candidate in (
                    reference_choice._normalize_transcript_id(entry.get("transcript_id")),
                    reference_choice._normalize_transcript_id(entry.get("target_transcript_id")),
                    reference_choice._normalize_transcript_id(entry.get("isoform_label")),
                )
                if candidate
            }
        )
        if len(target_transcript_ids) == 1:
            transcript_id = target_transcript_ids[0]
            structured_goal["transcript_lock"] = {
                "type": "transcript_id",
                "value": transcript_id,
                "source": "explicit_splice_target",
            }

    if not transcript_id:
        gene = structured_goal.get("gene_symbol")
        species = normalize_species(structured_goal.get("species"))
        gene_id = structured_goal.get("gene_id")
        if gene:
            try:
                transcript_id = reference_sequences._pick_canonical_transcript_id(
                    gene_symbol=str(gene),
                    species=species,
                    gene_id=gene_id,
                )
            except Exception:
                transcript_id = None

    if not transcript_id:
        return

    try:
        structure = reference_choice._fetch_transcript_structure(transcript_id)
    except Exception:
        return

    sites = reference_choice._extract_splice_sites(structure)
    strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
    lock_match = reference_choice._normalize_transcript_id(transcript_lock.get("value")) if isinstance(transcript_lock, dict) else None
    is_locked_transcript = bool(lock_match and reference_choice._normalize_transcript_id(transcript_id) == lock_match)
    structured_goal["isoform_transcripts"] = {
        transcript_id: {
            "transcript_id": transcript_id,
            "metadata": {
                "id": transcript_id,
                "seq_region_name": structure.get("seq_region_name"),
                "strand": structure.get("strand"),
                "is_canonical": not is_locked_transcript,
            },
            "sites": sites,
            "exons_tx": structure.get("exons_tx") or [],
            "chrom": structure.get("seq_region_name"),
            "strand": strand_char,
        }
    }
    _attach_default_isoform_label(transcript_id)


def _sync_normalized_explicit_splice_targets(
    structured_goal: Dict[str, Any],
    normalized_targets: List[Dict[str, Any]],
) -> None:
    raw_targets = structured_goal.get("explicit_splice_targets")
    if isinstance(raw_targets, dict):
        target_list = [raw_targets]
    elif isinstance(raw_targets, list):
        target_list = raw_targets
    else:
        return

    for target in normalized_targets:
        if not isinstance(target, dict):
            continue
        source_index = target.get("source_index")
        if not isinstance(source_index, int):
            continue
        if source_index < 0 or source_index >= len(target_list):
            continue
        raw_entry = target_list[source_index]
        if not isinstance(raw_entry, dict):
            continue
        for field in (
            "isoform_label",
            "base_isoform_label",
            "strand",
            "exon_label",
            "requested_exon_label",
            "mapped_start",
            "mapped_end",
            "mapping_mode",
            "overlapped_exon_labels",
        ):
            value = target.get(field)
            if value is None:
                continue
            raw_entry[field] = value


def _repair_unverified_explicit_target_outside_transcript(
    target: Dict[str, Any], base_entry: Dict[str, Any]
) -> bool:
    """Prefer a locked annotated exon over an unproven, conflicting span.

    A proposed interval can fall within the gene or transcript yet describe a
    different exon. Transcript-wide bounds alone cannot validate the requested
    exon identity. Preserve user-supplied coordinates for clarification.
    """
    if str(target.get("source") or "").strip().lower() in {
        "request_text", "clarification_answers", "clarification_answer",
        "evaluation_targets",
    }:
        return False
    exon_label = constraint_rules._coerce_standard_exon_constraint_label(
        target.get("requested_exon_label") or target.get("exon_label")
    )
    exon = site_mapping._find_transcript_exon_by_index(base_entry, exon_label)
    if not isinstance(exon, dict):
        return False
    try:
        start, end = sorted((int(target.get("start")), int(target.get("end"))))
        exon_start, exon_end = sorted((int(exon["start"]), int(exon["end"])))
    except (TypeError, ValueError, KeyError):
        return False
    target_chrom = feature_rules._normalize_overlap_chromosome(target.get("chrom"))
    base_chrom = feature_rules._normalize_overlap_chromosome(
        base_entry.get("chrom") or (base_entry.get("metadata") or {}).get("seq_region_name")
    )
    if target_chrom == base_chrom and end >= exon_start and start <= exon_end:
        return False
    target["unverified_proposed_interval"] = {
        key: target.get(key) for key in ("chrom", "start", "end", "strand")
    }
    target["chrom"] = (
        exon.get("seq_region_name") or base_entry.get("chrom")
        or (base_entry.get("metadata") or {}).get("seq_region_name")
    )
    target["start"] = int(exon["start"])
    target["end"] = int(exon["end"])
    target["strand"] = row_geometry._strand_char(base_entry.get("strand"), "+")
    target["coordinate_repair"] = "unverified_interval_replaced_by_locked_annotated_exon"
    return True


def _materialize_modified_isoforms_for_explicit_targets(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> Dict[str, Any]:
    explicit_targets = structured_goal.get("explicit_splice_targets")
    if isinstance(explicit_targets, dict):
        target_list = [explicit_targets]
    elif isinstance(explicit_targets, list):
        target_list = explicit_targets
    else:
        return {}
    if not target_list:
        return {}

    from aso_agents.explicit_target_identity import reconcile_clarified_targets, bind_target_to_reference, reconcile_declared_exon_spans
    exon_goal = {**structured_goal, 'evaluation_targets': [target for target in structured_goal.get('evaluation_targets') or []
                  if isinstance(target, dict) and target.get('target_type') == 'exon']}
    reconciled_spans = reconcile_declared_exon_spans(target_list, site_mapping._evaluation_targets_to_explicit_splice_targets(exon_goal))
    if reconciled_spans != target_list:
        target_list = reconciled_spans
        structured_goal['explicit_splice_targets'] = target_list
    reconciled_targets = reconcile_clarified_targets(target_list)
    if reconciled_targets != target_list:
        target_list = reconciled_targets
        structured_goal["explicit_splice_targets"] = target_list

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return {}

    retained_isoforms: Dict[str, Dict[str, Any]] = {}
    for label, entry in isoform_transcripts.items():
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        if metadata.get("explicit_target_modified") or entry.get("explicit_target_modified"):
            continue
        retained_isoforms[str(label)] = entry
    if retained_isoforms:
        isoform_transcripts.clear()
        isoform_transcripts.update(retained_isoforms)

    default_base_label = next(iter(isoform_transcripts.keys()), None) if len(isoform_transcripts) == 1 else None
    grouped_targets: Dict[str, List[Dict[str, Any]]] = {}
    for raw_target in target_list:
        if not isinstance(raw_target, dict):
            continue
        base_label = site_mapping._explicit_target_base_isoform_label(raw_target, isoform_transcripts, default_base_label)
        if not base_label or base_label not in isoform_transcripts:
            continue
        grouped_targets.setdefault(base_label, []).append(raw_target)

    if not grouped_targets:
        return {}

    modified_pairs: List[Dict[str, Any]] = []
    for base_label, targets_for_base in grouped_targets.items():
        base_entry = isoform_transcripts.get(base_label)
        if not isinstance(base_entry, dict):
            continue
        modified_targets = []
        for target in targets_for_base:
            _repair_unverified_explicit_target_outside_transcript(target, base_entry)
            bind_target_to_reference(target, base_entry)
            exact = [exon for exon in base_entry.get("exons_tx") or []
                     if exon.get("start") == target.get("start") and exon.get("end") == target.get("end")
                     and feature_rules._normalize_overlap_chromosome(exon.get("seq_region_name") or base_entry.get("chrom")) == feature_rules._normalize_overlap_chromosome(target.get("chrom"))
                     and row_geometry._strand_char(base_entry.get("strand"), "+") == row_geometry._strand_char(target.get("strand"), "+")]
            if len(exact) == 1:
                target.update(isoform_label=base_label, base_isoform_label=base_label,
                              exon_label=exact[0].get("index"), mapped_start=exact[0]["start"], mapped_end=exact[0]["end"],
                              mapping_mode="exact_annotated_exon", synthetic_exon_created=False)
            else:
                modified_targets.append(target)
        targets_for_base = modified_targets
        if not targets_for_base:
            continue
        modified_label = f"{base_label}::explicit_target_model"
        modified_entry, target_updates = site_mapping._build_modified_explicit_target_transcript(
            base_label=base_label,
            base_entry=base_entry,
            modified_label=modified_label,
            targets=targets_for_base,
        )
        isoform_transcripts[modified_label] = modified_entry
        base_metadata = base_entry.get("metadata") if isinstance(base_entry.get("metadata"), dict) else {}
        base_metadata = deepcopy(base_metadata)
        base_metadata["explicit_target_original_partner"] = modified_label
        base_metadata["explicit_target_preserved_original"] = True
        base_entry["metadata"] = base_metadata
        for raw_target in targets_for_base:
            raw_target["base_isoform_label"] = base_label
            raw_target["isoform_label"] = modified_label
            for field, value in (target_updates.get(id(raw_target)) or {}).items():
                raw_target[field] = value
        modified_pairs.append(
            {
                "base_isoform_label": base_label,
                "modified_isoform_label": modified_label,
                "overlap_exon_labels": modified_entry.get("explicit_target_replaced_exons") or [],
                "target_count": len(targets_for_base),
            }
        )

    structured_goal["isoform_transcripts"] = isoform_transcripts
    final_payload["isoform_transcripts"] = deepcopy(isoform_transcripts)
    return {"modified_pairs": modified_pairs}


def _synthesize_explicit_splice_objectives(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    normalized_targets: List[Dict[str, Any]],
) -> bool:
    if structured_goal.get("splice_isoform_objectives"):
        return False

    delta_by_isoform: Dict[str, str] = {}
    base_partner_by_isoform: Dict[str, str] = {}
    conflicting = False
    for target in normalized_targets:
        if not isinstance(target, dict):
            continue
        iso_label = str(target.get("isoform_label") or "").strip()
        base_isoform_label = str(target.get("base_isoform_label") or "").strip()
        desired_delta = str(target.get("desired_delta") or "").strip().lower()
        if not iso_label or desired_delta not in {"increase", "decrease"}:
            continue
        prior = delta_by_isoform.get(iso_label)
        if prior and prior != desired_delta:
            conflicting = True
            break
        delta_by_isoform[iso_label] = desired_delta
        if base_isoform_label and base_isoform_label != iso_label:
            existing_base = base_partner_by_isoform.get(iso_label)
            if existing_base and existing_base != base_isoform_label:
                conflicting = True
                break
            base_partner_by_isoform[iso_label] = base_isoform_label

    if conflicting or not delta_by_isoform:
        return False

    objectives: List[Dict[str, Any]] = []
    added_labels: Set[str] = set()
    for iso_label, desired_delta in delta_by_isoform.items():
        partner_label = base_partner_by_isoform.get(iso_label)
        modified_role = "context"
        original_direction = site_mapping._opposite_splice_direction(desired_delta)
        original_role = "context"
        objectives.append(
            {
                "isoform_label": iso_label,
                "desired_abundance": desired_delta,
                "role": modified_role,
                "rationale": "Modified transcript model derived from explicit splice-target coordinates on the selected transcript context.",
            }
        )
        added_labels.add(iso_label)
        if partner_label and partner_label not in added_labels and original_direction in {"increase", "decrease"}:
            objectives.append(
                {
                    "isoform_label": partner_label,
                    "desired_abundance": original_direction,
                    "role": original_role,
                    "rationale": "Original transcript retained as the comparison objective alongside the explicit-target-modified transcript.",
                }
            )
            added_labels.add(partner_label)
    structured_goal["splice_isoform_objectives"] = objectives
    final_payload["splice_isoform_objectives"] = deepcopy(objectives)
    if not str(structured_goal.get("isoform_scope_source") or "").strip():
        structured_goal["isoform_scope_source"] = "explicit_splice_target_multi_objective"
    return True


def _synthesize_explicit_site_direction_hints(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    normalized_targets: List[Dict[str, Any]],
) -> bool:
    hints = structured_goal.get("site_direction_hints")
    if isinstance(hints, list) and hints:
        return False

    synthesized: List[Dict[str, Any]] = []
    for target in normalized_targets:
        if not isinstance(target, dict):
            continue
        iso_label = str(target.get("isoform_label") or "").strip()
        base_isoform_label = str(target.get("base_isoform_label") or "").strip()
        desired_delta = str(target.get("desired_delta") or "").strip().lower()
        exon_label = target.get("exon_label")
        if (
            not iso_label
            or desired_delta not in {"increase", "decrease"}
            or not isinstance(exon_label, int)
            or (base_isoform_label and base_isoform_label == iso_label)
        ):
            continue
        synthesized.append(
            {
                "isoform_label": iso_label,
                "desired_delta": desired_delta,
                "exon_label": int(exon_label),
                "site_hint": f"Exon {int(exon_label)} splice junctions for {iso_label}",
                "notes": "Derived from explicit genomic splice-target coordinates after transcript mapping.",
            }
        )

    if not synthesized:
        return False

    structured_goal["site_direction_hints"] = synthesized
    final_payload["site_direction_hints"] = deepcopy(synthesized)
    return True


def _ensure_explicit_splice_target_context(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not structured_goal.get("explicit_splice_targets"):
        synthesized_targets = site_mapping._evaluation_targets_to_explicit_splice_targets(structured_goal)
        if synthesized_targets:
            structured_goal["explicit_splice_targets"] = synthesized_targets
            structured_goal["explicit_splice_targets_source"] = "evaluation_targets"
            structured_goal["focus_exons_only"] = True
            transcript_ids = sorted(
                {
                    str(target.get("transcript_id") or "").strip()
                    for target in synthesized_targets
                    if str(target.get("transcript_id") or "").strip()
                }
            )
            if len(transcript_ids) == 1 and not isinstance(structured_goal.get("transcript_lock"), dict):
                structured_goal["transcript_lock"] = {
                    "type": "transcript_id",
                    "value": transcript_ids[0],
                    "source": "evaluation_targets",
                }
        else:
            return {}

    if not isinstance(final_payload, dict):
        final_payload = {}

    _ensure_isoform_transcripts_for_explicit_targets(structured_goal)
    modified_summary = _materialize_modified_isoforms_for_explicit_targets(structured_goal, final_payload)
    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return {}

    normalized_targets = site_mapping._normalize_explicit_splice_targets(structured_goal, isoform_transcripts)
    if not normalized_targets:
        return {}

    _sync_normalized_explicit_splice_targets(structured_goal, normalized_targets)
    final_payload["isoform_transcripts"] = deepcopy(isoform_transcripts)

    synthesized_objectives = _synthesize_explicit_splice_objectives(
        structured_goal,
        final_payload,
        normalized_targets,
    )
    synthesized_hints = False
    if synthesized_objectives:
        synthesized_hints = _synthesize_explicit_site_direction_hints(
            structured_goal,
            final_payload,
            normalized_targets,
        )

    context_summary = {
        "status": "materialized",
        "target_count": len(normalized_targets),
        "isoform_labels": sorted(
            {
                str(target.get("isoform_label"))
                for target in normalized_targets
                if str(target.get("isoform_label") or "").strip()
            }
        ),
        "synthesized_objectives": synthesized_objectives,
        "synthesized_hints": synthesized_hints,
    }
    if modified_summary:
        context_summary.update(modified_summary)
    resolution_notes = final_payload.setdefault("isoform_resolution_notes", {})
    if isinstance(resolution_notes, dict):
        resolution_notes["explicit_splice_targets"] = context_summary
    return context_summary
