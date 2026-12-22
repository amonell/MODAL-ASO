"""Match declared targets and sites across requested species."""

import json
import math
import os
import re
import time
from Bio.Seq import Seq
from copy import deepcopy
from pathlib import Path
from pyfaidx import Fasta
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    catalog as reference_sequences, constraints as constraint_rules, construction as region_builder,
    motifs as motif_rules, region_rows as row_geometry, services, transcript_choice as reference_choice,
)
from .normalization import _coerce_positive_int
from aso_agents.goal_values import has_splice_objective_signal as _has_splice_objective_signal
from aso_agents.species_config import normalize_requested_species, normalize_species
from aso_agents.tile_table import write_tile_table
from aso_agents.transcript_chooser_agent import resolve_ortholog_gene
from aso_agents.transcript_metadata import resolved_transcript_metadata


def _map_cdna_range_to_genomic_segments(
    cdna_start: int,
    cdna_end: int,
    transcript_entry: Dict[str, Any],
) -> List[Tuple[str, int, int]]:
    if cdna_start > cdna_end:
        cdna_start, cdna_end = cdna_end, cdna_start
    exons_tx = region_builder._ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    if not exons_tx:
        return []
    chrom_raw = transcript_entry.get("chrom") or transcript_entry.get("metadata", {}).get("seq_region_name")
    if not chrom_raw and exons_tx:
        chrom_raw = exons_tx[0].get("seq_region_name")
    chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
    chrom = chrom_norm or chrom_short or chrom_raw
    if not chrom:
        return []
    strand_raw = transcript_entry.get("strand")
    strand_char = row_geometry._strand_char(strand_raw, "+")

    segments: List[Tuple[str, int, int]] = []
    for exon in sorted(exons_tx, key=lambda ex: int(ex.get("cdna_start") or 0)):
        try:
            ex_cdna_start = int(exon.get("cdna_start"))
            ex_cdna_end = int(exon.get("cdna_end"))
            ex_gen_start = int(exon.get("start"))
            ex_gen_end = int(exon.get("end"))
        except Exception:
            continue
        overlap_start = max(cdna_start, ex_cdna_start)
        overlap_end = min(cdna_end, ex_cdna_end)
        if overlap_start > overlap_end:
            continue
        overlap_len = overlap_end - overlap_start + 1
        gen_lo = min(ex_gen_start, ex_gen_end)
        gen_hi = max(ex_gen_start, ex_gen_end)
        if strand_char == "+":
            g_start = gen_lo + (overlap_start - ex_cdna_start)
            g_end = g_start + overlap_len - 1
        else:
            g_end = gen_hi - (overlap_start - ex_cdna_start)
            g_start = g_end - overlap_len + 1
        if g_start > g_end:
            g_start, g_end = g_end, g_start
        segments.append((str(chrom), int(g_start), int(g_end)))
    return segments


def _continuous_genomic_span_from_segments(
    segments: List[Tuple[str, int, int]],
) -> Optional[Tuple[Optional[str], int, int, int]]:
    if not segments:
        return None
    chroms = [str(chrom) for chrom, _, _ in segments if str(chrom).strip()]
    span_chrom = chroms[0] if chroms and len(set(chroms)) == 1 else None
    starts = [int(start) for _, start, _ in segments]
    ends = [int(end) for _, _, end in segments]
    if not starts or not ends:
        return None
    span_start = min(starts)
    span_end = max(ends)
    if span_end < span_start:
        span_start, span_end = span_end, span_start
    span_length = (span_end - span_start) + 1
    return span_chrom, span_start, span_end, span_length


def _avg_bigwig_over_segments(
    bw: Any,
    segments: List[Tuple[str, int, int]],
) -> Optional[float]:
    """Mean annotated bases across 1-based inclusive transcript-aligned blocks."""
    total = 0.0
    count = 0
    for chrom, start, end in segments:
        if end < start:
            continue
        start0 = max(0, int(start) - 1)
        end0 = int(end)
        values = None

        def _fetch(cname: str) -> Optional[List[Any]]:
            try:
                return bw.values(cname, start0, end0)
            except Exception:
                return None

        values = _fetch(chrom)
        if values is None:
            if chrom.startswith("chr"):
                values = _fetch(chrom[3:])
            else:
                values = _fetch(f"chr{chrom}")
        if not values:
            continue
        for val in values:
            if val is None:
                continue
            try:
                num = float(val)
            except Exception:
                continue
            if math.isnan(num):
                continue
            total += num
            count += 1
    if count == 0:
        return None
    return total / float(count)


def _annotate_gapmer_conservation(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        import pyBigWig  # type: ignore
    except Exception as exc:
        return {"error": f"pybigwig_not_available: {exc}"}

    species_key = normalize_species(structured_goal.get("species"))
    species_cfg = services.get_species_config(species_key)
    if str(getattr(species_cfg, "conservation_mode", "available") or "available") == "disabled":
        return {
            "status": "disabled",
            "reason": "species_conservation_tracks_unavailable",
            "species": species_key,
        }
    phast_path = os.fspath(species_cfg.phastcons_path)
    phylop_path = os.fspath(species_cfg.phylop_path)
    if not os.path.exists(phast_path) or not os.path.exists(phylop_path):
        return {"error": "bigwig_missing", "phastcons": phast_path, "phylop": phylop_path}

    entry = None
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        entry = isoform_transcripts.get(iso_label_primary)
    if entry is None:
        # fall back to first transcript or match by transcript_id
        id_map: Dict[str, Dict[str, Any]] = {}
        for label, payload in isoform_transcripts.items():
            tid = payload.get("transcript_id") or payload.get("id")
            if tid:
                id_map[str(tid)] = payload
        entry = isoform_transcripts.get(next(iter(isoform_transcripts.keys()), ""), None)

    if not isinstance(entry, dict):
        return {"error": "isoform_entry_missing"}

    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return {"error": "tiles_json_empty"}

    try:
        phast_bw = pyBigWig.open(phast_path)
        phylop_bw = pyBigWig.open(phylop_path)
    except Exception as exc:
        return {"error": f"bigwig_open_failed: {exc}"}

    updated = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            cdna_start = int(row.get("Start"))
            cdna_end = int(row.get("End"))
        except Exception:
            continue
        segments = _map_cdna_range_to_genomic_segments(cdna_start, cdna_end, entry)
        if not segments:
            continue
        phast_avg = _avg_bigwig_over_segments(phast_bw, segments)
        phylop_avg = _avg_bigwig_over_segments(phylop_bw, segments)
        if phast_avg is not None:
            row["Phastcon"] = round(phast_avg, 4)
        if phylop_avg is not None:
            row["PhyloP"] = round(phylop_avg, 4)
        updated += 1

    phast_bw.close()
    phylop_bw.close()

    if updated == 0:
        return {"error": "no_rows_annotated"}

    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    if "Phastcon" not in columns:
        columns["Phastcon"] = "number"
    if "PhyloP" not in columns:
        columns["PhyloP"] = "number"
    schema["columns"] = columns
    tiles["schema"] = schema

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {"annotated": updated, "phastcons": phast_path, "phylop": phylop_path}


def _cross_species_requested_species(structured_goal: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(structured_goal, dict):
        return []
    values: List[Any] = []
    raw_species = structured_goal.get("species")
    if isinstance(raw_species, list):
        values.extend(raw_species)
    elif raw_species not in (None, ""):
        values.append(raw_species)
    values.extend(item.get("species") for item in structured_goal.get("species_targets") or [] if isinstance(item, dict))
    constraints = structured_goal.get("constraints") if isinstance(structured_goal.get("constraints"), dict) else {}
    for source in (structured_goal, constraints):
        for field in (
            "cross_species_requirement",
            "cross_species_conservation",
            "cross_species_exact_match",
        ):
            cross = source.get(field)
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
                        values.extend(value)
                    elif value not in (None, ""):
                        values.append(value)
            elif isinstance(cross, list):
                values.extend(cross)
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
                    values.extend(value)
                elif value not in (None, ""):
                    values.append(value)
    normalized: List[str] = []
    for value in values:
        species_key = normalize_requested_species(value)
        if species_key and species_key not in normalized:
            normalized.append(species_key)
    return normalized


def _resolve_cross_species_cdna_sequences(
    gene_symbol: str,
    species_key: str,
    *,
    gene_id: Optional[str] = None,
    canonical_only: bool = True,
    max_transcripts: int = 12,
    reference_records: Optional[Dict[str, Any]] = None,
    transcript_records: Optional[Dict[str, Dict[str, Any]]] = None,
    transcript_ids: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], Optional[str]]:
    gene = str(gene_symbol or "").strip()
    if not gene:
        return {}, "gene_symbol_missing"
    try:
        listing = ({"transcripts": [{"id": tid} for tid in transcript_ids]} if transcript_ids else
                   services.list_transcripts(symbol=gene, species=species_key, gene_id=gene_id))
    except Exception as exc:
        return {}, f"list_transcripts_failed:{exc}"
    transcripts = listing.get("transcripts") if isinstance(listing, dict) else []
    if not isinstance(transcripts, list) or not transcripts:
        return {}, "no_transcripts_found"

    def _rank_transcript(entry: Dict[str, Any]) -> Tuple[int, int]:
        is_primary = bool(entry.get("is_mane_select") or entry.get("mane_select") or entry.get("is_canonical"))
        try:
            length = int(entry.get("length") or 0)
        except Exception:
            length = 0
        return (0 if is_primary else 1, -length)

    selected = sorted([entry for entry in transcripts if isinstance(entry, dict) and entry.get("id")], key=_rank_transcript)
    isoforms: Dict[str, Dict[str, Any]] = {}
    selected_entries = selected if transcript_ids else selected[:1] if canonical_only else selected[:max_transcripts]
    for entry in selected_entries:
        transcript_id = str(entry.get("id") or "").strip()
        if not transcript_id:
            continue
        try:
            structure = reference_choice._fetch_transcript_structure(transcript_id)
        except Exception as exc:
            if transcript_ids:
                return {}, f"explicit_transcript_structure_unavailable:{exc}"
            continue
        if transcript_ids:
            from aso_agents.species_targets import reference_identity_error
            error = reference_identity_error(structure, transcript_id, species_key, gene_id)
            if error:
                return {}, error
        exons_tx = structure.get("exons_tx") if isinstance(structure, dict) else None
        if not exons_tx:
            if transcript_ids:
                return {}, "explicit_transcript_exons_unavailable"
            continue
        isoforms[transcript_id] = {
            "transcript_id": transcript_id,
            "metadata": resolved_transcript_metadata(structure, entry),
            "exons_tx": exons_tx,
            "chrom": structure.get("seq_region_name"),
            "strand": "+" if int(structure.get("strand", 1) or 1) == 1 else "-",
        }
    if not isoforms:
        return {}, "transcript_structures_unavailable"
    cdna_map = reference_sequences._build_isoform_cdna_sequences(isoforms, species_key)
    if transcript_ids and set(cdna_map) != set(transcript_ids):
        return {}, "explicit_transcript_sequence_scope_incomplete"
    if reference_records is not None:
        reference_records.update({key: deepcopy(isoforms[key].get("sequence_evidence") or {}) for key in cdna_map})
    if transcript_records is not None:
        transcript_records.update({key: deepcopy(isoforms[key]) for key in cdna_map})
    if not cdna_map:
        return {}, "cdna_sequence_build_failed"
    return cdna_map, None


def _normalize_cross_species_ortholog_candidates(raw: Any) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return candidates
    seen: Set[str] = set()
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        gene_id = str(item.get("gene_id") or item.get("target_gene_id") or "").split(".", 1)[0].strip()
        if not gene_id or gene_id in seen:
            continue
        seen.add(gene_id)
        candidate = {
            "rank": item.get("rank") or idx,
            "species": item.get("species") or item.get("target_species"),
            "ensembl_species": item.get("ensembl_species"),
            "gene_id": gene_id,
            "gene_symbol": item.get("gene_symbol") or item.get("target_gene_symbol") or gene_id,
            "description": item.get("description"),
            "homology_type": item.get("homology_type"),
            "percent_identity": item.get("percent_identity"),
            "source_percent_identity": item.get("source_percent_identity"),
            "source_gene_id": item.get("source_gene_id"),
            "source_gene_symbol": item.get("source_gene_symbol"),
            "target_protein_id": item.get("target_protein_id"),
            "source_protein_id": item.get("source_protein_id"),
            "resolution_source": item.get("resolution_source") or "ensembl_homology",
        }
        candidates.append({key: value for key, value in candidate.items() if value not in (None, "", [])})
    return candidates


def _pending_cross_species_ortholog_confirmations_from_targets(
    targets: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    pending: List[Dict[str, Any]] = []
    for species_key, target in targets.items():
        if not isinstance(target, dict):
            continue
        if str(target.get("status") or "").strip().lower() != "ambiguous":
            continue
        candidates = _normalize_cross_species_ortholog_candidates(
            target.get("ortholog_candidates") or target.get("candidates")
        )
        pending.append(
            {
                "species": species_key,
                "source_gene_id": target.get("source_gene_id"),
                "source_gene_symbol": target.get("source_gene_symbol"),
                "selected_candidate": deepcopy(target.get("selected_candidate") or {}),
                "candidates": candidates,
                "ambiguity_reasons": [
                    str(item).strip()
                    for item in target.get("ambiguity_reasons") or []
                    if str(item).strip()
                ],
            }
        )
    return pending


def _resolve_cross_species_gene_targets(
    structured_goal: Dict[str, Any],
    species_keys: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Resolve species-specific target genes from structured cross-species scope."""
    from aso_agents.species_targets import explicit_targets, resolve_explicit_target
    existing = (
        structured_goal.get("cross_species_targets")
        if isinstance(structured_goal.get("cross_species_targets"), dict)
        else {}
    )
    if existing and not any(explicit_targets(structured_goal, key) for key in species_keys) and all(
        isinstance(existing.get(species_key), dict)
        and str((existing.get(species_key) or {}).get("status") or "").strip().lower()
        in {"resolved", "no_ortholog"}
        for species_key in species_keys
    ):
        return deepcopy(existing)
    raw_primary_species = structured_goal.get("species")
    if isinstance(raw_primary_species, list):
        raw_primary_species = next((item for item in raw_primary_species if item not in (None, "")), None)
    primary_species = normalize_species(raw_primary_species)
    primary_gene_id = str(structured_goal.get("gene_id") or "").split(".", 1)[0].strip()
    primary_symbol = str(structured_goal.get("gene_symbol") or "").strip()
    targets: Dict[str, Dict[str, Any]] = {}

    primary_explicit = resolve_explicit_target(
        structured_goal, primary_species, reference_choice._fetch_transcript_structure, services.lookup_gene_by_id)
    if primary_explicit and primary_explicit.get("status") == "resolved":
        if primary_gene_id and primary_gene_id != primary_explicit.get("gene_id"):
            primary_explicit.update(status="error", error="explicit_primary_transcript_gene_conflicts_with_goal_gene")
        else:
            primary_gene_id = primary_explicit["gene_id"]
            primary_symbol = primary_explicit.get("gene_symbol") or primary_symbol
    if not primary_gene_id and primary_symbol and primary_explicit is None:
        resolved_primary = services.lookup_gene_id(primary_symbol, primary_species)
        if not resolved_primary.get("error"):
            primary_gene_id = str(resolved_primary.get("gene_id") or "").split(".", 1)[0].strip()

    for species_key in species_keys:
        existing_target = existing.get(species_key) if isinstance(existing.get(species_key), dict) else {}
        existing_status = str(existing_target.get("status") or "").strip().lower()
        requested = explicit_targets(structured_goal, species_key)
        if requested:
            if species_key == primary_species and primary_explicit is not None:
                targets[species_key] = deepcopy(primary_explicit)
                continue
            if (existing_target.get("resolution_source") == "explicit_species_reference"
                    and existing_target.get("requested_references") == requested
                    and existing_status == "resolved"):
                targets[species_key] = deepcopy(existing_target)
            else:
                targets[species_key] = resolve_explicit_target(
                    structured_goal, species_key, reference_choice._fetch_transcript_structure, services.lookup_gene_by_id)
            continue

        if existing_status in {"resolved", "no_ortholog"} and (
            existing_target.get("user_confirmed")
            or existing_target.get("user_declined")
            or existing_target.get("resolution_source") == "user_clarification"
        ):
            targets[species_key] = deepcopy(existing_target)
            continue
        if species_key == primary_species:
            if not primary_gene_id:
                targets[species_key] = {
                    "status": "error",
                    "error": "primary_gene_id_unavailable",
                    "species": species_key,
                }
                continue
            metadata = services.lookup_gene_by_id(primary_gene_id)
            if metadata.get("error"):
                targets[species_key] = {
                    "status": "error",
                    "error": f"primary_gene_metadata_unavailable:{metadata.get('error')}",
                    "species": species_key,
                    "gene_id": primary_gene_id,
                }
                continue
            targets[species_key] = {
                "status": "resolved",
                "species": species_key,
                "gene_id": primary_gene_id,
                "gene_symbol": metadata.get("display_name") or primary_symbol,
                "resolution_source": "primary_goal_gene",
            }
            continue

        ortholog = resolve_ortholog_gene(primary_gene_id, species_key)
        status = str(ortholog.get("status") or "error").strip().lower()
        if status == "resolved":
            target_payload = {
                "status": "resolved",
                "species": species_key,
                "source_gene_id": ortholog.get("source_gene_id") or primary_gene_id,
                "source_gene_symbol": ortholog.get("source_gene_symbol") or primary_symbol,
                "gene_id": ortholog.get("target_gene_id"),
                "gene_symbol": ortholog.get("target_gene_symbol"),
                "homology_type": ortholog.get("homology_type"),
                "percent_identity": ortholog.get("percent_identity"),
                "source_percent_identity": ortholog.get("source_percent_identity"),
                "resolution_source": ortholog.get("resolution_source") or "ensembl_homology",
                "ortholog_candidates": _normalize_cross_species_ortholog_candidates(
                    ortholog.get("ortholog_candidates")
                ),
                "selected_candidate": deepcopy(ortholog.get("selected_candidate") or {}),
            }
            if ortholog.get("requires_clarification") or ortholog.get("ambiguous"):
                target_payload["status"] = "ambiguous"
                target_payload["ambiguity_reasons"] = [
                    str(item).strip()
                    for item in ortholog.get("ambiguity_reasons") or []
                    if str(item).strip()
                ]
                target_payload["requires_clarification"] = True
            targets[species_key] = {key: value for key, value in target_payload.items() if value not in (None, "", [])}
        elif status == "no_ortholog":
            targets[species_key] = {
                "status": "no_ortholog",
                "species": species_key,
                "resolution_source": ortholog.get("resolution_source") or "ensembl_homology",
            }
        else:
            # A homology-service outage need not prevent a request that names
            # the same gene in each requested species. Resolve the target gene
            # independently from that species' authoritative annotation. This
            # establishes gene identity for sequence comparison, but does not
            # claim that an unqueried homology relationship was verified.
            fallback = None
            error = str(ortholog.get("error") or "ortholog_resolution_failed")
            if primary_symbol and error.startswith("ortholog_lookup_failed:"):
                try:
                    candidate = services.lookup_gene_id(primary_symbol, species_key)
                    target_config = services.get_species_config(species_key)
                    assembly = str(candidate.get("assembly") or "").strip().lower()
                    accepted_assemblies = {
                        str(target_config.ensembl_assembly or "").lower(),
                        str(target_config.ucsc_build or "").lower(),
                    }
                    if (not candidate.get("error")
                            and str(candidate.get("display_name") or "").strip().casefold()
                            == primary_symbol.casefold()
                            and candidate.get("gene_id")
                            and str(candidate.get("ensembl_species") or "").strip().lower()
                            == target_config.ensembl_species.lower()
                            and assembly in accepted_assemblies):
                        fallback = {
                            "status": "resolved",
                            "species": species_key,
                            "source_gene_id": primary_gene_id,
                            "source_gene_symbol": primary_symbol,
                            "gene_id": candidate["gene_id"],
                            "gene_symbol": candidate["display_name"],
                            "assembly": candidate["assembly"],
                            "resolution_source": "independent_species_gene_annotation",
                            "gene_reference_source": candidate.get("resolution_source"),
                            "homology_status": "unverified_service_unavailable",
                            "homology_lookup_error": error,
                        }
                except Exception:
                    fallback = None
            targets[species_key] = fallback or {
                "status": "error",
                "species": species_key,
                "error": error,
            }
    pending = _pending_cross_species_ortholog_confirmations_from_targets(targets)
    if pending:
        structured_goal["pending_cross_species_ortholog_confirmations"] = deepcopy(pending)
    else:
        structured_goal.pop("pending_cross_species_ortholog_confirmations", None)
    return targets


def _exact_reference_placements(sequence: str, references: Dict[str, str], scope: str) -> List[Dict[str, Any]]:
    """Record all exact positions in the retrieved sequences, without inferring genomic loci."""
    placements: List[Dict[str, Any]] = []
    if not sequence:
        return placements
    for reference_id, reference_sequence in references.items():
        offset = reference_sequence.find(sequence)
        while offset >= 0:
            placements.append({
                "reference_id": reference_id,
                "start_1based": offset + 1,
                "end_1based": offset + len(sequence),
                "coordinate_scope": scope,
            })
            offset = reference_sequence.find(sequence, offset + 1)
    return placements


def _annotate_cdna_placement_genomic_context(
    placements: List[Dict[str, Any]],
    transcript_records: Dict[str, Dict[str, Any]],
    cdna_sequences: Dict[str, str],
) -> None:
    """Map an exact cDNA hit only through the exons of its searched reference."""
    for placement in placements:
        reference_id = placement.get("reference_id")
        entry = transcript_records.get(reference_id) or {}
        sequence = cdna_sequences.get(reference_id) or ""
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        exons = region_builder._ensure_cdna_positions(entry.get("exons_tx") or [])
        try:
            expected_length = sum(abs(int(exon["end"]) - int(exon["start"])) + 1 for exon in exons)
        except (KeyError, TypeError, ValueError):
            expected_length = 0
        if (not sequence or not exons or expected_length != len(sequence)
                or entry.get("strand") not in {"+", "-"}
                or not metadata.get("assembly_name")
                or (entry.get("sequence_evidence") or {}).get("method") != "reference_genome_exon_assembly"):
            placement["genomic_mapping_status"] = "reference_geometry_unavailable_or_inconsistent"
            continue
        start = int(placement["start_1based"])
        end = int(placement["end_1based"])
        segments = _map_cdna_range_to_genomic_segments(start, end, entry)
        if sum(segment_end - segment_start + 1 for _, segment_start, segment_end in segments) != end - start + 1:
            placement["genomic_mapping_status"] = "reference_geometry_unavailable_or_inconsistent"
            continue
        versioned_id = metadata.get("versioned_id") or entry.get("versioned_id")
        if not versioned_id and metadata.get("version") is not None:
            versioned_id = f"{str(reference_id).split('.', 1)[0]}.{metadata['version']}"
        placement.update({
            "genomic_mapping_status": "resolved_from_searched_transcript_exons",
            "transcript_versioned_id": versioned_id,
            "assembly": metadata.get("assembly_name"),
            "target_strand": entry.get("strand"),
            "exon_ordinals": [int(exon["index"]) for exon in exons
                               if exon.get("index") is not None
                               and max(start, int(exon["cdna_start"])) <= min(end, int(exon["cdna_end"]))],
            "genomic_segments_1based_inclusive": [
                {"chrom": chrom, "start": segment_start, "end": segment_end}
                for chrom, segment_start, segment_end in segments
            ],
            "reference_source": metadata.get("reference_source"),
            "sequence_source": (entry.get("sequence_evidence") or {}).get("method"),
        })


def _annotate_gapmer_cross_species_matches(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    from ..pipeline.orthologs import _cross_species_required
    required = _cross_species_required(None, structured_goal)
    species_keys = _cross_species_requested_species(structured_goal)
    if len(species_keys) <= 1:
        return None
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return {"error": "tiles_json_missing"}
    gene = str(structured_goal.get("gene_symbol") or "").strip()
    if not gene:
        return {"error": "gene_symbol_missing", "requested_species": species_keys}
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed:{exc}", "requested_species": species_keys}
    rows = tiles.get("rows") if isinstance(tiles, dict) and isinstance(tiles.get("rows"), list) else []
    if not rows:
        return {"error": "tiles_json_empty", "requested_species": species_keys}

    targets = _resolve_cross_species_gene_targets(structured_goal, species_keys)
    structured_goal["cross_species_targets"] = deepcopy(targets)
    cdna_by_species: Dict[str, Dict[str, str]] = {}
    transcript_records_by_species: Dict[str, Dict[str, Dict[str, Any]]] = {}
    errors: Dict[str, str] = {}
    verified_no_ortholog: List[str] = []
    ambiguous_ortholog: List[str] = []
    try:
        sequence_resolution_attempts = max(
            1,
            min(5, int(os.environ.get("ASO_CROSS_SPECIES_SEQUENCE_RETRIES", "3"))),
        )
    except Exception:
        sequence_resolution_attempts = 3
    for species_key in species_keys:
        target = targets.get(species_key) if isinstance(targets.get(species_key), dict) else {}
        status = str(target.get("status") or "error").strip().lower()
        if status == "no_ortholog":
            verified_no_ortholog.append(species_key)
            continue
        if status == "ambiguous":
            ambiguous_ortholog.append(species_key)
            errors[species_key] = "cross_species_ortholog_selection_required"
            continue
        if status != "resolved":
            errors[species_key] = str(target.get("error") or "target_gene_resolution_failed")
            continue
        target_symbol = str(target.get("gene_symbol") or gene).strip()
        target_gene_id = str(target.get("gene_id") or "").strip() or None
        cdna_map: Dict[str, str] = {}
        error: Optional[str] = None
        for attempt in range(1, sequence_resolution_attempts + 1):
            transcript_records: Dict[str, Dict[str, Any]] = {}
            cdna_map, error = _resolve_cross_species_cdna_sequences(
                target_symbol,
                species_key,
                gene_id=target_gene_id,
                canonical_only=True,
                transcript_records=transcript_records,
                **({"transcript_ids": target["transcript_ids"]} if target.get("transcript_ids") else {}),
            )
            if cdna_map and not error:
                transcript_records_by_species[species_key] = transcript_records
                break
            if attempt < sequence_resolution_attempts:
                time.sleep(min(2.0, 0.5 * attempt))
        if error:
            errors[species_key] = error
        if cdna_map:
            cdna_by_species[species_key] = {label: seq.upper() for label, seq in cdna_map.items() if seq}
            target["resolved_transcript_ids"] = list(cdna_map)
            target["transcript_scope"] = "explicit_reference" if target.get("transcript_ids") else "canonical_or_most_supported"
            if not target.get("transcript_ids"):
                target["canonical_transcript_id"] = next(iter(cdna_map), None)
    structured_goal["cross_species_targets"] = deepcopy(targets)
    if not cdna_by_species and errors:
        return {
            "error": "no_cross_species_cdna_sequences",
            "requested_species": species_keys,
            "species_errors": errors,
            "species_status": {key: (targets.get(key) or {}).get("status") for key in species_keys},
            "verified_no_ortholog_species": verified_no_ortholog,
            "ambiguous_ortholog_species": ambiguous_ortholog,
        }

    annotated = 0
    passing = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        sequence = re.sub(
            r"[^ACGT]",
            "",
            str(row.get("Sequence") or row.get("sequence") or row.get("seq") or "").upper().replace("U", "T"),
        )
        if not sequence:
            continue
        species_matches: Dict[str, List[str]] = {}
        species_placements: Dict[str, List[Dict[str, Any]]] = {}
        missing_species: List[str] = []
        unavailable_species = [species_key for species_key in species_keys if species_key in errors]
        for species_key in species_keys:
            if species_key in errors or species_key in verified_no_ortholog:
                continue
            cdna_map = cdna_by_species.get(species_key) or {}
            hits = [label for label, cdna in cdna_map.items() if sequence in cdna]
            if hits:
                species_matches[species_key] = hits[:12]
                species_placements[species_key] = _exact_reference_placements(
                    sequence, {label: cdna_map[label] for label in hits[:12]}, "transcript_cdna"
                )
                _annotate_cdna_placement_genomic_context(
                    species_placements[species_key],
                    transcript_records_by_species.get(species_key) or {},
                    cdna_map,
                )
            else:
                missing_species.append(species_key)
        row["cross_species_required"] = required
        row["cross_species_method"] = "target_cdna_exact_sequence_search"
        row["cross_species_matches"] = species_matches
        row["cross_species_match_placements"] = species_placements
        if unavailable_species:
            row["cross_species_pass"] = None
            row["cross_species_unavailable_reason"] = "target_evidence_unavailable_in:" + ",".join(unavailable_species)
            row.pop("cross_species_missing_reason", None)
        elif verified_no_ortholog:
            row["cross_species_pass"] = False
            row["cross_species_missing_reason"] = "verified_no_ortholog_in:" + ",".join(verified_no_ortholog)
            row.pop("cross_species_unavailable_reason", None)
        else:
            row["cross_species_pass"] = not missing_species and all(
                species_key in species_matches for species_key in species_keys
            )
            row.pop("cross_species_unavailable_reason", None)
        if missing_species and not unavailable_species and not verified_no_ortholog:
            row["cross_species_missing_reason"] = "missing_exact_target_sequence_in:" + ",".join(missing_species)
        elif not unavailable_species and not verified_no_ortholog:
            row.pop("cross_species_missing_reason", None)
        if row.get("cross_species_pass") is True:
            passing += 1
        annotated += 1

    schema = tiles.get("schema") if isinstance(tiles.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns.setdefault("cross_species_required", "boolean")
    columns.setdefault("cross_species_method", "string")
    columns.setdefault("cross_species_matches", "object")
    columns.setdefault("cross_species_match_placements", "object")
    columns.setdefault("cross_species_pass", "boolean")
    columns.setdefault("cross_species_missing_reason", "string")
    columns.setdefault("cross_species_unavailable_reason", "string")
    schema["columns"] = columns
    tiles["schema"] = schema
    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {
            "error": f"tiles_json_write_failed:{exc}",
            "requested_species": species_keys,
            "annotated": annotated,
        }
    return {
        "requested_species": species_keys,
        "annotated": annotated,
        "passing": passing,
        "species_with_cdna": sorted(cdna_by_species.keys()),
        "species_errors": errors,
        "species_status": {key: (targets.get(key) or {}).get("status") for key in species_keys},
        "verified_no_ortholog_species": verified_no_ortholog,
        "ambiguous_ortholog_species": ambiguous_ortholog,
        "target_transcripts": {
            key: (targets.get(key) or {}).get("canonical_transcript_id")
            for key in species_keys
            if (targets.get(key) or {}).get("canonical_transcript_id")
        },
        "method": "target_cdna_exact_sequence_search",
    }


def _requested_cross_species_exon_labels(structured_goal: Dict[str, Any]) -> List[int]:
    """Collect explicit exon labels that bound a cross-species splice search."""
    labels: List[int] = []
    seen: Set[int] = set()

    def _add(value: Any) -> None:
        for label in constraint_rules._normalize_exon_label_collection(value):
            if label not in seen:
                seen.add(label)
                labels.append(label)

    for source in (
        structured_goal,
        structured_goal.get("constraints"),
    ):
        if not isinstance(source, dict):
            continue
        for key in ("exon_label", "exon_labels", "target_exon", "target_exons"):
            _add(source.get(key))
    for collection_key in (
        "design_programs",
        "splice_isoform_objectives",
        "explicit_splice_targets",
        "splice_site_plan",
    ):
        collection = structured_goal.get(collection_key)
        if not isinstance(collection, list):
            continue
        for entry in collection:
            if not isinstance(entry, dict):
                continue
            for key in (
                "exon_label",
                "exon_labels",
                "target_exon",
                "target_exons",
                "exon_index",
            ):
                _add(entry.get(key))
            exon_indices = entry.get("exon_indices")
            if isinstance(exon_indices, dict):
                _add(list(exon_indices.values()))
    return labels


def _cross_species_steric_window_flank(structured_goal: Dict[str, Any]) -> int:
    flank_values: List[int] = []
    sources: List[Any] = [structured_goal.get("flanks")]
    programs = structured_goal.get("design_programs")
    if isinstance(programs, list):
        sources.extend(entry.get("flanks") for entry in programs if isinstance(entry, dict))
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in ("up", "down", "upstream", "downstream"):
            value = _coerce_positive_int(source.get(key))
            if value is not None:
                flank_values.append(value)
    return max(flank_values) if flank_values else 200


def _resolve_cross_species_steric_sequences(
    gene_symbol: str,
    species_key: str,
    *,
    structured_goal: Dict[str, Any],
    gene_id: Optional[str] = None,
    transcript_ids: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], Optional[str], Optional[str]]:
    """Resolve strand-oriented canonical gene or splice-window target sequences."""
    if transcript_ids and len(transcript_ids) > 1:
        combined = {}
        for tid in transcript_ids:
            sequences, error, method = _resolve_cross_species_steric_sequences(
                gene_symbol, species_key, structured_goal=structured_goal, gene_id=gene_id, transcript_ids=[tid])
            if error:
                return {}, error, None
            combined.update(sequences)
        return combined, None, method
    gene = str(gene_symbol or "").strip()
    if not gene:
        return {}, "gene_symbol_missing", None
    try:
        listing = ({"transcripts": [{"id": tid} for tid in transcript_ids]} if transcript_ids else
                   services.list_transcripts(symbol=gene, species=species_key, gene_id=gene_id))
    except Exception as exc:
        return {}, f"list_transcripts_failed:{exc}", None
    transcripts = listing.get("transcripts") if isinstance(listing, dict) else []
    if not isinstance(transcripts, list) or not transcripts:
        return {}, "no_transcripts_found", None

    def _rank_transcript(entry: Dict[str, Any]) -> Tuple[int, int]:
        is_primary = bool(entry.get("is_mane_select") or entry.get("mane_select") or entry.get("is_canonical"))
        try:
            length = int(entry.get("length") or 0)
        except Exception:
            length = 0
        return (0 if is_primary else 1, -length)

    selected = sorted(
        [entry for entry in transcripts if isinstance(entry, dict) and entry.get("id")],
        key=_rank_transcript,
    )
    if not selected:
        return {}, "canonical_transcript_unavailable", None
    transcript_id = str(selected[0].get("id") or "").strip()
    try:
        structure = reference_choice._fetch_transcript_structure(transcript_id)
    except Exception as exc:
        return {}, f"transcript_structure_unavailable:{exc}", transcript_id
    if transcript_ids:
        from aso_agents.species_targets import reference_identity_error
        error = reference_identity_error(structure, transcript_id, species_key, gene_id)
        if error:
            return {}, error, transcript_id
    exons = structure.get("exons_tx") if isinstance(structure, dict) else []
    if not isinstance(exons, list) or not exons:
        return {}, "transcript_exons_unavailable", transcript_id

    chrom = str(structure.get("seq_region_name") or "").strip()
    if not chrom:
        chrom = str(next((exon.get("seq_region_name") for exon in exons if isinstance(exon, dict) and exon.get("seq_region_name")), "")).strip()
    if not chrom:
        return {}, "transcript_chromosome_unavailable", transcript_id
    strand = row_geometry._strand_char(structure.get("strand"), "+")
    exon_labels = _requested_cross_species_exon_labels(structured_goal)
    splice_scoped = bool(exon_labels or _has_splice_objective_signal(structured_goal))
    flank = _cross_species_steric_window_flank(structured_goal)

    spans: List[Tuple[str, int, int]] = []
    if splice_scoped:
        requested = set(exon_labels)
        for exon in exons:
            if not isinstance(exon, dict):
                continue
            try:
                exon_index = int(exon.get("index"))
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            if requested and exon_index not in requested:
                continue
            spans.append((f"{transcript_id}:exon_{exon_index}_window", max(1, min(start, end) - flank), max(start, end) + flank))
        if requested and not spans:
            return {}, "requested_exon_not_found_in_canonical_transcript", transcript_id
    else:
        coordinates: List[int] = []
        for exon in exons:
            if not isinstance(exon, dict):
                continue
            try:
                coordinates.extend((int(exon.get("start")), int(exon.get("end"))))
            except Exception:
                continue
        if coordinates:
            spans.append((f"{transcript_id}:gene_locus", max(1, min(coordinates)), max(coordinates)))
    if not spans:
        return {}, "target_sequence_spans_unavailable", transcript_id

    from aso_agents.transcript_reference import transcript_reference
    try:
        binding = transcript_reference({"metadata": structure}, species_key)
    except ValueError as exc:
        return {}, str(exc), transcript_id
    fasta_path = Path(binding["genome_fasta"])
    if not fasta_path.exists():
        return {}, f"genome_reference_missing:{fasta_path}", transcript_id
    try:
        fasta = Fasta(os.fspath(fasta_path), rebuild=False)
    except Exception as exc:
        return {}, f"genome_reference_load_failed:{exc}", transcript_id
    chrom_candidates = [chrom, chrom[3:] if chrom.lower().startswith("chr") else f"chr{chrom}"]
    sequences: Dict[str, str] = {}
    for label, start, end in spans:
        raw_sequence: Optional[str] = None
        for chrom_name in dict.fromkeys(chrom_candidates):
            try:
                raw_sequence = str(fasta.get_seq(chrom_name, start, end).seq).upper()
                break
            except Exception:
                continue
        if not raw_sequence:
            continue
        if strand == "-":
            raw_sequence = str(Seq(raw_sequence).reverse_complement())
        sequences[label] = raw_sequence
    if not sequences:
        return {}, "target_sequence_fetch_failed", transcript_id
    method = "target_splice_window_exact_sequence_search" if splice_scoped else "target_gene_locus_exact_sequence_search"
    return sequences, None, method


def _annotate_steric_cross_species_matches(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Annotate steric/splice candidates with exact matches in every target species."""
    from ..pipeline.orthologs import _cross_species_required
    required = _cross_species_required(None, structured_goal)
    species_keys = _cross_species_requested_species(structured_goal)
    if len(species_keys) <= 1:
        return None
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return {"error": "tiles_json_missing", "requested_species": species_keys}
    gene = str(structured_goal.get("gene_symbol") or "").strip()
    if not gene:
        return {"error": "gene_symbol_missing", "requested_species": species_keys}
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed:{exc}", "requested_species": species_keys}
    rows = tiles.get("rows") if isinstance(tiles, dict) and isinstance(tiles.get("rows"), list) else []

    targets = _resolve_cross_species_gene_targets(structured_goal, species_keys)
    sequences_by_species: Dict[str, Dict[str, str]] = {}
    errors: Dict[str, str] = {}
    methods: Set[str] = set()
    verified_no_ortholog: List[str] = []
    ambiguous_ortholog: List[str] = []
    for species_key in species_keys:
        target = targets.get(species_key) if isinstance(targets.get(species_key), dict) else {}
        status = str(target.get("status") or "error").strip().lower()
        if status == "no_ortholog":
            verified_no_ortholog.append(species_key)
            continue
        if status == "ambiguous":
            ambiguous_ortholog.append(species_key)
            errors[species_key] = "cross_species_ortholog_selection_required"
            continue
        if status != "resolved":
            errors[species_key] = str(target.get("error") or "target_gene_resolution_failed")
            continue
        target_sequences, error, method = _resolve_cross_species_steric_sequences(
            str(target.get("gene_symbol") or gene),
            species_key,
            structured_goal=structured_goal,
            gene_id=str(target.get("gene_id") or "").strip() or None,
            **({"transcript_ids": target["transcript_ids"]} if target.get("transcript_ids") else {}),
        )
        if error:
            errors[species_key] = error
        if target_sequences:
            sequences_by_species[species_key] = target_sequences
            target["resolved_transcript_ids"] = list(dict.fromkeys(label.split(":", 1)[0] for label in target_sequences))
            target["transcript_scope"] = "explicit_reference" if target.get("transcript_ids") else "canonical_or_most_supported"
            if not target.get("transcript_ids"):
                target["canonical_transcript_id"] = next(iter(target_sequences)).split(":", 1)[0]
        if method:
            methods.add(method)
    structured_goal["cross_species_targets"] = deepcopy(targets)

    method = sorted(methods)[0] if len(methods) == 1 else "target_genomic_context_exact_sequence_search"
    annotated = 0
    passing = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        sequence = re.sub(
            r"[^ACGT]",
            "",
            str(row.get("Sequence") or row.get("sequence") or row.get("seq") or "").upper().replace("U", "T"),
        )
        if not sequence:
            continue
        species_matches: Dict[str, List[str]] = {}
        species_placements: Dict[str, List[Dict[str, Any]]] = {}
        missing_species: List[str] = []
        unavailable_species = [species_key for species_key in species_keys if species_key in errors]
        for species_key in species_keys:
            if species_key in errors or species_key in verified_no_ortholog:
                continue
            hits = [
                label
                for label, target_sequence in (sequences_by_species.get(species_key) or {}).items()
                if sequence in target_sequence
            ]
            if hits:
                species_matches[species_key] = hits[:12]
                species_placements[species_key] = _exact_reference_placements(
                    sequence,
                    {label: (sequences_by_species.get(species_key) or {})[label] for label in hits[:12]},
                    "searched_steric_reference_sequence",
                )
            else:
                missing_species.append(species_key)
        row["cross_species_required"] = required
        row["cross_species_method"] = method
        row["cross_species_matches"] = species_matches
        row["cross_species_match_placements"] = species_placements
        if unavailable_species:
            row["cross_species_pass"] = None
            row["cross_species_unavailable_reason"] = "target_evidence_unavailable_in:" + ",".join(unavailable_species)
            row.pop("cross_species_missing_reason", None)
        elif verified_no_ortholog:
            row["cross_species_pass"] = False
            row["cross_species_missing_reason"] = "verified_no_ortholog_in:" + ",".join(verified_no_ortholog)
            row.pop("cross_species_unavailable_reason", None)
        else:
            row["cross_species_pass"] = not missing_species and all(
                species_key in species_matches for species_key in species_keys
            )
            row.pop("cross_species_unavailable_reason", None)
            if missing_species:
                row["cross_species_missing_reason"] = "missing_exact_target_sequence_in:" + ",".join(missing_species)
            else:
                row.pop("cross_species_missing_reason", None)
        if row.get("cross_species_pass") is True:
            passing += 1
        annotated += 1

    schema = tiles.get("schema") if isinstance(tiles.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns.update(
        {
            "cross_species_required": "boolean",
            "cross_species_method": "string",
            "cross_species_matches": "object",
            "cross_species_match_placements": "object",
            "cross_species_pass": "boolean",
            "cross_species_missing_reason": "string",
            "cross_species_unavailable_reason": "string",
        }
    )
    schema["columns"] = columns
    tiles["schema"] = schema
    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed:{exc}", "requested_species": species_keys}
    return {
        "requested_species": species_keys,
        "annotated": annotated,
        "passing": passing,
        "species_with_target_sequence": sorted(sequences_by_species),
        "species_errors": errors,
        "species_status": {key: (targets.get(key) or {}).get("status") for key in species_keys},
        "verified_no_ortholog_species": verified_no_ortholog,
        "ambiguous_ortholog_species": ambiguous_ortholog,
        "target_transcripts": {
            key: (targets.get(key) or {}).get("canonical_transcript_id")
            for key in species_keys
            if (targets.get(key) or {}).get("canonical_transcript_id")
        },
        "method": method,
    }


def _annotate_gapmer_genomic_coords(
    tiles_json_path: str,
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return {"error": "isoform_transcripts_missing"}

    entry = None
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        entry = isoform_transcripts.get(iso_label_primary)
    if entry is None:
        id_map: Dict[str, Dict[str, Any]] = {}
        for label, payload in isoform_transcripts.items():
            tid = payload.get("transcript_id") or payload.get("id")
            if tid:
                id_map[str(tid)] = payload
        entry = isoform_transcripts.get(next(iter(isoform_transcripts.keys()), ""), None)
    if not isinstance(entry, dict):
        return {"error": "isoform_entry_missing"}

    exons_tx = region_builder._ensure_cdna_positions(entry.get("exons_tx") or [])
    if not exons_tx:
        return {"error": "exons_tx_missing"}

    chrom_raw = entry.get("chrom") or entry.get("metadata", {}).get("seq_region_name")
    if not chrom_raw and exons_tx:
        chrom_raw = exons_tx[0].get("seq_region_name")
    chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
    chrom_default = chrom_norm or chrom_short or chrom_raw
    strand_char = row_geometry._strand_char(entry.get("strand"), "+")

    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return {"error": "tiles_json_empty"}

    try:
        exons_sorted = sorted(exons_tx, key=lambda ex: int(ex.get("cdna_start") or 0))
    except Exception:
        exons_sorted = list(exons_tx)

    def _segments_for_range(cdna_start: int, cdna_end: int) -> List[Tuple[str, int, int]]:
        if cdna_start > cdna_end:
            cdna_start, cdna_end = cdna_end, cdna_start
        segments: List[Tuple[str, int, int]] = []
        for exon in exons_sorted:
            if not isinstance(exon, dict):
                continue
            try:
                ex_cdna_start = int(exon.get("cdna_start"))
                ex_cdna_end = int(exon.get("cdna_end"))
                ex_gen_start = int(exon.get("start"))
                ex_gen_end = int(exon.get("end"))
            except Exception:
                continue
            overlap_start = max(cdna_start, ex_cdna_start)
            overlap_end = min(cdna_end, ex_cdna_end)
            if overlap_start > overlap_end:
                continue
            overlap_len = overlap_end - overlap_start + 1
            gen_lo = min(ex_gen_start, ex_gen_end)
            gen_hi = max(ex_gen_start, ex_gen_end)
            if strand_char == "+":
                g_start = gen_lo + (overlap_start - ex_cdna_start)
                g_end = g_start + overlap_len - 1
            else:
                g_end = gen_hi - (overlap_start - ex_cdna_start)
                g_start = g_end - overlap_len + 1
            if g_start > g_end:
                g_start, g_end = g_end, g_start
            exon_chrom_raw = exon.get("seq_region_name") or chrom_default
            exon_chrom_short, exon_chrom_norm = motif_rules._normalize_chromosome_label(exon_chrom_raw)
            exon_chrom = exon_chrom_norm or exon_chrom_short or exon_chrom_raw or chrom_default
            if exon_chrom:
                segments.append((str(exon_chrom), int(g_start), int(g_end)))
        return segments

    updated = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            cdna_start = int(row.get("Start") or row.get("start"))
            cdna_end = int(row.get("End") or row.get("end"))
        except Exception:
            continue
        segments = _segments_for_range(cdna_start, cdna_end)
        if not segments:
            continue
        row["Genomic_chrom"] = segments[0][0]
        row["Genomic_start"] = segments[0][1]
        row["Genomic_end"] = segments[0][2]
        row["Genomic_strand"] = strand_char
        if len(segments) > 1:
            row["Genomic_chrom_2"] = segments[1][0]
            row["Genomic_start_2"] = segments[1][1]
            row["Genomic_end_2"] = segments[1][2]
        else:
            row["Genomic_chrom_2"] = None
            row["Genomic_start_2"] = None
            row["Genomic_end_2"] = None
        row["Genomic_segments"] = json.dumps(
            [{"chrom": c, "start": s, "end": e} for c, s, e in segments],
            ensure_ascii=True,
        )
        span = _continuous_genomic_span_from_segments(segments)
        if span is not None:
            span_chrom, span_start, span_end, span_length = span
            row["Genomic_span_chrom"] = span_chrom
            row["Genomic_span_start"] = span_start
            row["Genomic_span_end"] = span_end
            row["Genomic_span_length"] = span_length
        else:
            row["Genomic_span_chrom"] = None
            row["Genomic_span_start"] = None
            row["Genomic_span_end"] = None
            row["Genomic_span_length"] = None
        updated += 1

    if updated == 0:
        return {"error": "no_rows_annotated"}

    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    columns.setdefault("Genomic_chrom", "string")
    columns.setdefault("Genomic_start", "integer")
    columns.setdefault("Genomic_end", "integer")
    columns.setdefault("Genomic_strand", "string")
    columns.setdefault("Genomic_chrom_2", "string")
    columns.setdefault("Genomic_start_2", "integer")
    columns.setdefault("Genomic_end_2", "integer")
    columns.setdefault("Genomic_segments", "string")
    columns.setdefault("Genomic_span_chrom", "string")
    columns.setdefault("Genomic_span_start", "integer")
    columns.setdefault("Genomic_span_end", "integer")
    columns.setdefault("Genomic_span_length", "integer")
    schema["columns"] = columns
    tiles["schema"] = schema

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {"annotated": updated}


def _strip_cdna_location_columns(tiles_json_path: str) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_load_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list) or not rows:
        return {"error": "tiles_json_empty"}

    removed = 0
    keys_to_drop = {"Chrom", "Start", "End", "Strand", "chrom", "start", "end", "strand"}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in list(row.keys()):
            if key in keys_to_drop:
                row.pop(key, None)
                removed += 1

    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    for key in list(columns.keys()):
        if key in keys_to_drop:
            columns.pop(key, None)
    schema["columns"] = columns
    tiles["schema"] = schema
    tiles["rows"] = rows

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {"removed": removed}
