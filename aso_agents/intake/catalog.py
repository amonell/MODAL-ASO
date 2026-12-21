"""Prepare the local transcript catalog and reference sequences."""

import hashlib
import os
import re
from Bio.Seq import Seq
from copy import deepcopy
from pathlib import Path
from pyfaidx import Fasta
from typing import Any, Dict, List, Optional, Set

from . import services
from aso_agents.species_config import normalize_species
from aso_agents.transcript_chooser_agent import EnsemblServiceError


_ENSEMBL_GENE_RE = re.compile(r"^ENS[A-Z]*G\d+(?:\.\d+)?$", re.IGNORECASE)


def _looks_like_ensembl_gene_id(value: str) -> bool:
    return bool(_ENSEMBL_GENE_RE.match(value.strip()))


def _normalize_ensembl_gene_id(value: str) -> str:
    return value.strip().split(".", 1)[0]


def _strip_ensembl_version(value: Optional[str]) -> str:
    if not value:
        return ""
    return str(value).strip().split(".", 1)[0]


def _resolve_gene_id(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    *,
    allow_interactive: bool = True,
) -> Optional[str]:
    gene_symbol = structured_goal.get("gene_symbol")
    if not gene_symbol:
        return None
    species = normalize_species(structured_goal.get("species"))
    structured_goal["species"] = species

    def _first_cached_gene_id() -> Optional[str]:
        candidates: List[Any] = [
            structured_goal.get("gene_id"),
            final_payload.get("gene_id"),
        ]
        for resolution_payload in (
            structured_goal.get("gene_id_resolution"),
            final_payload.get("gene_id_resolution"),
        ):
            if isinstance(resolution_payload, dict):
                candidates.append(resolution_payload.get("gene_id"))
                candidates.append(resolution_payload.get("candidate_gene_id"))
        for value in candidates:
            if not isinstance(value, str) or not value.strip():
                continue
            normalized = _normalize_ensembl_gene_id(value)
            if _looks_like_ensembl_gene_id(normalized):
                return normalized
        return None

    def _cached_resolution_metadata() -> Dict[str, Any]:
        for resolution_payload in (
            structured_goal.get("gene_id_resolution"),
            final_payload.get("gene_id_resolution"),
        ):
            if isinstance(resolution_payload, dict):
                return deepcopy(resolution_payload)
        return {}

    existing_gene_id = _first_cached_gene_id()
    candidate_payload: Optional[Dict[str, Any]] = None
    candidate_gene_id: Optional[str] = None
    symbol_override = False
    resolution_method = None

    if isinstance(existing_gene_id, str) and existing_gene_id.strip():
        candidate_gene_id = _normalize_ensembl_gene_id(existing_gene_id)
        cached_resolution = _cached_resolution_metadata()
        candidate_payload = {
            "gene_id": candidate_gene_id,
            "display_name": cached_resolution.get("display_name")
            or cached_resolution.get("gene_symbol_resolved")
            or final_payload.get("gene_symbol")
            or structured_goal.get("gene_symbol"),
            "description": cached_resolution.get("description"),
        }
        resolution_method = "cached_gene_id"
    elif _looks_like_ensembl_gene_id(str(gene_symbol)):
        candidate_gene_id = _normalize_ensembl_gene_id(str(gene_symbol))
        candidate_payload = services.lookup_gene_by_id(candidate_gene_id)
        symbol_override = True
        resolution_method = "symbol_was_gene_id"
    else:
        candidate_payload = services.lookup_gene_id(str(gene_symbol), species=species)
        if not candidate_payload or candidate_payload.get("error") or not candidate_payload.get("gene_id"):
            from aso_agents.reference_decisions import resolve_gene_label
            candidate_payload = resolve_gene_label(str(gene_symbol), species, services.lookup_gene_id)
            symbol_override = bool(candidate_payload.get("gene_id"))
        candidate_gene_id = candidate_payload.get("gene_id") if isinstance(candidate_payload, dict) else None
        resolution_method = (
            candidate_payload.get("resolution_source")
            if isinstance(candidate_payload, dict) and candidate_payload.get("resolution_source")
            else "symbol_lookup"
        )

    if not candidate_payload or candidate_payload.get("error") or not candidate_gene_id:
        err = candidate_payload.get("error") if isinstance(candidate_payload, dict) else "unknown_error"
        print(f"[warn] Unable to resolve Ensembl gene ID for {gene_symbol!r}: {err}")
        return None

    def _display_gene(payload: Dict[str, Any]) -> None:
        display_name = payload.get("display_name") or payload.get("gene_symbol") or ""
        description = payload.get("description") or ""
        print(f"\nResolved gene '{gene_symbol}' -> Ensembl gene ID {candidate_gene_id}")
        if display_name:
            print(f"  Name: {display_name}")
        if description:
            print(f"  Description: {description}")

    selected_payload = candidate_payload
    selected_gene_id = candidate_gene_id
    user_override = False

    if allow_interactive:
        _display_gene(candidate_payload)
        while True:
            response = input("Use this gene ID? [Y/other/skip]: ").strip().lower()
            if not response or response in {"y", "yes"}:
                break
            if response in {"skip", "omit"}:
                print("[info] Skipping gene ID confirmation; continuing without a locked Ensembl gene ID.")
                return None
            if response in {"other", "list", "choose", "pick"}:
                response = input("Enter Ensembl gene ID (ENSG...): ").strip()
            if not response:
                continue
            candidate_id = _normalize_ensembl_gene_id(response)
            if not _looks_like_ensembl_gene_id(candidate_id):
                print("Please enter a valid Ensembl gene ID (e.g., ENSG...).")
                continue
            override_payload = services.lookup_gene_by_id(candidate_id)
            if override_payload.get("error"):
                print(f"Gene ID lookup failed: {override_payload.get('error')}")
                continue
            selected_gene_id = candidate_id
            selected_payload = override_payload
            symbol_override = True
            user_override = True
            break

    if symbol_override:
        resolved_symbol = selected_payload.get("display_name")
        if resolved_symbol and resolved_symbol != gene_symbol:
            structured_goal["gene_symbol"] = resolved_symbol

    structured_goal["gene_id"] = selected_gene_id
    final_payload["gene_id"] = selected_gene_id
    if user_override:
        resolution_method = "user_override"
    resolution_info = {
        "gene_symbol_input": gene_symbol,
        "gene_symbol_resolved": structured_goal.get("gene_symbol") or gene_symbol,
        "gene_id": selected_gene_id,
        "method": resolution_method,
        "symbol_override": symbol_override,
        "display_name": selected_payload.get("display_name") if isinstance(selected_payload, dict) else None,
        "description": selected_payload.get("description") if isinstance(selected_payload, dict) else None,
        "label_resolution": selected_payload.get("label_resolution"),
    }
    if candidate_gene_id and candidate_gene_id != selected_gene_id:
        resolution_info["candidate_gene_id"] = candidate_gene_id
    structured_goal["gene_id_resolution"] = resolution_info
    final_payload["gene_id_resolution"] = resolution_info
    return selected_gene_id


def _pick_canonical_transcript_id(
    gene_symbol: str,
    species: str,
    gene_id: Optional[str] = None,
) -> Optional[str]:
    try:
        listing = services.list_transcripts(symbol=gene_symbol, species=species, gene_id=gene_id)
    except EnsemblServiceError:
        raise
    except Exception:
        return None
    txs = listing.get("transcripts") if isinstance(listing, dict) else None
    if not txs:
        return None
    for tx in txs:
        if tx.get("is_canonical"):
            tid = tx.get("id")
            if tid:
                return tid
    # fallback: longest transcript
    best = None
    best_len = -1
    for tx in txs:
        tid = tx.get("id")
        try:
            tlen = int(tx.get("length", 0))
        except Exception:
            tlen = 0
        if tid and tlen > best_len:
            best = tid
            best_len = tlen
    return best


def _find_snapgene_isoform_label(
    structured_goal: Dict[str, Any],
    snapgene_path: str,
) -> Optional[str]:
    """Use an explicit file binding; filenames cannot choose an isoform."""
    if not snapgene_path:
        return None
    path = Path(snapgene_path).expanduser().resolve()
    labels = {
        objective["isoform_label"]
        for objective in structured_goal.get("splice_isoform_objectives") or []
        if isinstance(objective, dict) and objective.get("isoform_label")
        and any(isinstance(objective.get(key), str) and objective[key]
                and Path(objective[key]).expanduser().resolve() == path
                for key in ("snapgene_path", "artifact_ref_path"))
    }
    return next(iter(labels)) if len(labels) == 1 else None


def _build_snapgene_transcript_entry(annotation: Dict[str, Any], isoform_label: str) -> Optional[Dict[str, Any]]:
    from . import motifs as motif_rules
    exons = annotation.get("exons") or []
    if not exons:
        return None

    sorted_exons = sorted(exons, key=lambda exon: int(exon.get("order") or 0))
    utr_info = annotation.get("utr_features") or {}
    has_utrs = bool(utr_info.get("has_utrs"))
    utr5_entry = utr_info.get("utr5") if isinstance(utr_info, dict) else None
    utr3_entry = utr_info.get("utr3") if isinstance(utr_info, dict) else None
    utr5_order = utr5_entry.get("exon_order") if isinstance(utr5_entry, dict) else None
    utr3_order = utr3_entry.get("exon_order") if isinstance(utr3_entry, dict) else None
    preferred = annotation.get("preferred_context") or {}
    chrom = preferred.get("chrom")
    strand = preferred.get("strand")

    if not strand:
        for exon in sorted_exons:
            strand = exon.get("strand")
            if strand in {"+", "-"}:
                break
    if strand not in {"+", "-"}:
        strand = "+"

    if not chrom:
        for exon in sorted_exons:
            chrom = exon.get("chrom")
            if chrom:
                break
    chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom or "chr?")
    if not chrom_short:
        chrom_short = chrom or "?"
    if not chrom_norm:
        chrom_norm = chrom or "?"

    cdna_pos = 1
    exons_tx: List[Dict[str, Any]] = []
    sites: List[Dict[str, Any]] = []

    total_exons = len(sorted_exons)
    for idx, exon in enumerate(sorted_exons):
        start = exon.get("genomic_start")
        end = exon.get("genomic_end")
        if start is None or end is None:
            continue
        start = int(start)
        end = int(end)
        exon_index = int(exon.get("order") or len(exons_tx) + 1)
        exon_length = int(exon.get("length") or abs(end - start) + 1)
        exon_start_gen = min(start, end)
        exon_end_gen = max(start, end)

        contains_coding = bool(exon.get("contains_coding"))
        coding_start_gen = exon.get("coding_start_genomic")
        coding_end_gen = exon.get("coding_end_genomic")
        if contains_coding:
            try:
                coding_start_gen = int(coding_start_gen)
                coding_end_gen = int(coding_end_gen)
            except Exception:
                coding_start_gen = None
                coding_end_gen = None
                contains_coding = False
        if not contains_coding or coding_start_gen is None or coding_end_gen is None:
            coding_start_gen = None
            coding_end_gen = None
            contains_coding = False

        if strand == "-":
            acceptor = end
            donor = start
        else:
            acceptor = start
            donor = end

        cdna_start = cdna_pos
        cdna_end = cdna_pos + exon_length - 1

        coding_start_cdna: Optional[int]
        coding_end_cdna: Optional[int]
        if contains_coding and coding_start_gen is not None and coding_end_gen is not None:
            if strand == "+":
                coding_start_cdna = cdna_start + max(0, coding_start_gen - exon_start_gen)
                coding_end_cdna = cdna_start + max(0, coding_end_gen - exon_start_gen)
            else:
                coding_start_cdna = cdna_start + max(0, exon_end_gen - coding_start_gen)
                coding_end_cdna = cdna_start + max(0, exon_end_gen - coding_end_gen)
            coding_start_cdna = max(cdna_start, min(cdna_end, coding_start_cdna))
            coding_end_cdna = max(cdna_start, min(cdna_end, coding_end_cdna))
            if coding_start_cdna > coding_end_cdna:
                coding_start_cdna = coding_end_cdna = None
                contains_coding = False
        else:
            coding_start_cdna = None
            coding_end_cdna = None

        exons_tx.append(
            {
                "index": exon_index,
                "start": exon_start_gen,
                "end": exon_end_gen,
                "seq_region_name": chrom_short,
                "phase": None,
                "end_phase": None,
                "cdna_start": cdna_start,
                "cdna_end": cdna_end,
                "coding_start": coding_start_cdna,
                "coding_end": coding_end_cdna,
                "coding_start_genomic": coding_start_gen,
                "coding_end_genomic": coding_end_gen,
                "contains_coding": contains_coding,
            }
        )
        sites.append(
            {
                "exon_index": exon_index,
                "chrom": chrom_norm,
                "strand": strand,
                "acceptor": acceptor,
                "donor": donor,
                "acceptor_plan_ok": True,
                "donor_plan_ok": True,
                "coding": contains_coding,
                "utr5_adjacent": bool(utr5_order is not None and exon_index == utr5_order),
                "utr3_adjacent": bool(utr3_order is not None and exon_index == utr3_order),
            }
        )
        cdna_pos += exon_length

    if not exons_tx:
        return None

    terminal_info = {
        "has_utrs": has_utrs,
        "five_prime_exon_order": utr5_order,
        "three_prime_exon_order": utr3_order,
    }

    transcript_id = f"SNAPGENE::{Path(annotation.get('snapgene_path', isoform_label)).stem}"
    metadata = {
        "source": "snapgene",
        "snapgene_path": annotation.get("snapgene_path"),
        "input_file_sha256": annotation.get("input_file_sha256"),
        "sequence_sha256": annotation.get("sequence_sha256"),
        "declared_reference": annotation.get("declared_reference"),
        "bowtie_index": annotation.get("bowtie_index"),
        "warnings": annotation.get("warnings"),
    }

    return {
        "transcript_id": transcript_id,
        "metadata": metadata,
        "sites": sites,
        "exons_tx": exons_tx,
        "chrom": chrom_short,
        "strand": strand,
        "snapgene_terminal_info": terminal_info,
    }


def _collect_expected_chroms(structured_goal: Dict[str, Any]) -> List[str]:
    chroms: Set[str] = set()
    iso_transcripts = structured_goal.get("isoform_transcripts") or {}
    for entry in iso_transcripts.values():
        chrom = entry.get("chrom")
        if not chrom:
            chrom = entry.get("metadata", {}).get("seq_region_name") if isinstance(entry.get("metadata"), dict) else None
        if chrom:
            chroms.add(str(chrom))
            if not str(chrom).startswith("chr"):
                chroms.add(f"chr{chrom}")
    return list(chroms)


def _collect_expected_strand(structured_goal: Dict[str, Any]) -> Optional[str]:
    iso_transcripts = structured_goal.get("isoform_transcripts") or {}
    for entry in iso_transcripts.values():
        strand = entry.get("strand")
        if strand is None and isinstance(entry.get("metadata"), dict):
            strand = entry["metadata"].get("strand")
        if strand in ("+", 1):
            return "+"
        if strand in ("-", -1):
            return "-"
    return None


def _resolve_patient_reference_fasta(structured_goal: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(structured_goal, dict):
        return None
    patient_ref = structured_goal.get("patient_reference")
    if not isinstance(patient_ref, dict):
        return None
    fasta_path = patient_ref.get("fasta_path")
    if fasta_path and os.path.exists(str(fasta_path)):
        return str(fasta_path)
    return None


def _build_isoform_cdna_sequences(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    species: str,
    reference_fasta: Optional[str] = None,
) -> Dict[str, str]:
    """Stitch each transcript using its own reference-attested genome."""
    from aso_agents.transcript_reference import transcript_reference
    groups = {}
    sequences = {}
    for label, entry in isoform_transcripts.items():
        try:
            binding = transcript_reference(entry, species, reference_fasta, config_getter=services.get_species_config)
        except (OSError, ValueError) as exc:
            entry['sequence_resolution_error'] = str(exc)
            continue
        entry['reference_binding'] = binding
        key = (binding['species'], binding['genome_fasta'], binding['patient_reference_applied'])
        groups.setdefault(key, {})[label] = entry
    for (organism, fasta_path, custom), catalog in groups.items():
        sequences.update(_build_reference_isoform_cdna_sequences(
            catalog, organism, fasta_path, allow_reference_cdna_fallback=not custom))
    return sequences


def _build_reference_isoform_cdna_sequences(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    species: str,
    reference_fasta: str,
    *,
    allow_reference_cdna_fallback: bool = False,
) -> Dict[str, str]:
    """Assemble a group already bound to one genome, preserving provenance."""
    if not isoform_transcripts:
        return {}
    fasta_path = os.fspath(reference_fasta)
    try:
        fasta = Fasta(fasta_path)
    except Exception:
        # A provided/patient reference must never fall back to a wildtype sequence.
        if not allow_reference_cdna_fallback:
            for entry in isoform_transcripts.values():
                entry['sequence_resolution_error'] = 'provided_reference_genome_unavailable'
            return {}
        from aso_agents.transcript_sequence import reference_cdna
        sequences = {}
        for label, entry in isoform_transcripts.items():
            transcript_id = entry.get("transcript_id") or entry.get("id")
            exons = entry.get("exons_tx") or []
            if not transcript_id or not exons:
                continue
            try:
                expected_length = sum(abs(int(exon["end"]) - int(exon["start"])) + 1 for exon in exons)
                sequence, evidence = reference_cdna(transcript_id, expected_length)
                sequences[label] = sequence
                entry["sequence_evidence"] = evidence
            except Exception as exc:
                entry["sequence_resolution_error"] = str(exc)
        return sequences

    cdna_map: Dict[str, str] = {}
    def _strand_char(val: Any, default: str = "+") -> str:
        if isinstance(val, (int, float)):
            try:
                return "+" if int(val) >= 1 else "-"
            except Exception:
                return default
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return default
            if s in {"+", "+1", "plus", "1"}:
                return "+"
            if s in {"-", "-1", "minus"}:
                return "-"
            try:
                return "+" if int(s) >= 1 else "-"
            except Exception:
                if s.startswith("-"):
                    return "-"
                if s.startswith("+"):
                    return "+"
        return default

    for iso_label, entry in isoform_transcripts.items():
        chrom = entry.get("chrom") or entry.get("metadata", {}).get("seq_region_name")
        strand_val = entry.get("strand")
        if strand_val is None and isinstance(entry.get("metadata"), dict):
            strand_val = entry["metadata"].get("strand")
        strand_char = _strand_char(strand_val, "+")
        exons_tx = entry.get("exons_tx") or []
        if not chrom or not exons_tx:
            continue
        chrom_key = str(chrom).strip()
        chrom_candidates: List[str] = []
        if chrom_key:
            if chrom_key.lower().startswith("chr"):
                chrom_candidates = [chrom_key, chrom_key[3:]]
            else:
                chrom_candidates = [chrom_key, f"chr{chrom_key}"]
        chrom_candidates = [c for c in chrom_candidates if c]
        # Sort by exon index to preserve transcript order
        try:
            exons_sorted = sorted(
                exons_tx,
                key=lambda ex: int(ex.get("index") or 0),
            )
        except Exception:
            exons_sorted = exons_tx

        seq_parts: List[str] = []
        for ex in exons_sorted:
            try:
                start = int(ex.get("start"))
                end = int(ex.get("end"))
            except Exception:
                continue
            left = min(start, end)
            right = max(start, end)
            try:
                ex_seq = None
                for cname in chrom_candidates or [str(chrom)]:
                    try:
                        ex_seq = fasta.get_seq(str(cname), left, right).seq.upper()
                        chrom = cname
                        break
                    except Exception:
                        continue
                if ex_seq is None:
                    continue
            except Exception:
                continue
            if strand_char == "-":
                ex_seq = str(Seq(ex_seq).reverse_complement())
            seq_parts.append(ex_seq)
        if seq_parts:
            sequence = "".join(seq_parts)
            expected_length = sum(abs(int(exon["end"]) - int(exon["start"])) + 1 for exon in exons_sorted)
            if len(seq_parts) != len(exons_sorted) or len(sequence) != expected_length:
                entry["sequence_resolution_error"] = "incomplete_reference_exon_sequence"
                continue
            cdna_map[iso_label] = sequence
            metadata = entry.get("metadata") or {}
            entry["sequence_evidence"] = {
                **(entry.get('reference_binding') or {}),
                "method": "reference_genome_exon_assembly",
                "transcript_id": entry.get("transcript_id") or entry.get("id") or iso_label,
                "versioned_id": entry.get("versioned_id") or metadata.get("versioned_id"),
                "reference_source": entry.get("reference_source") or metadata.get("reference_source"),
                "reference_annotation": entry.get("reference_annotation") or metadata.get("reference_annotation"),
                "genome_fasta": fasta_path, "chrom": chrom, "strand": strand_char,
                "exons_tx": [{"start": int(exon["start"]), "end": int(exon["end"])} for exon in exons_sorted],
                "sequence_length": len(sequence),
                "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            }
    fasta.close()
    return cdna_map
