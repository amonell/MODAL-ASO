"""Resolve declared variant coordinates and allele orientation."""

from Bio.Seq import Seq
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

from . import (
    constraints as constraint_rules, motifs as motif_rules, programs as program_rules, services,
    strategy as strategy_rules,
)
from .normalization import _coerce_positive_int
from aso_agents.species_config import normalize_species
from aso_agents.transcript_chooser_agent import EnsemblServiceError


def _hgvs_coordinate_kind(notation: Any) -> str:
    _accession, separator, expression = str(notation or "").strip().partition(":")
    if not separator:
        return ""
    coordinate = expression.strip().lower()
    if coordinate.startswith(("c.", "n.", "r.")):
        return "cdna"
    if coordinate.startswith(("g.", "m.")):
        return "genomic"
    if coordinate.startswith("p."):
        return "protein"
    return ""


def _hgvs_coordinate_expression(notation: Any) -> str:
    """Return a bare typed HGVS coordinate without pattern matching."""
    text = str(notation or "").strip()
    if not text:
        return ""
    candidates: List[str] = []
    _prefix, separator, suffix = text.rpartition(":")
    if separator:
        candidates.append(suffix)
    candidates.extend(reversed(text.split()))
    for candidate in candidates:
        coordinate = candidate.strip().strip("()[]{};,")
        if coordinate.lower().startswith(("c.", "n.", "r.", "p.", "g.", "m.")):
            return coordinate
    return ""


def _source_backed_hgvs_query(
    structured_goal: Dict[str, Any],
    patient_variant: Dict[str, Any],
    *,
    species_name: str,
) -> Tuple[str, Dict[str, Any]]:
    """Qualify a bare or gene-qualified HGVS coordinate from source evidence."""
    notation = str(patient_variant.get("notation") or "").strip()
    coordinate = _hgvs_coordinate_expression(notation)
    if not coordinate:
        return notation, {}

    prefix, separator, _suffix = notation.rpartition(":")
    gene_symbol = str(
        patient_variant.get("gene_symbol")
        or structured_goal.get("gene_symbol")
        or ""
    ).strip()
    prefix_is_gene = bool(
        separator
        and gene_symbol
        and prefix.strip().casefold() == gene_symbol.casefold()
    )
    if separator and prefix.strip() and not prefix_is_gene:
        from aso_agents.transcript_mentions import gene_labeled_coordinate
        labeled = gene_labeled_coordinate(structured_goal, patient_variant)
        if labeled is not None:
            return labeled
        return notation, {}

    coordinate_kind = _hgvs_coordinate_kind(f"reference:{coordinate}")
    if coordinate_kind not in {"cdna", "protein"}:
        return "", {
            "status": "unresolved",
            "reason": "patient_variant_hgvs_requires_reference_accession",
        }

    reference = str(
        patient_variant.get("reference_accession")
        or patient_variant.get("transcript_id")
        or ""
    ).strip()
    if not reference:
        lock = structured_goal.get("transcript_lock")
        if isinstance(lock, dict) and str(lock.get("kind") or "").strip() in {
            "explicit_id",
            "reference_accession",
        }:
            reference = str(lock.get("value") or "").strip()
    if reference:
        return f"{reference}:{coordinate}", {
            "status": "resolved",
            "method": "explicit_reference_accession",
            "reference": reference,
        }

    gene_id = str(structured_goal.get("gene_id") or "").strip()
    if gene_id:
        lookup_url = (
            f"https://rest.ensembl.org/lookup/id/{quote(gene_id, safe='_-')}"
            "?expand=1"
        )
    elif gene_symbol:
        lookup_url = (
            "https://rest.ensembl.org/lookup/symbol/"
            f"{quote(species_name, safe='_')}/{quote(gene_symbol, safe='_-')}"
            "?expand=1"
        )
    else:
        return "", {
            "status": "unresolved",
            "reason": "patient_variant_hgvs_gene_identity_missing",
        }
    lookup = constraint_rules._ensembl_variant_json(lookup_url)
    canonical_transcript = (
        str(lookup.get("canonical_transcript") or "").strip().split(".", 1)[0]
        if isinstance(lookup, dict)
        else ""
    )
    if not canonical_transcript:
        return "", {
            "status": "unresolved",
            "reason": "patient_variant_canonical_transcript_unresolved",
            "source_url": lookup_url,
        }
    return f"{canonical_transcript}:{coordinate}", {
        "status": "resolved",
        "method": "ensembl_canonical_transcript",
        "reference": canonical_transcript,
        "source_url": lookup_url,
    }


def _normalize_patient_variant_allele_orientation(patient_variant: Dict[str, Any]) -> str:
    notation_kind = _hgvs_coordinate_kind(patient_variant.get("notation"))
    declared_kind = str(patient_variant.get("kind") or "unknown").strip().lower()
    kind = notation_kind or declared_kind
    if notation_kind:
        patient_variant["kind"] = notation_kind
    if kind not in {"cdna", "genomic"}:
        return kind

    orientation = "genomic" if kind == "genomic" else "transcript"
    patient_variant["allele_orientation"] = orientation
    ref = str(patient_variant.get("ref") or "").strip().upper()
    alt = str(patient_variant.get("alt") or "").strip().upper()
    if kind == "genomic":
        patient_variant["genomic_ref"] = ref
        patient_variant["genomic_alt"] = alt
        return kind

    evidence_by_transcript = patient_variant.get("transcript_consequences")
    evidence_by_transcript = (
        evidence_by_transcript if isinstance(evidence_by_transcript, dict) else {}
    )
    resolved_transcript_id = str(
        patient_variant.get("resolved_transcript_id")
        or patient_variant.get("transcript_id")
        or ""
    ).strip().split(".", 1)[0]
    evidence = evidence_by_transcript.get(resolved_transcript_id)
    if not isinstance(evidence, dict) and len(evidence_by_transcript) == 1:
        evidence = next(iter(evidence_by_transcript.values()))
    strand_value = evidence.get("strand") if isinstance(evidence, dict) else None
    if str(strand_value).strip() in {"-", "-1"}:
        patient_variant["genomic_ref"] = str(Seq(ref).complement()) if ref else ""
        patient_variant["genomic_alt"] = str(Seq(alt).complement()) if alt else ""
    elif strand_value not in (None, ""):
        patient_variant["genomic_ref"] = ref
        patient_variant["genomic_alt"] = alt
    return kind


def _matching_refseq_transcript_from_vep(
    accession: str,
    transcript_ids: List[str],
) -> Optional[Dict[str, Any]]:
    accession_text = str(accession or "").strip()
    if not accession_text:
        return None
    from aso_agents.transcript_mentions import matches_refseq_record
    for transcript_id in transcript_ids:
        tx = str(transcript_id or "").strip().split(".", 1)[0]
        if not tx:
            continue
        url = (
            f"https://rest.ensembl.org/xrefs/id/{quote(tx, safe='_-')}"
            "?external_db=RefSeq_mRNA"
        )
        rows = constraint_rules._ensembl_variant_json(url)
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            if not matches_refseq_record(accession_text, row):
                continue
            return {
                "transcript_id": tx,
                "reference_accession": accession_text,
                "method": "ensembl_vep_refseq_xref",
                "confidence": "high",
                "source_url": url,
                "xref": deepcopy(row),
            }
    return None


def _resolve_patient_variant_context(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve one typed sequence-context variant to genomic/transcript evidence."""
    if not isinstance(structured_goal, dict):
        return {}
    patient_variant = structured_goal.get("patient_variant")
    if not isinstance(patient_variant, dict):
        return {}
    _normalize_patient_variant_allele_orientation(patient_variant)
    existing = patient_variant.get("resolution")
    if isinstance(existing, dict) and existing.get("status") == "resolved":
        if isinstance(final_payload, dict):
            final_payload["patient_variant"] = deepcopy(patient_variant)
        return deepcopy(existing)

    species_key = normalize_species(structured_goal.get("species") or "human")
    species_cfg = services.get_species_config(species_key)
    species_name = str(species_cfg.ensembl_species)
    notation = str(patient_variant.get("notation") or "").strip()
    kind = _normalize_patient_variant_allele_orientation(patient_variant)
    chrom = str(patient_variant.get("chr") or "").strip()
    position = _coerce_positive_int(patient_variant.get("pos"))
    ref = str(patient_variant.get("ref") or "").strip().upper()
    alt = str(patient_variant.get("alt") or patient_variant.get("target_allele") or "").strip().upper()

    hgvs_query_resolution: Dict[str, Any] = {}
    if kind == "genomic" and chrom and position is not None and alt:
        chrom_short, _chrom_pref = motif_rules._normalize_chromosome_label(chrom)
        region_chrom = chrom_short or chrom
        region = f"{region_chrom}:{position}-{position}:1"
        url = (
            f"https://rest.ensembl.org/vep/{quote(species_name, safe='_')}/region/"
            f"{quote(region, safe=':-_')}/{quote(alt, safe='')}"
        )
    elif notation:
        hgvs_query, hgvs_query_resolution = _source_backed_hgvs_query(
            structured_goal,
            patient_variant,
            species_name=species_name,
        )
        if not hgvs_query:
            return {
                "status": "unresolved",
                "reason": str(
                    hgvs_query_resolution.get("reason")
                    or "patient_variant_hgvs_reference_unresolved"
                ),
                "hgvs_query_resolution": hgvs_query_resolution,
            }
        url = (
            f"https://rest.ensembl.org/vep/{quote(species_name, safe='_')}/hgvs/"
            f"{quote(hgvs_query, safe=':._-')}"
        )
    else:
        return {"status": "unresolved", "reason": "patient_variant_identity_incomplete"}

    try:
        response = constraint_rules._ensembl_variant_json(url)
    except EnsemblServiceError as exc:
        status_code = getattr(exc, "status_code", None)
        if (
            isinstance(status_code, int)
            and 400 <= status_code < 500
            and status_code != 429
        ):
            return {
                "status": "unresolved",
                "reason": "patient_variant_not_resolved_by_ensembl_vep",
                "source_url": url,
            }
        raise
    records = response if isinstance(response, list) else []
    record = records[0] if records and isinstance(records[0], dict) else None
    if not isinstance(record, dict):
        return {
            "status": "unresolved",
            "reason": "patient_variant_not_resolved_by_ensembl_vep",
            "source_url": url,
        }

    resolved_ref, resolved_alt = constraint_rules._variant_alleles_from_string(record.get("allele_string"))
    if ref and resolved_ref and ref != resolved_ref:
        return {
            "status": "conflict",
            "reason": "patient_variant_reference_allele_conflicts_with_ensembl",
            "expected_ref": ref,
            "resolved_ref": resolved_ref,
            "source_url": url,
        }
    if alt and resolved_alt and alt != resolved_alt:
        return {
            "status": "conflict",
            "reason": "patient_variant_target_allele_conflicts_with_ensembl",
            "expected_alt": alt,
            "resolved_alt": resolved_alt,
            "source_url": url,
        }
    ref = ref or str(resolved_ref or "").upper()
    alt = alt or str(resolved_alt or "").upper()

    consequences = [
        item
        for item in (record.get("transcript_consequences") or [])
        if isinstance(item, dict)
    ]
    requested_gene = str(
        patient_variant.get("gene_symbol") or structured_goal.get("gene_symbol") or ""
    ).strip()
    gene_consequences = [
        item
        for item in consequences
        if not requested_gene
        or str(item.get("gene_symbol") or "").strip().upper() == requested_gene.upper()
    ]
    protein_coding = [
        item
        for item in gene_consequences
        if str(item.get("biotype") or "").strip().lower() == "protein_coding"
    ]
    if protein_coding:
        gene_consequences = protein_coding

    gene_pairs = {
        (
            str(item.get("gene_id") or "").strip(),
            str(item.get("gene_symbol") or "").strip(),
        )
        for item in gene_consequences
        if str(item.get("gene_id") or "").strip()
        and str(item.get("gene_symbol") or "").strip()
    }
    if len(gene_pairs) != 1:
        return {
            "status": "unresolved",
            "reason": "patient_variant_gene_mapping_ambiguous",
            "candidate_genes": [
                {"gene_id": gene_id, "gene_symbol": gene_symbol}
                for gene_id, gene_symbol in sorted(gene_pairs)
            ],
            "source_url": url,
        }
    gene_id, gene_symbol = next(iter(gene_pairs))

    resolved_chrom = str(record.get("seq_region_name") or chrom).strip()
    resolved_position = _coerce_positive_int(record.get("start")) or position
    assembly = str(record.get("assembly_name") or patient_variant.get("genome_build") or "").strip()
    transcript_evidence: Dict[str, Dict[str, Any]] = {}
    transcript_ids: List[str] = []
    for item in gene_consequences:
        transcript_id = str(item.get("transcript_id") or "").strip().split(".", 1)[0]
        if not transcript_id:
            continue
        if transcript_id not in transcript_ids:
            transcript_ids.append(transcript_id)
        transcript_evidence[transcript_id] = {
            key: deepcopy(item.get(key))
            for key in (
                "amino_acids",
                "biotype",
                "cdna_end",
                "cdna_start",
                "cds_end",
                "cds_start",
                "codons",
                "consequence_terms",
                "gene_id",
                "gene_symbol",
                "protein_end",
                "protein_start",
                "strand",
                "transcript_id",
                "variant_allele",
            )
            if item.get(key) not in (None, "", [], {})
        }

    from aso_agents.transcript_mentions import annotation_reference, consequence_for_coordinate, unique_reference
    coordinate_reference = annotation_reference(notation)
    if hgvs_query_resolution.get("method") == "separate_gene_label":
        coordinate_reference = hgvs_query_resolution["reference"]
    reference_accession = str(patient_variant.get("reference_accession") or "").strip()
    if strategy_rules._looks_like_refseq_transcript_accession(coordinate_reference):
        reference_accession = unique_reference([coordinate_reference, reference_accession or coordinate_reference])
        if not reference_accession:
            return {"status": "unresolved", "reason": "patient_variant_transcript_mapping_unresolved",
                    "source_url": url}
    if not reference_accession and not coordinate_reference:
        lock = structured_goal.get("transcript_lock")
        if isinstance(lock, dict) and str(lock.get("kind") or "").strip() == "reference_accession":
            reference_accession = str(lock.get("value") or "").strip()
    accession_resolution = (
        _matching_refseq_transcript_from_vep(reference_accession, transcript_ids)
        if reference_accession
        else None
    )
    coordinate_resolution = {}
    if strategy_rules._looks_like_ensembl_transcript_accession(coordinate_reference):
        coordinate_resolution = consequence_for_coordinate(coordinate_reference, transcript_evidence)
        if not coordinate_resolution:
            return {"status": "unresolved", "reason": "patient_variant_transcript_mapping_unresolved",
                    "source_url": url}
    preferred_transcript_id = coordinate_resolution.get("transcript_id", "")
    if isinstance(accession_resolution, dict):
        resolved_transcript_id = str(accession_resolution.get("transcript_id") or "").strip()
        if resolved_transcript_id:
            if preferred_transcript_id and resolved_transcript_id.split(".", 1)[0] != preferred_transcript_id:
                return {"status": "unresolved", "reason": "patient_variant_transcript_mapping_unresolved",
                        "source_url": url}
            preferred_transcript_id = resolved_transcript_id.split(".", 1)[0]
            # Resolution supplies an alias for variant coordinates. Preserve
            # the requested reference/version used by programs and file bindings.
            # Its authoritative alias remains in patient_variant.resolution.
            patient_variant["reference_accession"] = reference_accession
            patient_variant["transcript_id"] = resolved_transcript_id

    # The requested design reference and the variant can concern different
    # transcripts. Never substitute a design or canonical ID for a failed mapping.
    if not preferred_transcript_id and not coordinate_reference:
        transcript_lock = structured_goal.get("transcript_lock")
        if isinstance(transcript_lock, dict):
            lock_kind = str(transcript_lock.get("kind") or "").strip().lower()
            lock_value = str(transcript_lock.get("value") or "").strip().split(".", 1)[0]
            if lock_kind == "explicit_id" and lock_value in transcript_evidence:
                preferred_transcript_id = lock_value

    canonical_resolution: Dict[str, Any] = {}
    if not preferred_transcript_id and not coordinate_reference:
        canonical_url = (
            f"https://rest.ensembl.org/lookup/id/{quote(gene_id, safe='_-')}"
        )
        canonical_payload = constraint_rules._ensembl_variant_json(canonical_url)
        if isinstance(canonical_payload, dict):
            canonical_id = str(
                canonical_payload.get("canonical_transcript") or ""
            ).strip().split(".", 1)[0]
            if canonical_id in transcript_evidence:
                preferred_transcript_id = canonical_id
                canonical_resolution = {
                    "transcript_id": canonical_id,
                    "method": "ensembl_canonical_transcript",
                    "confidence": "high",
                    "source_url": canonical_url,
                }

    if preferred_transcript_id and preferred_transcript_id in transcript_evidence:
        transcript_evidence = {
            preferred_transcript_id: transcript_evidence[preferred_transcript_id]
        }
        patient_variant["resolved_transcript_id"] = preferred_transcript_id
    else:
        return {
            "status": "unresolved",
            "reason": "patient_variant_transcript_mapping_unresolved",
            "source_url": url,
        }

    chrom_short, chrom_pref = motif_rules._normalize_chromosome_label(resolved_chrom)
    patient_variant["chr"] = chrom_pref or chrom_short or resolved_chrom
    if resolved_position is not None:
        patient_variant["pos"] = int(resolved_position)
    patient_variant["ref"] = ref
    patient_variant["alt"] = alt
    patient_variant["target_allele"] = str(
        patient_variant.get("target_allele") or alt
    ).strip().upper()
    patient_variant["non_target_allele"] = str(
        patient_variant.get("non_target_allele") or ref
    ).strip().upper()
    patient_variant["gene_symbol"] = gene_symbol
    patient_variant["genome_build"] = assembly
    patient_variant["transcript_consequences"] = transcript_evidence
    _normalize_patient_variant_allele_orientation(patient_variant)
    resolution = {
        "status": "resolved",
        "source": "ensembl_vep",
        "source_url": url,
        "assembly_name": assembly,
        "gene_id": gene_id,
        "gene_symbol": gene_symbol,
        "chrom": patient_variant.get("chr"),
        "pos": patient_variant.get("pos"),
        "transcript_count": len(transcript_evidence),
        "resolved_transcript_id": preferred_transcript_id,
    }
    if hgvs_query_resolution:
        resolution["hgvs_query_resolution"] = deepcopy(hgvs_query_resolution)
    if isinstance(accession_resolution, dict):
        resolution["reference_accession_resolution"] = deepcopy(accession_resolution)
    if coordinate_resolution:
        resolution["transcript_resolution"] = coordinate_resolution
    elif canonical_resolution:
        resolution["transcript_resolution"] = deepcopy(canonical_resolution)
    patient_variant["resolution"] = resolution
    structured_goal["patient_variant"] = patient_variant
    structured_goal["gene_id"] = gene_id
    structured_goal["gene_symbol"] = gene_symbol
    if isinstance(final_payload, dict):
        final_payload["patient_variant"] = deepcopy(patient_variant)
        final_payload["gene_id"] = gene_id
        final_payload["gene_symbol"] = gene_symbol
        if isinstance(accession_resolution, dict) and structured_goal.get("transcript_lock"):
            final_payload["transcript_policy"] = structured_goal.get("transcript_policy")
            final_payload["transcript_lock"] = deepcopy(structured_goal.get("transcript_lock"))
    return deepcopy(resolution)


def _confidence_requires_confirmation(confidence: Optional[str]) -> bool:
    if confidence is None:
        return True
    normalized = str(confidence).strip().lower()
    if not normalized:
        return True
    return normalized in program_rules.LOW_CONFIDENCE_LEVELS


def _transcript_match_requires_confirmation(
    *,
    method: Optional[str],
    confidence: Optional[str],
    explicit_flag: Any = None,
) -> bool:
    if explicit_flag is not None:
        return bool(explicit_flag)
    normalized_method = str(method or "").strip().lower()
    if normalized_method in {"direct_id", "user_provided", "preseeded", "interactive"}:
        return False
    if normalized_method in {"web_search", "web_search_primary", "web_search_cited", "uncited_model_proposal",
                             "llm_web_search", "fallback", "override"}:
        return True
    return _confidence_requires_confirmation(confidence)
