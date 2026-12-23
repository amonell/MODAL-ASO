"""Read and write tile evidence and map coordinate spaces."""

import json
import os
import re
import subprocess
from Bio.Seq import Seq
from copy import deepcopy
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    catalog as reference_sequences, constraints as constraint_rules, motifs as motif_rules,
    variants as variant_context,
)
from .normalization import _coerce_positive_int
from .services import _vienna_rna
from aso_agents.parameter_constraints import sequence_passes_homopolymer_limits
from aso_agents.run_layout import canonical_run_path
from aso_agents.tile_table import write_tile_table


def _write_tiles_json_payload(
    rows: List[Dict[str, Any]],
    output_dir: str,
    table_name: str,
    notes: str,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    columns: Dict[str, str] = {}

    def _infer_type(value: Any) -> str:
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        return "string"

    for row in rows:
        if not isinstance(row, dict):
            continue
        for key, value in row.items():
            if key in columns:
                continue
            columns[key] = _infer_type(value)

    payload = {
        "schema": {
            "table": table_name,
            "primary_key": "id",
            "columns": columns,
            "notes": notes,
        },
        "rows": rows,
    }
    json_path = os.path.join(output_dir, "tiles.json")
    write_tile_table(json_path, payload)
    return {"json_path": json_path}


@lru_cache(maxsize=65536)
def _compute_rnafold_metrics(sequence: str) -> Tuple[Optional[bool], Optional[float], Optional[str]]:
    seq_text = str(sequence or "").strip().upper()
    if not seq_text:
        return None, None, None
    rna_seq = seq_text.replace("T", "U")
    if re.search(r"[^ACGUN]", rna_seq):
        return None, None, None

    structure: Optional[str] = None
    mfe_value: Optional[float] = None

    if _vienna_rna is not None:
        try:
            folded = _vienna_rna.fold_compound(rna_seq).mfe()
            if isinstance(folded, (list, tuple)) and len(folded) >= 2:
                structure = str(folded[0] or "").strip() or None
                if folded[1] is not None:
                    mfe_value = float(folded[1])
        except Exception:
            structure = None
            mfe_value = None

    if structure is None:
        try:
            proc = subprocess.run(
                ["RNAfold", "--noPS", "--noconv"],
                input=rna_seq + "\n",
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            output_lines = [line.strip() for line in str(proc.stdout or "").splitlines() if line.strip()]
            if len(output_lines) >= 2:
                match = re.match(r"^([().]+)(?:\s+\(([-+0-9.eE]+)\))?$", output_lines[-1])
                if match:
                    structure = match.group(1) or None
                    mfe_group = match.group(2)
                    if mfe_group is not None:
                        mfe_value = float(mfe_group)
        except Exception:
            structure = None
            mfe_value = None

    no_secondary_structure: Optional[bool] = None
    if structure is not None:
        no_secondary_structure = "(" not in structure and ")" not in structure
    if mfe_value is not None:
        mfe_value = round(float(mfe_value), 4)
    return no_secondary_structure, mfe_value, structure


def _annotate_tile_row_with_rnafold(row: Dict[str, Any]) -> bool:
    if not isinstance(row, dict):
        return False
    sequence = str(
        row.get("Sequence")
        or row.get("sequence")
        or row.get("Seq")
        or row.get("seq")
        or ""
    ).strip()
    if not sequence:
        return False

    existing_no_struct = row.get("No_secondary_structure")
    existing_mfe = row.get("RNAfold_MFE")
    existing_structure = row.get("RNAfold_structure_dot_bracket")
    if existing_no_struct is not None and existing_mfe not in (None, "") and existing_structure not in (None, ""):
        return False

    no_secondary_structure, mfe_value, structure = _compute_rnafold_metrics(sequence)
    changed = False
    if row.get("No_secondary_structure") != no_secondary_structure:
        row["No_secondary_structure"] = no_secondary_structure
        changed = True
    if row.get("RNAfold_MFE") != mfe_value:
        row["RNAfold_MFE"] = mfe_value
        changed = True
    if row.get("RNAfold_structure_dot_bracket") != structure:
        row["RNAfold_structure_dot_bracket"] = structure
        changed = True
    return changed


def _annotate_tile_rows_with_rnafold(rows: List[Dict[str, Any]]) -> int:
    annotated = 0
    for row in rows:
        if _annotate_tile_row_with_rnafold(row):
            annotated += 1
    return annotated


def _ensure_tiles_json_rnafold_annotations(tiles_json_path: str) -> Dict[str, Any]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return {"error": "tiles_json_missing"}
    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            tiles = json.load(handle)
    except Exception as exc:
        return {"error": f"tiles_json_read_failed: {exc}"}

    rows = tiles.get("rows") or []
    if not isinstance(rows, list):
        return {"error": "tiles_json_rows_invalid"}

    annotated_rows = _annotate_tile_rows_with_rnafold([row for row in rows if isinstance(row, dict)])
    schema = tiles.get("schema") or {}
    columns = schema.get("columns") or {}
    if not isinstance(columns, dict):
        columns = {}
    columns["No_secondary_structure"] = "boolean"
    columns["RNAfold_MFE"] = "number"
    columns["RNAfold_structure_dot_bracket"] = "string"
    schema["columns"] = columns
    tiles["schema"] = schema
    tiles["rows"] = rows

    try:
        write_tile_table(tiles_json_path, tiles)
    except Exception as exc:
        return {"error": f"tiles_json_write_failed: {exc}"}

    return {
        "path": tiles_json_path,
        "row_count": len(rows),
        "annotated_rows": annotated_rows,
    }


def _patient_variant_cdna_projection(
    structured_goal: Dict[str, Any],
    transcript_entry: Dict[str, Any],
    iso_label: str,
    wildtype_cdna: str,
) -> Optional[Dict[str, Any]]:
    patient_variant = structured_goal.get("patient_variant")
    if not isinstance(patient_variant, dict):
        return None
    variant_context._normalize_patient_variant_allele_orientation(patient_variant)
    resolution = patient_variant.get("resolution")
    if not isinstance(resolution, dict) or resolution.get("status") != "resolved":
        return {"error": "patient_variant_not_resolved"}

    transcript_id = str(
        transcript_entry.get("transcript_id")
        or transcript_entry.get("id")
        or iso_label
        or ""
    ).strip().split(".", 1)[0]
    evidence_by_transcript = patient_variant.get("transcript_consequences")
    evidence_by_transcript = (
        evidence_by_transcript
        if isinstance(evidence_by_transcript, dict)
        else {}
    )
    evidence = evidence_by_transcript.get(transcript_id)
    if not isinstance(evidence, dict):
        evidence = {}
        for evidence_id, candidate in evidence_by_transcript.items():
            if (
                str(evidence_id or "").strip().split(".", 1)[0] == transcript_id
                and isinstance(candidate, dict)
            ):
                evidence = candidate
                break

    cdna_position = _coerce_positive_int(evidence.get("cdna_start"))
    if cdna_position is None:
        chrom = patient_variant.get("chr")
        genomic_position = _coerce_positive_int(patient_variant.get("pos"))
        if chrom and genomic_position is not None:
            mapped_rows = _map_genomic_bed_rows_to_cdna(
                [[chrom, genomic_position - 1, genomic_position, "patient_variant", 0, "+"]],
                transcript_entry,
                iso_label,
            )
            if mapped_rows:
                cdna_position = _coerce_positive_int(int(mapped_rows[0][1]) + 1)
    if cdna_position is None or cdna_position > len(wildtype_cdna):
        return {
            "error": "patient_variant_not_present_in_selected_transcript",
            "transcript_id": transcript_id,
        }

    ref = str(patient_variant.get("ref") or "").strip().upper()
    alt = str(patient_variant.get("alt") or "").strip().upper()
    notation_kind = variant_context._hgvs_coordinate_kind(patient_variant.get("notation"))
    allele_orientation = (
        "transcript"
        if notation_kind == "cdna"
        else "genomic"
        if notation_kind == "genomic"
        else str(patient_variant.get("allele_orientation") or "").strip().lower()
    )
    if allele_orientation == "genomic":
        strand_value = evidence.get("strand")
        if strand_value is None:
            strand_value = transcript_entry.get("strand")
        if str(strand_value).strip() in {"-", "-1"}:
            ref = str(Seq(ref).complement()) if ref else ""
            alt = str(Seq(alt).complement()) if alt else ""
    if len(ref) != 1 or len(alt) != 1:
        return {"error": "patient_variant_requires_single_nucleotide_alleles"}

    observed_ref = wildtype_cdna[cdna_position - 1 : cdna_position].upper()
    if observed_ref != ref:
        return {
            "error": "patient_variant_reference_mismatch_in_selected_transcript",
            "transcript_id": transcript_id,
            "cdna_position": cdna_position,
            "expected_reference_allele": ref,
            "observed_reference_allele": observed_ref,
        }

    mutant_cdna = (
        wildtype_cdna[: cdna_position - 1]
        + alt
        + wildtype_cdna[cdna_position:]
    )
    return {
        "status": "resolved",
        "transcript_id": transcript_id,
        "cdna_position": cdna_position,
        "wildtype_allele": ref,
        "mutant_allele": alt,
        "wildtype_cdna": wildtype_cdna,
        "mutant_cdna": mutant_cdna,
        "source": "ensembl_vep_validated_patient_variant",
    }


def _build_cdna_gapmer_tiles(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
    all_transcripts_full: Optional[Dict[str, Dict[str, Any]]],
    run_dir: str,
) -> Dict[str, Any]:
    """Generate sliding-window gapmer tiles across a spliced cDNA sequence."""
    from . import annotation as genome_annotation, construction as region_builder
    if not isoform_transcripts:
        return {"error": "isoform_transcripts_missing"}

    iso_label = iso_label_primary
    if not iso_label or iso_label not in isoform_transcripts:
        iso_label = next(iter(isoform_transcripts.keys()), None)
    if not iso_label or iso_label not in isoform_transcripts:
        return {"error": "primary_isoform_missing"}

    entry = isoform_transcripts.get(iso_label) or {}
    species = structured_goal.get("species") or "human"
    patient_fasta = reference_sequences._resolve_patient_reference_fasta(structured_goal)
    cdna_map = reference_sequences._build_isoform_cdna_sequences({iso_label: entry}, species, reference_fasta=patient_fasta)
    wildtype_cdna = cdna_map.get(iso_label)
    if not wildtype_cdna:
        return {"error": "cdna_sequence_missing"}
    variant_projection = _patient_variant_cdna_projection(
        structured_goal,
        entry,
        iso_label,
        wildtype_cdna,
    )
    if isinstance(variant_projection, dict) and variant_projection.get("error"):
        return {"error": str(variant_projection.get("error")), "variant_projection": variant_projection}
    cdna_seq = (
        str(variant_projection.get("mutant_cdna"))
        if isinstance(variant_projection, dict)
        else wildtype_cdna
    )
    seq_len = len(cdna_seq)

    tile_len = constraint_rules._derive_tile_length_from_goal(structured_goal, structured_goal.get("chemistry")) or 20
    if tile_len <= 0:
        return {"error": "tile_len_missing"}
    if seq_len < tile_len:
        return {"error": f"cdna_too_short: {seq_len} < {tile_len}"}
    chemistry = constraint_rules._resolve_gapmer_chemistry(structured_goal, tile_len=tile_len)

    def annotate(candidates):
        cdna_source = all_transcripts_full if isinstance(all_transcripts_full, dict) and all_transcripts_full else isoform_transcripts
        cdna_map_all = reference_sequences._build_isoform_cdna_sequences(cdna_source, species, reference_fasta=patient_fasta)
        if isinstance(variant_projection, dict):
            cdna_map_all[iso_label] = cdna_seq
        k_index = genome_annotation._build_gapmer_kmer_index_by_len(cdna_map_all, [tile_len]).get(tile_len, {})
        limits = region_builder._resolve_homopolymer_per_base_limits(structured_goal)
        for candidate in candidates:
            seq = candidate["Sequence"]
            hits = None
            if k_index:
                labels = set(k_index.get(seq, set()))
                labels.update(k_index.get(str(Seq(seq).reverse_complement()), set()))
                hits = len(labels)
            candidate["Times_mapped"] = candidate["isoform_hit_count"] = hits
            candidate["No_homopolymer"] = not limits or bool(sequence_passes_homopolymer_limits(candidate["Synthesis"], limits))
        _annotate_tile_rows_with_rnafold(candidates)

    chrom_val = entry.get("transcript_id") or entry.get("id") or iso_label
    strand_val = entry.get("strand")
    strand_char = "+" if str(strand_val) not in {"-", "-1"} else "-"

    rows: List[Dict[str, Any]] = []
    tile_idx = 0
    for start in range(1, seq_len - tile_len + 2):
        end = start + tile_len - 1
        variant_cdna_position = (
            _coerce_positive_int(variant_projection.get("cdna_position"))
            if isinstance(variant_projection, dict)
            else None
        )
        variant_overlap = bool(
            variant_cdna_position is not None
            and start <= variant_cdna_position <= end
        )
        allele_specific = (
            structured_goal.get("constraints", {}).get("allele_specific")
            if isinstance(structured_goal.get("constraints"), dict)
            and isinstance(structured_goal.get("constraints", {}).get("allele_specific"), dict)
            else {}
        )
        if (
            isinstance(variant_projection, dict)
            and allele_specific.get("require_variant_overlap") is True
            and not variant_overlap
        ):
            continue
        seq = cdna_seq[start - 1 : end]
        if len(seq) != tile_len:
            continue
        tile_idx += 1
        gc_fraction = (seq.count("G") + seq.count("C")) / float(tile_len) if tile_len else 0.0
        idt, synthesis, chem_warning = constraint_rules._format_idt_and_synthesis(seq, chemistry)
        row = {
            "id": f"tile_{tile_idx}",
            "Name": f"{iso_label}_cdna{start}-{end}",
            "Chrom": str(chrom_val),
            "Start": int(start),
            "End": int(end),
            "Strand": strand_char,
            "Sequence": seq,
            "IDT": idt,
            "Synthesis": synthesis,
            "GC": round(gc_fraction, 4),
            "No_homopolymer": None,
            "isoform_hit_count": None,
            "Times_mapped": None,
            "source": "gapmer_cdna",
            "coordinate_system": "1based_inclusive",
        }
        if isinstance(variant_projection, dict) and variant_overlap and variant_cdna_position is not None:
            wildtype_sequence = wildtype_cdna[start - 1 : end]
            wildtype_synthesis = str(Seq(wildtype_sequence).reverse_complement())
            target_variant_position = int(variant_cdna_position - start + 1)
            aso_variant_position = int(tile_len - target_variant_position + 1)
            row.update(
                {
                    "allele_specific": True,
                    "variant_cdna_position": int(variant_cdna_position),
                    "variant_position_in_target": target_variant_position,
                    "variant_position_in_aso": aso_variant_position,
                    "mutant_target_allele": variant_projection.get("mutant_allele"),
                    "wildtype_target_allele": variant_projection.get("wildtype_allele"),
                    "mutant_target_sequence": seq,
                    "wildtype_target_sequence": wildtype_sequence,
                    "mutant_aso_sequence": synthesis,
                    "wildtype_aso_sequence": wildtype_synthesis,
                    "wildtype_mismatch_count": sum(
                        1
                        for mutant_base, wildtype_base in zip(seq, wildtype_sequence)
                        if mutant_base != wildtype_base
                    ),
                    "variant_in_gap": constraint_rules._variant_in_chemistry_gap(chemistry, aso_variant_position),
                    "allele_specificity_basis": "variant-overlapping ASO with an explicit mutant-versus-wild-type mismatch",
                }
            )
        if chem_warning:
            row["chemistry_warning"] = chem_warning
        rows.append(row)

    if not rows:
        return {"error": "gapmer_cdna_tiles_empty"}
    # A private job can defer all screening until after region filtering.
    # The closure stays in the controller and never enters an artifact.
    from ..design_review import current
    reviewer = current()
    if not reviewer:
        annotate(rows)

    output_dir = str(canonical_run_path(run_dir, "gapmer_tiling"))
    notes = f"cDNA gapmer tiles for {iso_label} (length={tile_len})."
    json_payload = _write_tiles_json_payload(rows, output_dir, "gapmer_cdna_tiles", notes)
    if reviewer:
        reviewer.defer(json_payload["json_path"], annotate)
    result = {
        "json_path": json_payload.get("json_path"),
        "output_dir": output_dir,
        "tile_len": tile_len,
        "row_count": len(rows),
        "mode": "gapmer_cdna",
        "transcript_id": str(chrom_val),
        "cdna_length": seq_len,
    }
    if isinstance(variant_projection, dict):
        result["variant_projection"] = {
            key: deepcopy(variant_projection.get(key))
            for key in (
                "status",
                "transcript_id",
                "cdna_position",
                "wildtype_allele",
                "mutant_allele",
                "source",
            )
        }
    return result


def _map_genomic_bed_rows_to_cdna(
    genomic_rows: List[List[Any]],
    transcript_entry: Dict[str, Any],
    iso_label: str,
) -> List[List[Any]]:
    from . import construction as region_builder
    if not genomic_rows or not isinstance(transcript_entry, dict):
        return []

    exons_tx = region_builder._ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    if not exons_tx:
        return []

    tx_chrom = transcript_entry.get("chrom") or transcript_entry.get("metadata", {}).get("seq_region_name")
    if not tx_chrom:
        return []

    def _strand_char(val: Any, default: str = "+") -> str:
        if isinstance(val, (int, float)):
            try:
                return "+" if int(val) >= 1 else "-"
            except Exception:
                return default
        text = str(val).strip() if val is not None else ""
        if text in {"+", "+1", "plus", "1"}:
            return "+"
        if text in {"-", "-1", "minus"}:
            return "-"
        return default

    def _chrom_aliases(chrom: Any) -> Set[str]:
        aliases: Set[str] = set()
        if chrom is None:
            return aliases
        chrom_str = str(chrom)
        aliases.add(chrom_str)
        short, pref = motif_rules._normalize_chromosome_label(chrom_str)
        if short:
            aliases.add(str(short))
        if pref:
            aliases.add(str(pref))
        return aliases

    tx_aliases = _chrom_aliases(tx_chrom)
    strand_char = _strand_char(transcript_entry.get("strand") or transcript_entry.get("metadata", {}).get("strand"), "+")
    chrom_label = transcript_entry.get("transcript_id") or transcript_entry.get("id") or iso_label
    mapped_rows: List[List[Any]] = []

    for row in genomic_rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        row_chrom = row[0]
        if tx_aliases and not (tx_aliases & _chrom_aliases(row_chrom)):
            continue
        try:
            start0 = int(row[1])
            end = int(row[2])
        except Exception:
            continue
        if end <= start0:
            continue
        g_start = start0 + 1
        g_end = end
        label = row[3] if len(row) > 3 and row[3] else f"{iso_label}_region"
        score = row[4] if len(row) > 4 else 0

        for ex in exons_tx:
            try:
                exon_start = int(ex.get("start"))
                exon_end = int(ex.get("end"))
                cdna_start_exon = int(ex.get("cdna_start"))
            except Exception:
                continue
            exon_left = min(exon_start, exon_end)
            exon_right = max(exon_start, exon_end)
            if g_end < exon_left or g_start > exon_right:
                continue
            overlap_start = max(g_start, exon_left)
            overlap_end = min(g_end, exon_right)
            if overlap_end < overlap_start:
                continue
            if strand_char == "+":
                cdna_start = cdna_start_exon + (overlap_start - exon_left)
                cdna_end = cdna_start_exon + (overlap_end - exon_left)
            else:
                cdna_start = cdna_start_exon + (exon_right - overlap_end)
                cdna_end = cdna_start_exon + (exon_right - overlap_start)
            cdna_left = min(cdna_start, cdna_end)
            cdna_right = max(cdna_start, cdna_end)
            if cdna_right < cdna_left:
                continue
            start0_cdna = max(0, int(cdna_left) - 1)
            end_cdna = int(cdna_right)
            if end_cdna <= start0_cdna:
                continue
            mapped_rows.append([str(chrom_label), start0_cdna, end_cdna, str(label), score, strand_char])

    return mapped_rows


def _map_cdna_bed_rows_to_genomic(
    cdna_rows: List[List[Any]],
    transcript_entry: Dict[str, Any],
    iso_label: str,
) -> List[List[Any]]:
    from . import construction as region_builder
    if not cdna_rows or not isinstance(transcript_entry, dict):
        return []

    exons_tx = region_builder._ensure_cdna_positions(transcript_entry.get("exons_tx") or [])
    if not exons_tx:
        return []

    tx_chrom = transcript_entry.get("chrom") or transcript_entry.get("metadata", {}).get("seq_region_name")
    if not tx_chrom:
        return []

    def _strand_char(val: Any, default: str = "+") -> str:
        if isinstance(val, (int, float)):
            try:
                return "+" if int(val) >= 1 else "-"
            except Exception:
                return default
        text = str(val).strip() if val is not None else ""
        if text in {"+", "+1", "plus", "1"}:
            return "+"
        if text in {"-", "-1", "minus"}:
            return "-"
        return default

    strand_char = _strand_char(transcript_entry.get("strand") or transcript_entry.get("metadata", {}).get("strand"), "+")
    chrom_short, chrom_pref = motif_rules._normalize_chromosome_label(tx_chrom)
    chrom_label = chrom_pref or chrom_short or str(tx_chrom)

    mapped_rows: List[List[Any]] = []
    seen_rows: Set[Tuple[str, int, int, str, Any, str]] = set()

    for row in cdna_rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        try:
            start0_cdna = int(row[1])
            end_cdna = int(row[2])
        except Exception:
            continue
        if end_cdna <= start0_cdna:
            continue
        cdna_start = start0_cdna + 1
        cdna_end = end_cdna
        label = row[3] if len(row) > 3 and row[3] else f"{iso_label}_region"
        score = row[4] if len(row) > 4 else 0

        for ex in exons_tx:
            try:
                exon_start = int(ex.get("start"))
                exon_end = int(ex.get("end"))
                exon_cdna_start = int(ex.get("cdna_start"))
                exon_cdna_end = int(ex.get("cdna_end"))
            except Exception:
                continue

            exon_cdna_left = min(exon_cdna_start, exon_cdna_end)
            exon_cdna_right = max(exon_cdna_start, exon_cdna_end)
            if cdna_end < exon_cdna_left or cdna_start > exon_cdna_right:
                continue

            overlap_cdna_start = max(cdna_start, exon_cdna_left)
            overlap_cdna_end = min(cdna_end, exon_cdna_right)
            if overlap_cdna_end < overlap_cdna_start:
                continue

            exon_left = min(exon_start, exon_end)
            exon_right = max(exon_start, exon_end)
            if strand_char == "+":
                g_start = exon_left + (overlap_cdna_start - exon_cdna_left)
                g_end = exon_left + (overlap_cdna_end - exon_cdna_left)
            else:
                g_start = exon_right - (overlap_cdna_end - exon_cdna_left)
                g_end = exon_right - (overlap_cdna_start - exon_cdna_left)

            g_left = min(g_start, g_end)
            g_right = max(g_start, g_end)
            start0_genomic = max(0, int(g_left) - 1)
            end_genomic = int(g_right)
            if end_genomic <= start0_genomic:
                continue

            key = (str(chrom_label), start0_genomic, end_genomic, str(label), score, strand_char)
            if key in seen_rows:
                continue
            seen_rows.add(key)
            mapped_rows.append([key[0], key[1], key[2], key[3], key[4], key[5]])

    return mapped_rows
