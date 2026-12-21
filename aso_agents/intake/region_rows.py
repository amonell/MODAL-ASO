"""Collect and combine submitted region and peak data."""

import csv
import gzip
import io
import os
import re
import requests
import zipfile
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    catalog as reference_sequences, constraints as constraint_rules, motifs as motif_rules,
    overlap as overlap_rules, services, strategy as strategy_rules, tile_files,
    transcript_choice as reference_choice,
)
from .normalization import _coerce_positive_int, _safe_float
from aso_agents.run_layout import canonical_run_path, ensure_run_parent
from aso_agents.species_config import normalize_species
from aso_agents.transcript_chooser_agent import _source_identifier_matches, _transcript_reference_identity


TARGETSCAN_RELEASE = str(os.environ.get("ASO_TARGETSCAN_RELEASE") or "vert_80").strip() or "vert_80"
TARGETSCAN_SOURCE_BASE = str(os.environ.get("ASO_TARGETSCAN_BASE_URL") or "https://www.targetscan.org").rstrip("/")
TARGETSCAN_DEFAULT_FILES = {
    "predicted_targets_info": "Predicted_Targets_Info.default_predictions.txt.zip",
    "mir_family_info": "miR_Family_Info.txt.zip",
    "utr_sequences": "UTR_Sequences.txt.zip",
}
TARGETSCAN_SPECIES_TAXON_IDS = {
    "human": "9606",
    "mouse": "10090",
    "rattus_norvegicus": "10116",
}


def _slug_label(text: Optional[str], fallback: str = "isoform") -> str:
    if not text:
        return fallback
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower())
    slug = slug.strip("_")
    return slug or fallback


def _strand_char(value: Any, default: str = "+") -> str:
    if value is None:
        return default
    if isinstance(value, int):
        return "-" if value < 0 else "+"
    text = str(value).strip()
    if text in {"-", "-1"}:
        return "-"
    if text in {"+", "1"}:
        return "+"
    return default


def _select_isoform_for_utr(
    isoform_transcripts: Dict[str, Dict[str, Any]],
    structured_goal: Dict[str, Any],
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    if not isoform_transcripts:
        return None, None

    transcript_lock = structured_goal.get("transcript_lock") if structured_goal.get("transcript_policy") == "user_locked" else None
    if isinstance(transcript_lock, dict):
        lock_value = transcript_lock.get("value")
        if lock_value:
            lock_text = str(lock_value).strip()
            lock_base = lock_text.split(".", 1)[0]
            for label, entry in isoform_transcripts.items():
                tid = entry.get("transcript_id") or entry.get("metadata", {}).get("id")
                if not tid:
                    continue
                tid_text = str(tid).strip()
                metadata = entry.get("metadata") or {}
                receipts = [metadata.get("reference_accession_resolution"),
                            *(metadata.get("reference_accession_resolutions") or [])]
                if any(isinstance(receipt, dict) and (
                        receipt.get("reference_accession") == lock_text
                        or (receipt.get("requested_accession") == lock_text
                            and receipt.get("exact_accession_verified") is True)) for receipt in receipts):
                    return label, entry
                identity = {**(entry.get("metadata") or {}), "id": tid_text}
                if (tid_text == lock_text or tid_text.split(".", 1)[0] == lock_base) and _source_identifier_matches(identity, lock_text):
                    return label, entry
            # A named reference cannot silently become the best available
            # different isoform (or a different unverified accession version).
            return None, None

    def _score(entry: Dict[str, Any]) -> Tuple[int, int, int]:
        meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        mane = 1 if meta.get("is_mane_select") or meta.get("mane_select") or meta.get("MANE_Select") else 0
        canonical = 1 if meta.get("is_canonical") else 0
        exon_len = 0
        for exon in entry.get("exons_tx") or []:
            try:
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                continue
            exon_len += abs(end - start) + 1
        return (mane, canonical, exon_len)

    best_label = None
    best_entry = None
    best_score: Optional[Tuple[int, int, int]] = None
    for label, entry in isoform_transcripts.items():
        score = _score(entry)
        if best_score is None or score > best_score:
            best_score = score
            best_label = label
            best_entry = entry

    return best_label, best_entry


def _build_utr_bed_rows(goal: Dict[str, Any], target_region: str) -> List[List[Any]]:
    isoform_transcripts = goal.get("isoform_transcripts") or {}
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return []

    iso_label, iso_entry = _select_isoform_for_utr(isoform_transcripts, goal)
    if not iso_entry:
        return []

    exons_tx = iso_entry.get("exons_tx") or []
    if not isinstance(exons_tx, list) or not exons_tx:
        return []

    strand = _strand_char(iso_entry.get("strand") or iso_entry.get("metadata", {}).get("strand"))
    iso_slug = _slug_label(iso_label or iso_entry.get("transcript_id") or "isoform")

    coding_indices: List[int] = []
    for idx, exon in enumerate(exons_tx):
        if not isinstance(exon, dict):
            continue
        if not exon.get("contains_coding"):
            continue
        if exon.get("coding_start_genomic") is None or exon.get("coding_end_genomic") is None:
            continue
        coding_indices.append(idx)

    if not coding_indices:
        return []

    def _exon_bounds(exon: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        try:
            start = int(exon.get("start"))
            end = int(exon.get("end"))
        except Exception:
            return None
        low = min(start, end)
        high = max(start, end)
        return low, high

    if target_region == "utr5":
        anchor_idx = min(coding_indices)
        anchor_exon = exons_tx[anchor_idx]
        boundary = anchor_exon.get("coding_start_genomic") if strand == "+" else anchor_exon.get("coding_end_genomic")
        region_prefix = "utr5"
    else:
        anchor_idx = max(coding_indices)
        anchor_exon = exons_tx[anchor_idx]
        boundary = anchor_exon.get("coding_end_genomic") if strand == "+" else anchor_exon.get("coding_start_genomic")
        region_prefix = "utr3"

    rows: List[List[Any]] = []
    for idx, exon in enumerate(exons_tx):
        bounds = _exon_bounds(exon)
        if not bounds:
            continue
        exon_start, exon_end = bounds
        exon_index = exon.get("index", idx + 1)

        if target_region == "utr5":
            if idx > anchor_idx:
                continue
            if idx < anchor_idx:
                segment_start = exon_start
                segment_end = exon_end
            else:
                if boundary is None:
                    continue
                if strand == "+":
                    segment_start = exon_start
                    segment_end = boundary - 1
                else:
                    segment_start = boundary + 1
                    segment_end = exon_end
        else:
            if idx < anchor_idx:
                continue
            if idx > anchor_idx:
                segment_start = exon_start
                segment_end = exon_end
            else:
                if boundary is None:
                    continue
                if strand == "+":
                    segment_start = boundary + 1
                    segment_end = exon_end
                else:
                    segment_start = exon_start
                    segment_end = boundary - 1

        if segment_end < segment_start:
            continue

        chrom_raw = iso_entry.get("chrom") or iso_entry.get("metadata", {}).get("seq_region_name") or exon.get("seq_region_name")
        chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        if not chrom:
            continue

        start0 = max(0, int(segment_start) - 1)
        end_bp = int(segment_end)
        label = f"{region_prefix}_{iso_slug}_exon{exon_index}"
        rows.append([str(chrom), start0, end_bp, label, 0, strand])

    return rows


def _build_cds_bed_rows(goal: Dict[str, Any]) -> List[List[Any]]:
    isoform_transcripts = goal.get("isoform_transcripts") or {}
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return []

    iso_label, iso_entry = _select_isoform_for_utr(isoform_transcripts, goal)
    if not iso_entry:
        return []

    exons_tx = iso_entry.get("exons_tx") or []
    if not isinstance(exons_tx, list) or not exons_tx:
        return []

    strand = _strand_char(iso_entry.get("strand") or iso_entry.get("metadata", {}).get("strand"))
    iso_slug = _slug_label(iso_label or iso_entry.get("transcript_id") or "isoform")

    rows: List[List[Any]] = []
    for idx, exon in enumerate(exons_tx):
        if not isinstance(exon, dict):
            continue
        if not exon.get("contains_coding"):
            continue
        start_gen = exon.get("coding_start_genomic")
        end_gen = exon.get("coding_end_genomic")
        if start_gen is None or end_gen is None:
            continue
        try:
            start_gen = int(start_gen)
            end_gen = int(end_gen)
        except Exception:
            continue
        seg_start = min(start_gen, end_gen)
        seg_end = max(start_gen, end_gen)
        if seg_end <= seg_start:
            continue

        chrom_raw = iso_entry.get("chrom") or iso_entry.get("metadata", {}).get("seq_region_name") or exon.get("seq_region_name")
        chrom_short, chrom_norm = motif_rules._normalize_chromosome_label(chrom_raw)
        chrom = chrom_norm or chrom_short or chrom_raw
        if not chrom:
            continue

        exon_index = exon.get("index", idx + 1)
        start0 = max(0, int(seg_start) - 1)
        end_bp = int(seg_end)
        label = f"cds_{iso_slug}_exon{exon_index}"
        rows.append([str(chrom), start0, end_bp, label, 0, strand])

    return rows


def _build_translation_start_bed_rows(goal: Dict[str, Any]) -> List[List[Any]]:
    from . import construction as region_builder
    isoform_transcripts = goal.get("isoform_transcripts") or {}
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return []

    iso_label, iso_entry = _select_isoform_for_utr(isoform_transcripts, goal)
    if not iso_entry:
        return []

    exons_tx = region_builder._ensure_cdna_positions(iso_entry.get("exons_tx") or [])
    if not isinstance(exons_tx, list) or not exons_tx:
        return []

    strand = _strand_char(iso_entry.get("strand") or iso_entry.get("metadata", {}).get("strand"))
    iso_slug = _slug_label(iso_label or iso_entry.get("transcript_id") or "isoform")

    coding_starts: List[int] = []
    coding_ends: List[int] = []
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        if not exon.get("contains_coding"):
            continue
        start_gen = exon.get("coding_start_genomic")
        end_gen = exon.get("coding_end_genomic")
        if isinstance(start_gen, int):
            coding_starts.append(start_gen)
        if isinstance(end_gen, int):
            coding_ends.append(end_gen)

    if not coding_starts or not coding_ends:
        return []

    if strand == "+":
        start_coord = min(coding_starts)
    else:
        start_coord = max(coding_ends)

    flanks = goal.get("flanks") if isinstance(goal, dict) else None
    if not isinstance(flanks, dict):
        flanks = {}
    default_window = 100
    up = strategy_rules._coerce_nonnegative_int(flanks.get("up"))
    down = strategy_rules._coerce_nonnegative_int(flanks.get("down"))
    up = default_window if up is None else up
    down = default_window if down is None else down

    start_cdna: Optional[int] = None
    transcript_end = 0
    for exon in exons_tx:
        if not isinstance(exon, dict):
            continue
        try:
            exon_left = min(int(exon["start"]), int(exon["end"]))
            exon_right = max(int(exon["start"]), int(exon["end"]))
            cdna_first = int(exon["cdna_start"])
            transcript_end = max(transcript_end, int(exon["cdna_end"]))
        except (KeyError, TypeError, ValueError):
            continue
        if exon_left <= start_coord <= exon_right:
            start_cdna = cdna_first + (
                start_coord - exon_left if strand == "+" else exon_right - start_coord
            )
    if start_cdna is None or transcript_end < start_cdna:
        return []

    # Resolve the window on the mature transcript first, then project each
    # exonic segment back to genomic BED.  A raw genomic flank can include an
    # intron and would falsely describe it as a mature-RNA target site.
    start0 = max(0, start_cdna - 1 - up)
    end_bp = min(transcript_end, start_cdna + down)
    if end_bp <= start0:
        return []
    label = f"translation_start_{iso_slug}"
    cdna_row = [str(iso_entry.get("transcript_id") or iso_label), start0, end_bp, label, 0, strand]
    return tile_files._map_cdna_bed_rows_to_genomic([cdna_row], iso_entry, iso_label)


def _make_steric_bed_rows(goal: Dict[str, Any]) -> List[List[Any]]:
    from . import splice_sites as site_mapping
    rows: List[List[Any]] = []
    explicit_targets = site_mapping._normalize_explicit_splice_targets(goal, goal.get("isoform_transcripts") or {})
    if explicit_targets:
        flanks = goal.get("flanks") if isinstance(goal.get("flanks"), dict) else {}
        up = _coerce_positive_int(flanks.get("up"))
        down = _coerce_positive_int(flanks.get("down"))
        if up is None and down is None:
            up = 200
            down = 200
        for idx, target in enumerate(explicit_targets, start=1):
            chrom = target.get("chrom")
            start, end = site_mapping._explicit_target_effective_span(target)
            strand = target.get("strand") or "+"
            if chrom is None or start is None or end is None:
                continue
            span_start = start
            span_end = end
            if up is not None or down is not None:
                flank_up = up if up is not None else 0
                flank_down = down if down is not None else 0
                if strand == "+":
                    span_start = max(1, start - flank_up)
                    span_end = end + flank_down
                else:
                    span_start = max(1, start - flank_down)
                    span_end = end + flank_up
            if span_end <= span_start:
                span_end = span_start + 1
            start0 = max(0, int(span_start) - 1)
            end_bp = int(span_end)
            label = target.get("label") or f"explicit_span_{idx}"
            rows.append([str(chrom), start0, end_bp, str(label), 0, strand])
        if rows:
            return rows
    steric = goal.get("steric_regions") or {}
    iso_regions = steric.get("isoform_regions") or {}
    global_region = steric.get("global_region") or {}
    chrom_hint = str(global_region.get("chrom")) if global_region.get("chrom") else None
    strand_hint = global_region.get("strand") or "+"
    WINDOW_BP = 200  # flank size for junction windows and trimming

    def _limit_flanks_for_bed(region: Dict[str, Any]) -> Dict[str, Any]:
        """Trim flanking intron spans to at most WINDOW_BP before writing BED rows."""
        trimmed = dict(region)
        start_raw = trimmed.get("start")
        end_raw = trimmed.get("end")
        junction_start = trimmed.get("junction_start")
        junction_end = trimmed.get("junction_end")
        if isinstance(start_raw, int) and isinstance(junction_start, int):
            if junction_start - start_raw > WINDOW_BP:
                trimmed["start"] = max(1, junction_start - WINDOW_BP)
        start_val = trimmed.get("start")
        start_floor = start_val if isinstance(start_val, int) else 1
        if isinstance(end_raw, int) and isinstance(junction_end, int):
            if end_raw - junction_end > WINDOW_BP:
                trimmed["end"] = max(start_floor, junction_end + WINDOW_BP)
        return trimmed

    def _add_region(label: str, region: Dict[str, Any]) -> None:
        if not isinstance(region, dict):
            return
        start = region.get("start")
        end = region.get("end")
        chrom = region.get("chrom") or chrom_hint
        strand = region.get("strand") or strand_hint or "+"
        if start is None or end is None or not chrom:
            return
        try:
            start0 = max(0, int(start) - 1)
            end_bp = int(end)
        except Exception:
            return
        if end_bp <= start0:
            return
        rows.append([str(chrom), start0, end_bp, label, 0, strand])

    def _collect_junctions() -> List[Tuple[str, int, str]]:
        junctions: List[Tuple[str, int, str]] = []

        plan_entries = goal.get("splice_site_plan")
        if isinstance(plan_entries, list):
            for entry in plan_entries:
                chrom = entry.get("chrom") or entry.get("chromosome") or chrom_hint
                position = entry.get("position")
                strand = entry.get("strand") or strand_hint or "+"
                if chrom and isinstance(position, int):
                    junctions.append((str(chrom), int(position), strand))
            if junctions:
                return junctions

        isoform_transcripts = goal.get("isoform_transcripts")
        if isinstance(isoform_transcripts, dict):
            for payload in isoform_transcripts.values():
                sites = payload.get("sites") or []
                for site in sites:
                    chrom_raw = site.get("chrom") or chrom_hint
                    strand_val = site.get("strand") or strand_hint or "+"
                    for pos in (site.get("acceptor"), site.get("donor")):
                        if chrom_raw and isinstance(pos, int):
                            junctions.append((str(chrom_raw), int(pos), strand_val or "+"))
        return junctions

    target_region = strategy_rules._normalize_target_region(goal.get("target_region"))
    if target_region == "cds":
        cds_rows = _build_cds_bed_rows(goal)
        if cds_rows:
            return cds_rows
        print("[warn] CDS targeting requested but CDS spans could not be derived; falling back to splice junction windows.")
    elif target_region == "translation_start":
        start_rows = _build_translation_start_bed_rows(goal)
        if start_rows:
            return start_rows
        print("[warn] Translation-start targeting requested but start-codon span could not be derived; falling back to splice junction windows.")
    elif target_region == "utrs":
        utr5_rows = _build_utr_bed_rows(goal, "utr5")
        utr3_rows = _build_utr_bed_rows(goal, "utr3")
        combined = [row for row in (utr5_rows + utr3_rows) if row]
        if combined:
            return combined
        print("[warn] UTR targeting requested but UTR spans could not be derived; falling back to splice junction windows.")
    elif target_region in {"utr3", "utr5"}:
        utr_rows = _build_utr_bed_rows(goal, target_region)
        if utr_rows:
            return utr_rows
        print("[warn] UTR targeting requested but UTR spans could not be derived; falling back to splice junction windows.")

    junctions = _collect_junctions()
    if junctions:
        windows_by_chrom: Dict[str, List[Tuple[int, int, Set[str]]]] = {}
        for chrom, pos, strand in junctions:
            start = max(1, pos - WINDOW_BP)
            end = pos + WINDOW_BP
            windows_by_chrom.setdefault(chrom, []).append((start, end, {strand or "+"}))

        for chrom, intervals in windows_by_chrom.items():
            intervals.sort(key=lambda item: item[0])
            merged: List[Tuple[int, int, Set[str]]] = []
            for start, end, strands in intervals:
                if not merged:
                    merged.append((start, end, set(strands)))
                    continue
                last_start, last_end, last_strands = merged[-1]
                if start <= last_end:
                    merged[-1] = (last_start, max(last_end, end), last_strands.union(strands))
                else:
                    merged.append((start, end, set(strands)))

            for idx, (start, end, strands) in enumerate(merged, start=1):
                strand = strands.pop() if len(strands) == 1 else "."
                region = {
                    "chrom": chrom,
                    "strand": strand or strand_hint or "+",
                    "start": start,
                    "end": end,
                    "junction_start": start,
                    "junction_end": end,
                }
                _add_region(f"junction_window_{chrom}_{idx}", region)

        if rows:
            return rows

    if global_region:
        _add_region("steric_global", _limit_flanks_for_bed(global_region))

    for label, region in iso_regions.items():
        _add_region(f"steric_{label}", _limit_flanks_for_bed(region))

    return rows


def _download_encode_peak_file(url: str, output_path: str) -> None:
    headers = {"User-Agent": os.environ.get("HTTP_USER_AGENT", "aso-encode/0.1 (+https://example.org)")}
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(output_path, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 128):
                if chunk:
                    handle.write(chunk)


def _parse_encode_bed_rows(
    bed_path: str,
    rbp: str,
    gene_span: Optional[Dict[str, Any]],
    max_peaks: Optional[int],
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    scored_rows: List[Tuple[float, List[Any]]] = []
    target_chrom = gene_span.get("chrom") if gene_span else None
    target_short = gene_span.get("chrom_short") if gene_span else None
    target_pref = gene_span.get("chrom_pref") if gene_span else None
    target_start0 = gene_span.get("start0") if gene_span else None
    target_end = gene_span.get("end") if gene_span else None

    if bed_path.endswith(".gz"):
        handle = gzip.open(bed_path, "rt", encoding="utf-8")
    else:
        handle = open(bed_path, "r", encoding="utf-8")
    with handle:
        for idx, line in enumerate(handle, start=1):
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom = parts[0]
            try:
                start0 = int(parts[1])
                end_bp = int(parts[2])
            except Exception:
                continue
            if end_bp <= start0:
                continue
            if gene_span:
                chrom_short, chrom_pref = motif_rules._normalize_chromosome_label(chrom)
                if target_chrom and chrom != target_chrom and chrom_short != target_chrom and chrom_pref != target_chrom:
                    if target_short and chrom != target_short and chrom_short != target_short and chrom_pref != target_short:
                        if target_pref and chrom != target_pref and chrom_short != target_pref and chrom_pref != target_pref:
                            continue
                if target_start0 is not None and target_end is not None:
                    if end_bp <= target_start0 or start0 >= target_end:
                        continue
            name = parts[3] if len(parts) > 3 and parts[3] else f"rbp_{rbp}_{idx}"
            score_val = 0
            if len(parts) > 4:
                try:
                    score_val = int(float(parts[4]))
                except Exception:
                    score_val = 0
            strand = parts[5] if len(parts) > 5 and parts[5] in {"+", "-", "."} else "."
            row = [chrom, start0, end_bp, name, score_val, strand]
            if max_peaks:
                scored_rows.append((float(score_val), row))
            else:
                rows.append(row)

    if max_peaks:
        scored_rows.sort(key=lambda item: item[0], reverse=True)
        rows = [row for _, row in scored_rows[:max_peaks]]
    return rows


def _union_bed_rows(
    base_rows: Optional[List[List[Any]]],
    extra_rows: Optional[List[List[Any]]],
) -> List[List[Any]]:
    combined: List[List[Any]] = []
    seen: Set[Tuple[Any, ...]] = set()
    for row_set in (base_rows or [], extra_rows or []):
        for row in row_set:
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
            combined.append(row)
    return combined


def _intersect_bed_rows(
    base_rows: Optional[List[List[Any]]],
    overlay_rows: Optional[List[List[Any]]],
) -> List[List[Any]]:
    if not base_rows or not overlay_rows:
        return []

    overlay_by_chrom: Dict[str, List[List[Any]]] = {}
    for row in overlay_rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        chrom = str(row[0])
        overlay_by_chrom.setdefault(chrom, []).append(row)

    intersections: List[List[Any]] = []
    for base in base_rows:
        if not isinstance(base, list) or len(base) < 3:
            continue
        chrom = str(base[0])
        try:
            base_start = int(base[1])
            base_end = int(base[2])
        except Exception:
            continue
        if base_end <= base_start:
            continue

        for overlay in overlay_by_chrom.get(chrom, []):
            try:
                over_start = int(overlay[1])
                over_end = int(overlay[2])
            except Exception:
                continue
            if over_end <= over_start:
                continue
            start0 = max(base_start, over_start)
            end_bp = min(base_end, over_end)
            if end_bp <= start0:
                continue

            base_label = base[3] if len(base) > 3 else None
            over_label = overlay[3] if len(overlay) > 3 else None
            label = over_label or base_label or "intersection"
            if base_label and over_label and base_label != over_label:
                label = f"{over_label}|{base_label}"

            score_val = 0
            if len(overlay) > 4:
                try:
                    score_val = int(float(overlay[4]))
                except Exception:
                    score_val = 0

            base_strand = base[5] if len(base) > 5 else "."
            over_strand = overlay[5] if len(overlay) > 5 else "."
            strand = base_strand if base_strand in {"+", "-"} else over_strand
            if strand not in {"+", "-"}:
                strand = "."

            intersections.append([chrom, start0, end_bp, label, score_val, strand])
    return intersections


def _normalize_bed_operator(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"union", "intersect"}:
        return text
    return None


def _combine_bed_rows(
    base_rows: Optional[List[List[Any]]],
    rbp_rows: Optional[List[List[Any]]],
    operator: Optional[Any],
) -> List[List[Any]]:
    op = _normalize_bed_operator(operator) or "union"
    if op == "intersect":
        return _intersect_bed_rows(base_rows, rbp_rows)
    return _union_bed_rows(base_rows, rbp_rows)


def _expand_bed_rows_for_tile_overlap(
    rows: Optional[List[List[Any]]],
    tile_len: Optional[int],
) -> List[List[Any]]:
    if not rows:
        return []
    length = _coerce_positive_int(tile_len) or 20
    pad = max(0, int(length) - 1)
    expanded: List[List[Any]] = []
    seen: Set[Tuple[str, int, int, str, Any, str]] = set()
    for row in rows:
        if not isinstance(row, list) or len(row) < 3:
            continue
        chrom = str(row[0]) if row[0] is not None else ""
        if not chrom:
            continue
        try:
            start0 = int(row[1])
            end_bp = int(row[2])
        except Exception:
            continue
        if end_bp <= start0:
            continue
        label = str(row[3]) if len(row) > 3 and row[3] else "motif_overlap"
        score = row[4] if len(row) > 4 else 0
        strand = row[5] if len(row) > 5 and row[5] in {"+", "-", "."} else "."
        ex_start0 = max(0, start0 - pad)
        ex_end = end_bp + pad
        key = (chrom, ex_start0, ex_end, label, score, strand)
        if key in seen:
            continue
        seen.add(key)
        expanded.append([key[0], key[1], key[2], key[3], key[4], key[5]])
    return expanded


def _constraint_fingerprint(entry: Dict[str, Any]) -> Tuple[Any, ...]:
    if not isinstance(entry, dict):
        return ()
    source_type = str(entry.get("source_type") or "").strip()
    if source_type == "transcript_feature":
        return (source_type, entry.get("feature_name"), entry.get("reference_transcript_id"),
                entry.get("transcript_id"), entry.get("isoform_label"),
                entry.get("operator"), entry.get("aso_overlap_requirement"),
                entry.get("minimum_overlap_bp"))
    if source_type == "rbp_binding":
        rbp_binding = entry.get("rbp_binding") if isinstance(entry.get("rbp_binding"), dict) else {}
        return (
            source_type,
            str(rbp_binding.get("rbp") or "").strip().lower(),
            str(rbp_binding.get("assay") or "").strip().lower(),
            str(rbp_binding.get("biosample_hint") or "").strip().lower(),
            _coerce_positive_int(rbp_binding.get("max_peaks")) or 0,
            str(entry.get("operator") or "").strip().lower(),
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "motif_tiling":
        motif_tiling = entry.get("motif_tiling") if isinstance(entry.get("motif_tiling"), dict) else {}
        motifs = tuple(str(motif).strip().upper() for motif in motif_tiling.get("motifs") or [] if str(motif).strip())
        return (
            source_type,
            motifs,
            str(motif_tiling.get("target_level") or "").strip().lower(),
            str(motif_tiling.get("operator") or entry.get("operator") or "").strip().lower(),
            str(motif_tiling.get("strand_mode") or "").strip().lower(),
            _coerce_positive_int(motif_tiling.get("max_hits")) or 0,
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "mirna_binding":
        mirna_binding = entry.get("mirna_binding") if isinstance(entry.get("mirna_binding"), dict) else {}
        mirnas = tuple(str(mirna).strip().lower() for mirna in mirna_binding.get("mirnas") or [] if str(mirna).strip())
        return (
            source_type,
            mirnas,
            str(mirna_binding.get("source") or "").strip().lower(),
            str(mirna_binding.get("target_level") or "").strip().lower(),
            str(mirna_binding.get("operator") or entry.get("operator") or "").strip().lower(),
            _coerce_positive_int(mirna_binding.get("max_sites")) or 0,
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "exon":
        return (
            source_type,
            constraint_rules._coerce_standard_exon_constraint_label(entry.get("exon_label")) or 0,
            _constraint_transcript_id_key(entry.get("transcript_id") or entry.get("exon_numbering_transcript_id")),
            str(entry.get("isoform_label") or "").strip().lower(),
            str(entry.get("operator") or "").strip().lower(),
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    if source_type == "explicit_rows":
        rows_sig = tuple(
            (
                str(row[0]),
                int(row[1]),
                int(row[2]),
                str(row[5]) if len(row) > 5 else ".",
            )
            for row in constraint_rules._normalize_constraint_rows_payload(
                entry.get("rows"),
                coordinate_space=str(entry.get("coordinate_space") or "genomic"),
            )
        )
        return (
            source_type,
            str(entry.get("coordinate_space") or "").strip().lower(),
            rows_sig,
            str(entry.get("operator") or "").strip().lower(),
            str(entry.get("aso_overlap_requirement") or "").strip().lower(),
        )
    return (source_type, str(entry.get("constraint_id") or "").strip())


def _goal_region_constraints(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    constraints = constraint_rules._normalize_region_constraints(structured_goal.get("region_constraints"), context=structured_goal)
    default_overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        structured_goal.get("aso_overlap_requirement")
    )
    if default_overlap_requirement:
        patched_constraints: List[Dict[str, Any]] = []
        for entry in constraints:
            if not isinstance(entry, dict):
                continue
            patched = dict(entry)
            if not overlap_rules._normalize_aso_overlap_requirement(patched.get("aso_overlap_requirement")):
                patched["aso_overlap_requirement"] = default_overlap_requirement
            patched_constraints.append(patched)
        constraints = patched_constraints
    seen = {_constraint_fingerprint(entry) for entry in constraints}
    has_explicit_user_interval_constraints = any(
        isinstance(entry, dict)
        and str(entry.get("source_type") or "").strip() == "explicit_rows"
        and isinstance(entry.get("intervals_bed0_half_open"), list)
        and str(entry.get("source") or "").strip().lower().replace("-", "_").replace(" ", "_")
        in {"", "user_provided_bed_intervals", "user_provided_intervals", "explicit_bed_intervals", "explicit_intervals", "bed_intervals"}
        for entry in constraints
    )
    if (
        has_explicit_user_interval_constraints
        and str(structured_goal.get("intent") or "").strip().lower() == "binding"
    ):
        return constraints

    rbp_request = motif_rules._extract_rbp_binding_request(structured_goal)
    if rbp_request:
        rbp_constraint = {
            "constraint_id": "rbp_binding_constraint",
            "label": f"RBP:{str(rbp_request.get('rbp') or '').strip()}",
            "source_type": "rbp_binding",
            "operator": _normalize_bed_operator(structured_goal.get("rbp_region_operator")) or "union",
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(rbp_request.get("aso_overlap_requirement")),
            "rbp_binding": rbp_request,
        }
        fingerprint = _constraint_fingerprint(rbp_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(rbp_constraint)
            seen.add(fingerprint)

    motif_request = motif_rules._extract_motif_tiling_request(structured_goal)
    if motif_request:
        motif_constraint = {
            "constraint_id": "motif_tiling_constraint",
            "label": "motif_tiling",
            "source_type": "motif_tiling",
            "operator": _normalize_bed_operator(motif_request.get("operator")) or "intersect",
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(motif_request.get("aso_overlap_requirement")),
            "motif_tiling": motif_request,
        }
        fingerprint = _constraint_fingerprint(motif_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(motif_constraint)
            seen.add(fingerprint)

    for named_constraint in _named_motif_splice_relative_constraints(structured_goal):
        fingerprint = _constraint_fingerprint(named_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(named_constraint)
            seen.add(fingerprint)

    mirna_request = motif_rules._normalize_mirna_binding_request(structured_goal.get("mirna_binding"), structured_goal)
    if mirna_request:
        mirna_label = ";".join(str(item).strip() for item in mirna_request.get("mirnas") or [] if str(item).strip())
        mirna_constraint = {
            "constraint_id": "mirna_binding_constraint",
            "label": f"miRNA:{mirna_label}" if mirna_label else "miRNA",
            "source_type": "mirna_binding",
            "operator": _normalize_bed_operator(mirna_request.get("operator")) or "union",
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(mirna_request.get("aso_overlap_requirement")) or "any_overlap",
            "mirna_binding": mirna_request,
        }
        fingerprint = _constraint_fingerprint(mirna_constraint)
        if fingerprint and fingerprint not in seen:
            constraints.append(mirna_constraint)
            seen.add(fingerprint)

    return constraints


def _named_motif_splice_relative_constraints(structured_goal: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return []
    raw_request = overlap_rules._raw_motif_tiling_request(structured_goal)
    if not isinstance(raw_request, dict):
        return []
    raw_motifs = raw_request.get("motifs")
    if raw_motifs is None:
        raw_motifs = raw_request.get("features") or raw_request.get("sites")
    if not isinstance(raw_motifs, list):
        raw_motifs = [raw_motifs] if isinstance(raw_motifs, dict) else []
    constraints: List[Dict[str, Any]] = []
    default_operator = _normalize_bed_operator(raw_request.get("operator")) or "union"
    default_overlap = overlap_rules._normalize_aso_overlap_requirement(
        raw_request.get("aso_overlap_requirement")
        or structured_goal.get("aso_overlap_requirement")
    )
    for idx, motif_entry in enumerate(raw_motifs, start=1):
        if not isinstance(motif_entry, dict):
            continue
        if motif_rules._extract_motif_tiling_request({"motif_tiling": {"motifs": [motif_entry]}}):
            continue
        relative_window = constraint_rules._splice_relative_window_from_mapping(motif_entry)
        if not relative_window:
            continue
        feature_name = str(
            relative_window.get("feature_name")
            or motif_entry.get("motif_name")
            or motif_entry.get("name")
            or motif_entry.get("label")
            or f"named_motif_{idx}"
        ).strip()
        source_id = _slug_label(feature_name, f"named_motif_{idx}")
        constraint = {
            "constraint_id": f"named_motif_relative_window_{source_id}",
            "label": feature_name,
            "source_type": "splice_relative_window",
            "operator": default_operator,
            "aso_overlap_requirement": overlap_rules._normalize_aso_overlap_requirement(
                motif_entry.get("aso_overlap_requirement")
            )
            or default_overlap
            or "any_overlap",
            "splice_relative_window": relative_window,
        }
        if relative_window.get("exon_label") is not None:
            constraint["exon_label"] = relative_window.get("exon_label")
        if relative_window.get("reference_transcript_id"):
            constraint["exon_numbering_transcript_id"] = relative_window.get("reference_transcript_id")
        constraints.append(constraint)
    return constraint_rules._normalize_region_constraints(constraints, context=structured_goal)


def _program_region_constraints(program: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(program, dict):
        return []
    return constraint_rules._normalize_region_constraints(program.get("region_constraints"), context=program)


def _normalize_rbp_assay(value: Any) -> str:
    """Database/source descriptions do not name an experimental assay."""
    text = str(value or "").strip()
    words = set(re.findall(r"[a-z]+", text.lower()))
    generic = {"encode", "rbp", "rna", "binding", "protein", "site", "sites", "annotation", "annotations",
               "data", "peak", "peaks", "dataset", "datasets", "source", "experiment", "experiments", "assay", "assays"}
    return "eCLIP" if not words or words <= generic else text


def _materialize_rbp_binding_rows(
    rbp_request: Dict[str, Any],
    structured_goal: Dict[str, Any],
    run_dir: str,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    from . import explicit_targets as declared_targets
    rbp = str(rbp_request.get("rbp") or "").strip()
    if not rbp:
        return [], {"error": "rbp_name_missing"}
    if services._select_encode_rbp_dataset is None:
        return [], {"rbp": rbp, "error": "encode_rbp_helper_unavailable"}

    species_key = normalize_species(structured_goal.get("species"))
    assembly = rbp_request.get("assembly") or services.get_species_config(species_key).ucsc_build
    assay = _normalize_rbp_assay(rbp_request.get("assay"))
    biosample_hint = rbp_request.get("biosample_hint")
    include_non_released = bool(rbp_request.get("include_non_released"))
    max_peaks = _coerce_positive_int(rbp_request.get("max_peaks"))
    allow_assembly_fallback = species_key != "mouse"

    summary: Dict[str, Any] = {
        "rbp": rbp,
        "assay": assay,
        "requested_assay_text": rbp_request.get("assay"),
        "assay_resolution": "eCLIP default for a generic RBP annotation source" if assay != rbp_request.get("assay") else "explicit assay",
        "assembly": assembly,
        "biosample_hint": biosample_hint,
        "assembly_fallback": allow_assembly_fallback,
    }
    try:
        result = services._select_encode_rbp_dataset(
            rbp=rbp,
            assay_title=assay,
            organism=motif_rules._encode_organism_name(species_key),
            assembly=assembly,
            biosample_hint=biosample_hint,
            include_non_released=include_non_released,
            allow_assembly_fallback=allow_assembly_fallback,
        )
    except requests.RequestException as exc:
        summary["error"] = f"encode_query_failed: {exc}"
        return [], summary

    summary["encode_notes"] = result.get("notes") if isinstance(result, dict) else None
    if isinstance(result, dict) and result.get("assay_resolution"):
        summary["assay_resolution"] = result["assay_resolution"]
        summary["assay"] = result["assay_resolution"].get("resolved")
    if isinstance(result, dict) and result.get("error"):
        summary.update(status="unavailable", error=result["error"])
        return [], summary

    candidate = motif_rules._pick_encode_peak_candidate(result if isinstance(result, dict) else {})
    if not candidate:
        if not allow_assembly_fallback and assembly:
            summary["error"] = f"encode_no_matching_assembly:{assembly}"
            summary["message"] = (
                f"No ENCODE peak files match assembly {assembly!r} for {rbp}. "
                "Mouse queries require an exact assembly match; no fallback was attempted."
            )
        else:
            summary["error"] = "encode_no_candidate_dataset"
        return [], summary
    summary["selected_dataset"] = candidate

    if candidate.get("file_format") != "bed":
        summary["error"] = "encode_peak_format_not_bed"
        return [], summary
    download_url = candidate.get("download_url")
    if not download_url:
        summary["error"] = "encode_peak_download_url_missing"
        return [], summary

    accession = candidate.get("file_accession") or "encode_peaks"
    ext = ".bed.gz" if download_url.endswith(".gz") else ".bed"
    bed_path = str(canonical_run_path(run_dir, f"{accession}{ext}"))
    ensure_run_parent(Path(bed_path))
    if not os.path.exists(bed_path):
        try:
            _download_encode_peak_file(download_url, bed_path)
        except requests.RequestException as exc:
            summary["error"] = f"encode_peak_download_failed: {exc}"
            return [], summary

    # Source constraints are materialized before steric region generation.
    # Resolve the same native reference now, so feature clipping does not turn
    # a not-yet-loaded UTR into evidence that no source peaks were present.
    declared_targets._ensure_isoform_transcripts_for_target_region(structured_goal)
    gene_span = motif_rules._compute_gene_span(structured_goal)
    if (structured_goal.get("gene_symbol") or structured_goal.get("gene_id")) and not gene_span:
        summary.update(error="source_gene_reference_unresolved", bed_path=bed_path, search_status="unresolved")
        return [], summary
    rows = _parse_encode_bed_rows(bed_path, rbp, gene_span, max_peaks)
    summary["search_status"] = "completed"
    summary["bed_path"] = bed_path
    summary["peak_count"] = len(rows)
    summary["filtered_to_gene"] = bool(gene_span)
    if gene_span:
        summary["gene_span"] = {
            "chrom": gene_span.get("chrom"),
            "start0": gene_span.get("start0"),
            "end": gene_span.get("end"),
        }
    target_region = strategy_rules._normalize_target_region(structured_goal.get("target_region"))
    if target_region in {"utr3", "utr5", "utrs", "cds"}:
        from aso_agents.coordinate_conversion import assembly_name
        from aso_agents.regulatory_feature_scope import restrict_source_rows
        actual_assembly = candidate.get("assembly")
        reference_assembly = services.get_species_config(species_key).ucsc_build
        if assembly_name(actual_assembly) != assembly_name(reference_assembly):
            summary.update(error="source_feature_assembly_mismatch", source_peak_count=len(rows),
                           source_rows_bed0_half_open=deepcopy(rows), peak_count=0)
            return [], summary
        if target_region == "cds":
            feature_rows = _build_cds_bed_rows(structured_goal)
        elif target_region == "utrs":
            feature_rows = _build_utr_bed_rows(structured_goal, "utr5") + _build_utr_bed_rows(structured_goal, "utr3")
        else:
            feature_rows = _build_utr_bed_rows(structured_goal, target_region)
        _, reference_entry = _select_isoform_for_utr(structured_goal.get("isoform_transcripts") or {}, structured_goal)
        rows, feature_audit = restrict_source_rows(rows, feature_rows, target_region,
            reference_transcript=(reference_entry or {}).get("transcript_id"))
        summary.update(source_peak_count=summary["peak_count"], peak_count=len(rows),
                       feature_scope=feature_audit, filtered_to_reference_feature=True)
        if feature_audit["status"] != "resolved":
            summary["error"] = "source_reference_feature_unresolved"
    if summary.get("error"):
        summary["search_status"] = "unresolved"
    else:
        summary["status"] = "sites_found" if rows else "no_overlapping_sites"
    return rows, summary


def _targetscan_release_url(kind: str, release: Optional[str] = None) -> str:
    release_key = str(release or TARGETSCAN_RELEASE or "vert_80").strip() or "vert_80"
    filename = TARGETSCAN_DEFAULT_FILES.get(kind)
    if not filename:
        raise ValueError(f"unsupported_targetscan_file_kind:{kind}")
    return f"{TARGETSCAN_SOURCE_BASE}/{release_key}/{release_key}_data_download/{filename}"


def _targetscan_cache_dir(run_dir: str) -> Path:
    configured = str(os.environ.get("ASO_TARGETSCAN_CACHE_DIR") or "").strip()
    if configured:
        return Path(configured).expanduser()
    try:
        data_root = Path(services.get_species_config("human").genome_fasta).expanduser().parent
    except Exception:
        data_root = Path(run_dir or ".").expanduser()
    return data_root / "targetscan"


def _configured_targetscan_path(kind: str) -> Optional[Path]:
    env_keys = {
        "predicted_targets_info": (
            "ASO_TARGETSCAN_PREDICTIONS_INFO",
            "ASO_TARGETSCAN_PREDICTIONS",
            "ASO_TARGETSCAN_PREDICTIONS_PATH",
        ),
        "mir_family_info": (
            "ASO_TARGETSCAN_MIR_FAMILY_INFO",
            "ASO_TARGETSCAN_MIR_FAMILY",
            "ASO_TARGETSCAN_MIR_FAMILY_PATH",
        ),
        "utr_sequences": ("ASO_TARGETSCAN_UTR_SEQUENCES",),
    }.get(kind, ())
    for env_key in env_keys:
        raw = str(os.environ.get(env_key) or "").strip()
        if raw:
            return Path(raw).expanduser()
    return None


def _download_targetscan_file(url: str, output_path: Path) -> None:
    from aso_agents.asset_store import download
    download(url, output_path, kind="zip" if output_path.suffix == ".zip" else None)


def _ensure_targetscan_data_file(kind: str, run_dir: str, release: Optional[str] = None) -> Path:
    configured = _configured_targetscan_path(kind)
    if configured is not None:
        if configured.exists():
            return configured
        raise FileNotFoundError(f"configured_targetscan_file_missing:{configured}")
    release_key = str(release or TARGETSCAN_RELEASE or "vert_80").strip() or "vert_80"
    filename = TARGETSCAN_DEFAULT_FILES.get(kind)
    if not filename:
        raise ValueError(f"unsupported_targetscan_file_kind:{kind}")
    cache_path = _targetscan_cache_dir(run_dir) / release_key / filename
    from aso_agents.asset_store import attest, verify
    url = _targetscan_release_url(kind, release_key)
    if cache_path.exists() and not verify(cache_path):
        try:
            attest(cache_path, source=url, kind="zip" if cache_path.suffix == ".zip" else None)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            pass
    if verify(cache_path):
        return cache_path
    _download_targetscan_file(url, cache_path)
    return cache_path


def _iter_targetscan_tsv_rows(path: Path) -> Any:
    path = Path(path).expanduser()
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/") and not Path(name).name.startswith(".")]
            if not names:
                return
            with archive.open(names[0], "r") as raw_handle:
                text_handle = io.TextIOWrapper(raw_handle, encoding="utf-8", errors="replace")
                reader = csv.DictReader(text_handle, delimiter="\t")
                for row in reader:
                    yield row
        return
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                yield row
        return
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            yield row


def _targetscan_field(row: Dict[str, Any], *names: str) -> str:
    if not isinstance(row, dict):
        return ""
    normalized = {
        str(key).strip().lower().replace(" ", "_"): value
        for key, value in row.items()
    }
    for name in names:
        key = str(name).strip().lower().replace(" ", "_")
        value = normalized.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return ""


@lru_cache(maxsize=16)
def _targetscan_family_alias_index(family_path: str, species_taxon_id: str) -> Tuple[Dict[str, Tuple[str, ...]], Dict[str, Tuple[str, ...]]]:
    alias_to_families: Dict[str, Set[str]] = {}
    family_aliases: Dict[str, Set[str]] = {}
    for row in _iter_targetscan_tsv_rows(Path(family_path)):
        row_taxon = _targetscan_field(row, "Species ID", "species_id", "Gene Tax ID")
        if species_taxon_id and row_taxon and row_taxon != species_taxon_id:
            continue
        family = _targetscan_field(row, "miR family", "miR Family", "miRNA family")
        if not family:
            continue
        aliases = set()
        for field in (
            family,
            _targetscan_field(row, "MiRBase ID", "miRBase ID"),
            _targetscan_field(row, "Seed+m8", "Seed plus m8"),
            _targetscan_field(row, "Mature sequence"),
        ):
            aliases.update(motif_rules._mirna_alias_variants(field))
        if not aliases:
            aliases.update(motif_rules._mirna_alias_variants(family))
        family_aliases.setdefault(family, set()).update(aliases)
        for alias in aliases:
            alias_to_families.setdefault(alias, set()).add(family)
    return (
        {key: tuple(sorted(values)) for key, values in alias_to_families.items()},
        {key: tuple(sorted(values)) for key, values in family_aliases.items()},
    )


def _targetscan_resolve_families(
    mirnas: List[str],
    *,
    family_path: Path,
    species_taxon_id: str,
) -> Tuple[List[str], List[str]]:
    alias_to_families, family_aliases = _targetscan_family_alias_index(str(family_path), species_taxon_id)
    families: Set[str] = set()
    unresolved: List[str] = []
    matches_by_request: List[Set[str]] = []
    family_alias_lookup = {
        alias: family
        for family, aliases in family_aliases.items()
        for alias in aliases
    }
    for mirna in mirnas:
        aliases = motif_rules._mirna_alias_variants(mirna)
        matched: Set[str] = set()
        for alias in aliases:
            matched.update(alias_to_families.get(alias) or ())
            direct_family = family_alias_lookup.get(alias)
            if direct_family:
                matched.add(direct_family)
        if matched:
            families.update(matched)
            matches_by_request.append(matched)
        else:
            unresolved.append(str(mirna))
    if len(matches_by_request) > 1:
        common = set.intersection(*matches_by_request)
        if common:
            families = common
    return sorted(families), unresolved


def _targetscan_species_taxon_id(mirna_request: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[str]:
    requested = str(mirna_request.get("species_taxon_id") or "").strip()
    if requested:
        return requested
    species_key = normalize_species(structured_goal.get("species"))
    return TARGETSCAN_SPECIES_TAXON_IDS.get(species_key)


def _targetscan_gene_matches(row: Dict[str, Any], structured_goal: Dict[str, Any]) -> bool:
    gene_symbol = str(structured_goal.get("gene_symbol") or "").strip().upper()
    gene_id = reference_sequences._strip_ensembl_version(structured_goal.get("gene_id") or "")
    row_symbol = _targetscan_field(row, "Gene Symbol", "gene_symbol").upper()
    row_gene_id = reference_sequences._strip_ensembl_version(_targetscan_field(row, "Gene ID", "gene_id"))
    if gene_symbol and row_symbol == gene_symbol:
        return True
    if gene_id and row_gene_id == gene_id:
        return True
    return False


def _targetscan_requested_transcript_filter(mirna_request: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[str]:
    requested = str(
        mirna_request.get("transcript_id")
        or structured_goal.get("transcript_id")
        or ""
    ).strip()
    if not requested:
        lock = structured_goal.get("transcript_lock") if isinstance(structured_goal.get("transcript_lock"), dict) else {}
        requested = str(lock.get("value") or "").strip()
    if re.match(r"^ENST\d+(?:\.\d+)?$", requested, flags=re.IGNORECASE):
        return reference_sequences._strip_ensembl_version(requested)
    return None


def _targetscan_transcript_entry(transcript_id: str) -> Optional[Dict[str, Any]]:
    stable_id = reference_sequences._strip_ensembl_version(transcript_id)
    if not stable_id:
        return None
    try:
        structure = reference_choice._fetch_transcript_structure(stable_id)
    except Exception:
        return None
    strand_char = "+" if int(structure.get("strand", 1)) == 1 else "-"
    return {
        "transcript_id": stable_id,
        "metadata": {
            "id": stable_id,
            **_transcript_reference_identity(structure),
            "seq_region_name": structure.get("seq_region_name"),
            "strand": structure.get("strand"),
            "source": "targetscan_transcript_structure",
        },
        "sites": reference_choice._extract_splice_sites(structure),
        "exons_tx": structure.get("exons_tx") or [],
        "chrom": structure.get("seq_region_name"),
        "strand": strand_char,
    }


def _utr3_cdna_start_for_transcript(transcript_entry: Dict[str, Any]) -> Optional[int]:
    from . import construction as region_builder
    if not isinstance(transcript_entry, dict):
        return None
    coding_positions: List[int] = []
    for exon in region_builder._ensure_cdna_positions(transcript_entry.get("exons_tx") or []):
        for key in ("coding_start", "coding_end"):
            value = _coerce_positive_int(exon.get(key))
            if value is not None:
                coding_positions.append(value)
    if not coding_positions:
        return None
    return max(coding_positions) + 1


def _materialize_mirna_binding_rows(
    mirna_request: Dict[str, Any],
    structured_goal: Dict[str, Any],
    run_dir: str,
) -> Tuple[List[List[Any]], List[List[Any]], Dict[str, Any]]:
    request = motif_rules._normalize_mirna_binding_request(mirna_request, structured_goal)
    if not request:
        return [], [], {"error": "mirna_binding_request_missing"}
    source = str(request.get("source") or "TargetScan").strip() or "TargetScan"
    source_norm = source.lower().replace(" ", "").replace("_", "")
    # Source is a human-facing descriptor. Normalize the named database while
    # retaining the exact supplied text; unrelated databases remain unsupported.
    if re.fullmatch(r"targetscan(?:human|mouse)?(?:[\s_-]+(?:mirna|predictions?|database|sites?|binding|data))*", source, re.I):
        source_norm = "targetscan"
    mirnas = [str(item).strip() for item in request.get("mirnas") or [] if str(item).strip()]
    release = str(request.get("release") or TARGETSCAN_RELEASE or "vert_80").strip() or "vert_80"
    summary: Dict[str, Any] = {
        "source": source,
        "release": release,
        "requested_mirnas": mirnas,
        "target_level": request.get("target_level") or "mature_mrna",
        "aso_overlap_requirement": request.get("aso_overlap_requirement") or "any_overlap",
    }
    if source_norm not in {"targetscan", "targetscanhuman", "targetscanmouse"}:
        summary["error"] = f"mirna_source_unsupported:{source}"
        return [], [], summary
    if not mirnas:
        summary["error"] = "mirna_ids_missing"
        return [], [], summary

    species_taxon_id = _targetscan_species_taxon_id(request, structured_goal)
    summary["species_taxon_id"] = species_taxon_id
    if not species_taxon_id:
        summary["error"] = f"targetscan_species_taxon_unresolved:{normalize_species(structured_goal.get('species'))}"
        return [], [], summary

    try:
        family_path = _ensure_targetscan_data_file("mir_family_info", run_dir, release)
        predicted_path = _ensure_targetscan_data_file("predicted_targets_info", run_dir, release)
        utr_path = _ensure_targetscan_data_file("utr_sequences", run_dir, release)
    except Exception as exc:
        summary["error"] = f"targetscan_data_unavailable:{exc}"
        return [], [], summary
    summary["mir_family_path"] = str(family_path)
    summary["predicted_targets_path"] = str(predicted_path)
    summary["utr_sequences_path"] = str(utr_path)
    summary["projection_policy"] = "Require a unique exact match of the published ungapped UTR, or the complete site with up to 50 source bases on each side (at least 50 bases total), in the resolved reference UTR. Preserve the actual anchor and projection; do not transfer offsets by versionless ID. Source prediction scores are not recalculated for the new reference."

    families, unresolved_mirnas = _targetscan_resolve_families(
        mirnas,
        family_path=family_path,
        species_taxon_id=str(species_taxon_id),
    )
    summary["resolved_families"] = families
    if unresolved_mirnas:
        summary["unresolved_mirnas"] = unresolved_mirnas
    if not families:
        summary["error"] = "targetscan_mirna_family_unresolved"
        return [], [], summary

    requested_transcript = _targetscan_requested_transcript_filter(request, structured_goal)
    max_sites = _coerce_positive_int(request.get("max_sites"))
    min_pct = _safe_float(request.get("min_pct"))
    site_types_raw = request.get("site_types")
    site_types = {
        str(item).strip().lower()
        for item in (site_types_raw if isinstance(site_types_raw, list) else [site_types_raw])
        if str(item or "").strip()
    }
    family_set = set(families)
    transcript_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    transcript_sequences: Dict[str, str] = {}
    projection_failure_records = []
    cdna_rows: List[List[Any]] = []
    genomic_rows: List[List[Any]] = []
    site_records: List[Dict[str, Any]] = []
    matched_families: Set[str] = set()
    projection_failures = 0
    scanned_rows = 0

    for row in _iter_targetscan_tsv_rows(predicted_path):
        scanned_rows += 1
        row_taxon = _targetscan_field(row, "Species ID", "species_id", "Gene Tax ID")
        if row_taxon and row_taxon != str(species_taxon_id):
            continue
        if not _targetscan_gene_matches(row, structured_goal):
            continue
        family = _targetscan_field(row, "miR Family", "miR family", "miRNA family")
        if family not in family_set:
            continue
        transcript_id_raw = _targetscan_field(row, "Transcript ID", "transcript_id")
        transcript_id = reference_sequences._strip_ensembl_version(transcript_id_raw)
        if requested_transcript and transcript_id != requested_transcript:
            continue
        site_type = _targetscan_field(row, "Seed match", "Site type", "site_type") or "site"
        if site_types and site_type.lower() not in site_types:
            continue
        pct = _safe_float(_targetscan_field(row, "PCT", "Aggregate PCT", "Aggregate P_CT"))
        if min_pct is not None and (pct is None or pct < min_pct):
            continue
        utr_start = _coerce_positive_int(_targetscan_field(row, "UTR start", "UTR_start"))
        utr_end = _coerce_positive_int(_targetscan_field(row, "UTR end", "UTR_end"))
        if not transcript_id or utr_start is None or utr_end is None:
            continue
        if transcript_id not in transcript_cache:
            transcript_cache[transcript_id] = _targetscan_transcript_entry(transcript_id)
            if transcript_cache[transcript_id]:
                transcript_sequences.update(reference_sequences._build_isoform_cdna_sequences(
                    {transcript_id:transcript_cache[transcript_id]}, normalize_species(structured_goal.get('species'))))
                expected_length = sum(abs(int(exon['end'])-int(exon['start']))+1
                                      for exon in transcript_cache[transcript_id].get('exons_tx') or [])
                if len(transcript_sequences.get(transcript_id, '')) != expected_length:
                    transcript_sequences.pop(transcript_id, None)
        tx_entry = transcript_cache.get(transcript_id)
        if not tx_entry:
            projection_failures += 1
            continue
        utr3_cdna_start = _utr3_cdna_start_for_transcript(tx_entry)
        if utr3_cdna_start is None:
            projection_failures += 1
            continue
        site_start = min(int(utr_start), int(utr_end))
        site_end = max(int(utr_start), int(utr_end))
        from aso_agents.regulatory_projection import source_utr_record, project_source_utr_site
        source_utr = source_utr_record(utr_path, species_taxon_id, transcript_id_raw)
        projection = project_source_utr_site(source_utr, transcript_sequences.get(transcript_id),
                                             utr3_cdna_start, site_start, site_end)
        if projection['status'] != 'verified':
            projection_failures += 1
            projection_failure_records.append({'source_record':dict(row), 'projection':projection})
            continue
        cdna_start = projection['cdna_start_1based']
        cdna_end = projection['cdna_end_1based']
        label = f"targetscan_{_slug_label(family, 'mirna')}_{_slug_label(site_type, 'site')}"
        score = pct if pct is not None else 0
        strand = str(tx_entry.get("strand") or "+")
        cdna_row = [transcript_id, max(0, cdna_start - 1), int(cdna_end), label, score, strand]
        projected = tile_files._map_cdna_bed_rows_to_genomic([cdna_row], tx_entry, transcript_id)
        if not projected:
            projection_failures += 1
            continue
        cdna_rows.append(cdna_row)
        genomic_rows.extend(projected)
        matched_families.add(family)
        site_records.append(
            {
                "family": family,
                "transcript_id": transcript_id_raw or transcript_id,
                "species_taxon_id": row_taxon,
                "utr_start": site_start,
                "utr_end": site_end,
                "site_type": site_type,
                "pct": pct,
                "source_record": dict(row),
                "source_utr": source_utr,
                "reference_identity": tx_entry.get('metadata'),
                "sequence_projection": projection,
                "genomic_segments": deepcopy(projected),
            }
        )
        if max_sites is not None and len(site_records) >= max_sites:
            break

    genomic_rows = constraint_rules._dedupe_region_rows(genomic_rows)
    cdna_rows = constraint_rules._dedupe_region_rows(cdna_rows)
    summary.update(
        {
            "status": "materialized" if genomic_rows else "empty",
            "hit_count": len(site_records),
            "matched_families": sorted(matched_families),
            "projected_genomic_segments": len(genomic_rows),
            "cdna_site_rows": len(cdna_rows),
            "projection_failures": projection_failures,
            "scanned_rows": scanned_rows,
            "site_records": site_records,
            "projection_failure_records": projection_failure_records,
        }
    )
    if requested_transcript:
        summary["transcript_filter"] = requested_transcript
    if not genomic_rows:
        summary["error"] = "targetscan_sites_not_found_or_unprojectable"
    return genomic_rows, cdna_rows, summary


def _constraint_transcript_id_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return text.split(".", 1)[0]


def _select_exon_constraint_isoform(
    constraint: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return None, None
    iso_hint = str(constraint.get("isoform_label") or "").strip()
    if iso_hint and iso_hint in isoform_transcripts:
        return iso_hint, isoform_transcripts[iso_hint]
    transcript_hint = str(
        constraint.get("transcript_id")
        or constraint.get("exon_numbering_transcript_id")
        or ""
    ).strip()
    transcript_key = _constraint_transcript_id_key(transcript_hint)
    if transcript_key:
        for label, entry in isoform_transcripts.items():
            if not isinstance(entry, dict):
                continue
            candidate_ids = {
                _constraint_transcript_id_key(label),
                _constraint_transcript_id_key(entry.get("transcript_id")),
                _constraint_transcript_id_key(entry.get("id")),
                _constraint_transcript_id_key((entry.get("metadata") or {}).get("id") if isinstance(entry.get("metadata"), dict) else None),
            }
            if transcript_key in candidate_ids:
                return label, entry
    if iso_label_primary and iso_label_primary in isoform_transcripts:
        return iso_label_primary, isoform_transcripts[iso_label_primary]
    label = next(iter(isoform_transcripts.keys()), None)
    return (label, isoform_transcripts.get(label)) if label else (None, None)
