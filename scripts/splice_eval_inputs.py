"""Read saved run inputs for the diagnostics and rescoring commands."""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sanitize_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower())
    cleaned = cleaned.strip("_")
    return cleaned or "site"


def _pick_isoform_label_from_plan(structured_goal: Dict[str, Any]) -> Optional[str]:
    plan = structured_goal.get("splice_site_plan") or []
    if not isinstance(plan, list):
        return None
    for entry in plan:
        if not isinstance(entry, dict):
            continue
        direction = (entry.get("delta_direction") or "").lower()
        present_in = entry.get("present_in") or []
        if direction in {"increase", "decrease"} and len(present_in) == 1:
            return present_in[0]
    for entry in plan:
        if not isinstance(entry, dict):
            continue
        present_in = entry.get("present_in") or []
        if present_in:
            return present_in[0]
    return None


def _pick_transcript_id(structured_goal: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    direct_id = structured_goal.get("transcript_id")
    if direct_id:
        return direct_id, structured_goal.get("isoform_label")

    isoform_label = _pick_isoform_label_from_plan(structured_goal)
    isoform_transcripts = structured_goal.get("isoform_transcripts") or {}
    if isinstance(isoform_transcripts, dict):
        if isoform_label and isoform_label in isoform_transcripts:
            details = isoform_transcripts.get(isoform_label) or {}
            tx_id = details.get("transcript_id") or details.get("id")
            if not tx_id and isinstance(details.get("metadata"), dict):
                tx_id = details["metadata"].get("id")
            if tx_id:
                return tx_id, isoform_label
        for iso, details in isoform_transcripts.items():
            if not isinstance(details, dict):
                continue
            tx_id = details.get("transcript_id") or details.get("id")
            if not tx_id and isinstance(details.get("metadata"), dict):
                tx_id = details["metadata"].get("id")
            if tx_id:
                return tx_id, iso
    return None, None


def _build_splice_sites_for_eval(
    structured_goal: Dict[str, Any],
    isoform_label: Optional[str],
    window_bp: int,
) -> List[Dict[str, Any]]:
    plan = structured_goal.get("splice_site_plan") or []
    if not isinstance(plan, list) or not plan:
        return []

    targeted_label = isoform_label
    sites: List[Dict[str, Any]] = []

    for entry in plan:
        if not isinstance(entry, dict):
            continue
        present_in = entry.get("present_in") or []
        selected_iso = None
        if targeted_label:
            if targeted_label in present_in:
                selected_iso = targeted_label
            else:
                continue
        else:
            selected_iso = present_in[0] if present_in else None

        if not selected_iso:
            continue

        isoform_transcripts = structured_goal.get("isoform_transcripts") if isinstance(structured_goal, dict) else None
        isoform_details = isoform_transcripts.get(selected_iso) if isinstance(isoform_transcripts, dict) else None

        chrom_hint = entry.get("chrom")
        strand_hint = entry.get("strand") or "+"
        exon_lookup: Dict[int, Dict[str, Any]] = {}
        if isinstance(isoform_details, dict):
            chrom_hint = isoform_details.get("chrom") or chrom_hint
            strand_hint = isoform_details.get("strand") or strand_hint
            for exon in isoform_details.get("exons_tx") or []:
                if not isinstance(exon, dict):
                    continue
                try:
                    idx = int(exon.get("index"))
                except Exception:
                    continue
                exon_lookup[idx] = exon

        def _junctions_for_exon(exon_idx: int) -> Tuple[Optional[int], Optional[int]]:
            exon = exon_lookup.get(exon_idx)
            if not exon:
                return None, None
            try:
                start = int(exon.get("start"))
                end = int(exon.get("end"))
            except Exception:
                return None, None
            strand_local = (exon.get("strand") or strand_hint or "+")
            strand_local = str(strand_local).strip()
            if strand_local in ("-", "-1"):
                acceptor = end
                donor = start
            else:
                acceptor = start
                donor = end
            return acceptor, donor

        exon_indices = entry.get("exon_indices") or {}
        exon_idx = exon_indices.get(selected_iso)
        try:
            exon_idx = int(exon_idx)
        except Exception:
            exon_idx = None
        if exon_idx is None:
            continue

        acceptor_pos, donor_pos = _junctions_for_exon(exon_idx)
        if acceptor_pos is None or donor_pos is None:
            try:
                fallback_pos = int(entry.get("position"))
            except Exception:
                fallback_pos = None
            if fallback_pos is None:
                continue
            if (entry.get("site") or "").lower() == "donor":
                donor_pos = fallback_pos
                acceptor_pos = fallback_pos
            else:
                acceptor_pos = fallback_pos
                donor_pos = fallback_pos

        site_kind = (entry.get("site") or "").strip().lower()
        chrom_entry = entry.get("chrom") or chrom_hint
        strand_entry = entry.get("strand") or strand_hint or "+"
        covers_all = bool(entry.get("covers_all_isoforms"))
        if covers_all:
            fallback_display = f"exon {exon_idx} shared {site_kind}".strip()
        else:
            fallback_display = f"exon {exon_idx} {selected_iso} {site_kind}".strip()

        canonical_label = None
        if site_kind in {"acceptor", "donor"}:
            pos_for_label = acceptor_pos if site_kind == "acceptor" else donor_pos
            if pos_for_label is not None:
                canonical_label = f"{site_kind}@{pos_for_label}"

        label_display = canonical_label or fallback_display
        label_key = _sanitize_label(fallback_display)

        acceptor_window = {
            "chrom": chrom_entry,
            "position": acceptor_pos,
            "start": max(1, acceptor_pos - window_bp),
            "end": acceptor_pos + window_bp,
            "window_bp": window_bp,
            "strand": strand_entry,
        }
        donor_window = {
            "chrom": chrom_entry,
            "position": donor_pos,
            "start": max(1, donor_pos - window_bp),
            "end": donor_pos + window_bp,
            "window_bp": window_bp,
            "strand": strand_entry,
        }

        sites.append(
            {
                "label": label_key,
                "display_label": label_display,
                "site_kind": site_kind,
                "exon_index": exon_idx,
                "isoform_label": selected_iso,
                "delta_direction": entry.get("delta_direction"),
                "window_bp": window_bp,
                "uniqueness": entry.get("uniqueness"),
                "covers_all_isoforms": covers_all,
                "present_in": entry.get("present_in"),
                "absent_in": entry.get("absent_in"),
                "canonical_label": canonical_label,
                "fallback_display_label": fallback_display if fallback_display != label_display else None,
                "acceptor": acceptor_window,
                "donor": donor_window,
            }
        )

    return sites
