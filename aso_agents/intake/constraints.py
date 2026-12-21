"""Normalize region constraints and relative windows."""

import os
import re
import requests
import time
from Bio.Seq import Seq
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from .normalization import _coerce_positive_int
from aso_agents.goal_values import parse_bool as _coerce_bool
from aso_agents.parameter_constraints import DEFAULT_HOMOPOLYMER_LIMIT
from aso_agents.transcript_chooser_agent import EnsemblServiceError


def _normalize_exon_label_collection(value: Any) -> List[int]:
    from aso_agents.feature_identity import exon_number
    values = value if isinstance(value, list) else [value]
    normalized: List[int] = []
    seen: Set[int] = set()
    for item in values:
        exon_label = exon_number(item)
        if exon_label is None or exon_label in seen:
            continue
        seen.add(exon_label)
        normalized.append(exon_label)
    return normalized


def _coerce_standard_exon_constraint_label(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            parsed = int(round(float(value)))
        except Exception:
            return None
        return parsed if parsed > 0 else None
    text = str(value).strip()
    if not text:
        return None
    if re.search(r"\d+[A-Za-z]", text):
        return None
    match = re.search(r"\bexons?\s*#?\s*(\d+)\b", text, flags=re.IGNORECASE)
    if not match and re.fullmatch(r"#?\s*(\d+)(?:\s*\([^)]*\))?", text):
        match = re.search(r"\d+", text)
    if not match:
        return None
    try:
        parsed = int(match.group(1) if match.lastindex else match.group(0))
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _region_constraint_exon_label(entry: Dict[str, Any]) -> Optional[int]:
    if not isinstance(entry, dict):
        return None
    containers = [entry]
    for nested_key in ("region", "target_region", "region_definition", "target"):
        nested = entry.get(nested_key)
        if isinstance(nested, dict):
            containers.append(nested)
    for container in containers:
        for key in (
            "exon_label",
            "target_exon",
            "exon",
            "exon_number",
            "target_exon_label",
        ):
            exon_label = _coerce_standard_exon_constraint_label(container.get(key))
            if exon_label is not None:
                return exon_label
    return None


def _is_exon_region_constraint_hint(source_type_hint: str) -> bool:
    hint = str(source_type_hint or "").strip().lower().replace("-", "_").replace(" ", "_")
    return hint in {
        "exon",
        "exons",
        "target_exon",
        "target_exons",
        "transcript_exon",
        "exon_region",
        "exonic_region",
        "exon_constraint",
    }


def _normalize_region_coordinate_space(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "genome": "genomic",
        "genomic_dna": "genomic",
        "dna": "genomic",
        "bed": "genomic",
        "premrna": "genomic",
        "pre_mrna": "genomic",
        "transcript": "cdna",
        "transcriptome": "cdna",
        "rna": "cdna",
        "mrna": "cdna",
        "mature_mrna": "cdna",
        "spliced_transcript": "cdna",
        "cdna_space": "cdna",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"genomic", "cdna"} else ""


def _normalize_constraint_rows_payload(
    rows: Any, *, coordinate_space: str, coordinate_convention: Optional[str] = None,
) -> List[List[Any]]:
    normalized: List[List[Any]] = []
    for idx, row in enumerate(rows if isinstance(rows, list) else [], start=1):
        if isinstance(row, list):
            if len(row) < 3:
                continue
            try:
                start0 = int(row[1])
                end_val = int(row[2])
                if coordinate_convention == "one_based_inclusive":
                    start0 -= 1
            except Exception:
                continue
            if start0 < 0 or end_val <= start0:
                continue
            chrom_val = str(row[0] or "").strip()
            if not chrom_val:
                continue
            label_val = str(row[3] or f"{coordinate_space}_region_{idx}") if len(row) > 3 else f"{coordinate_space}_region_{idx}"
            score_val = row[4] if len(row) > 4 else 0
            strand_val = row[5] if len(row) > 5 else "."
            normalized.append([chrom_val, start0, end_val, label_val, score_val, strand_val])
            continue
        if not isinstance(row, dict):
            continue
        chrom_val = row.get("chrom")
        if chrom_val is None:
            chrom_val = row.get("transcript_id") or row.get("isoform_label") or row.get("name")
        chrom_text = str(chrom_val or "").strip()
        if not chrom_text:
            continue
        start0_raw = row.get("start0")
        if start0_raw is None and row.get("start") is not None:
            try:
                start0_raw = max(0, int(row.get("start")) - 1)
            except Exception:
                start0_raw = None
        end_raw = row.get("end")
        try:
            start0 = int(start0_raw)
            end_val = int(end_raw)
        except Exception:
            continue
        if end_val <= start0:
            continue
        label_val = str(
            row.get("label")
            or row.get("name")
            or row.get("id")
            or f"{coordinate_space}_region_{idx}"
        ).strip()
        score_val = row.get("score", 0)
        strand_val = row.get("strand", ".")
        normalized.append([chrom_text, start0, end_val, label_val, score_val, strand_val])
    return normalized


def _normalize_region_rows(rows: Any) -> List[List[Any]]:
    return _normalize_constraint_rows_payload(rows, coordinate_space="genomic")


def _dedupe_region_rows(rows: Any) -> List[List[Any]]:
    deduped: List[List[Any]] = []
    seen: Set[Tuple[str, int, int, str]] = set()
    for row in _normalize_region_rows(rows):
        strand = str(row[5] or ".").strip() if len(row) > 5 else "."
        key = (str(row[0] or "").strip(), int(row[1]), int(row[2]), strand)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def _canonicalize_overlap_keys(request: Dict[str, Any]) -> Optional[str]:
    from . import overlap as overlap_rules
    if not isinstance(request, dict):
        return None
    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        request.get("aso_overlap_requirement")
        or request.get("overlap_requirement")
        or request.get("tile_overlap_requirement")
        or request.get("overlap_rule")
    )
    for alias in ("overlap_requirement", "tile_overlap_requirement", "overlap_rule"):
        request.pop(alias, None)
    if overlap_requirement:
        request["aso_overlap_requirement"] = overlap_requirement
    else:
        request.pop("aso_overlap_requirement", None)
    return overlap_requirement


def _normalize_splice_anchor_site(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "3ss": "acceptor",
        "3_splice_site": "acceptor",
        "three_prime_splice_site": "acceptor",
        "acceptor_site": "acceptor",
        "splice_acceptor": "acceptor",
        "5ss": "donor",
        "5_splice_site": "donor",
        "five_prime_splice_site": "donor",
        "donor_site": "donor",
        "splice_donor": "donor",
    }
    text = aliases.get(text, text)
    return text if text in {"acceptor", "donor"} else ""


def _coerce_relative_offset(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except Exception:
        pass
    text = str(value).strip().lower()
    if not text:
        return None
    text = text.replace("nt", "").replace("bp", "").strip()
    match = re.search(r"[+-]?\d+", text)
    if not match:
        return None
    try:
        return int(match.group(0))
    except Exception:
        return None


def _coerce_relative_range(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        start = _coerce_relative_offset(value[0])
        end = _coerce_relative_offset(value[1])
        if start is not None and end is not None:
            return (start, end) if start <= end else (end, start)
    if isinstance(value, dict):
        start = _coerce_relative_offset(
            value.get("start")
            or value.get("start_nt")
            or value.get("relative_start_nt")
            or value.get("from_nt")
        )
        end = _coerce_relative_offset(
            value.get("end")
            or value.get("end_nt")
            or value.get("relative_end_nt")
            or value.get("to_nt")
        )
        if start is not None and end is not None:
            return (start, end) if start <= end else (end, start)
    text = str(value or "").strip().lower()
    if text:
        nums = [_coerce_relative_offset(match.group(0)) for match in re.finditer(r"[+-]?\d+", text)]
        nums = [num for num in nums if num is not None]
        if len(nums) >= 2:
            start, end = int(nums[0]), int(nums[1])
            return (start, end) if start <= end else (end, start)
    return None


def _nested_dict_value(*objects: Any, keys: Tuple[str, ...]) -> Any:
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        for key in keys:
            value = obj.get(key)
            if value not in (None, "", [], {}):
                return value
    return None


def _splice_relative_window_from_mapping(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    motif_entry = entry.get("motif_tiling") if isinstance(entry.get("motif_tiling"), dict) else {}
    window = None
    for key in (
        "splice_relative_window",
        "relative_splice_window",
        "relative_window",
        "splice_window",
        "junction_window",
        "window",
        "fallback_window",
        "region_hint",
    ):
        if isinstance(entry.get(key), dict):
            window = dict(entry.get(key) or {})
            break
        if isinstance(motif_entry, dict) and isinstance(motif_entry.get(key), dict):
            window = dict(motif_entry.get(key) or {})
            break
    if window is None:
        window = {}

    anchor = (
        window.get("relative_to")
        if isinstance(window.get("relative_to"), dict)
        else window.get("anchor")
        if isinstance(window.get("anchor"), dict)
        else entry.get("relative_to")
        if isinstance(entry.get("relative_to"), dict)
        else entry.get("anchor")
        if isinstance(entry.get("anchor"), dict)
        else motif_entry.get("relative_to")
        if isinstance(motif_entry, dict) and isinstance(motif_entry.get("relative_to"), dict)
        else motif_entry.get("anchor")
        if isinstance(motif_entry, dict) and isinstance(motif_entry.get("anchor"), dict)
        else {}
    )
    if not isinstance(anchor, dict):
        anchor = {}

    site = _normalize_splice_anchor_site(
        _nested_dict_value(
            window,
            anchor,
            motif_entry,
            entry,
            keys=("splice_site", "site", "anchor_site", "junction_site", "site_kind"),
        )
    )
    exon_label = _coerce_standard_exon_constraint_label(
        _nested_dict_value(
            window,
            anchor,
            motif_entry,
            entry,
            keys=("exon_label", "junction_exon_label", "target_exon", "exon", "exon_number"),
        )
    )
    exon_index = _nested_dict_value(window, anchor, motif_entry, entry, keys=('exon_index',))
    if type(exon_index) is not int or exon_index < 1:
        exon_index = None
    transcript_id = str(
        _nested_dict_value(
            window,
            anchor,
            motif_entry,
            entry,
            keys=(
                "reference_transcript_id",
                "exon_numbering_transcript_id",
                "transcript_id",
                "isoform_transcript_id",
            ),
        )
        or ""
    ).strip()

    rel_start = _coerce_relative_offset(
        _nested_dict_value(
            window,
            entry,
            keys=(
                "relative_start_nt",
                "start_relative_to_splice_site_nt",
                "start_offset_nt",
                "offset_start_nt",
            ),
        )
    )
    rel_end = _coerce_relative_offset(
        _nested_dict_value(
            window,
            entry,
            keys=(
                "relative_end_nt",
                "end_relative_to_splice_site_nt",
                "end_offset_nt",
                "offset_end_nt",
            ),
        )
    )

    if rel_start is None or rel_end is None:
        upstream_nt = _coerce_positive_int(
        _nested_dict_value(window, motif_entry, entry, keys=("upstream_nt", "upstream_bases", "upstream_bp"))
        )
        downstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("downstream_nt", "downstream_bases", "downstream_bp"))
        )
        if upstream_nt is not None or downstream_nt is not None:
            rel_start = -(upstream_nt or 0)
            rel_end = max(0, (downstream_nt or 0) - 1)

    if rel_start is None or rel_end is None:
        donor_downstream_range = _coerce_relative_range(
            _nested_dict_value(window, motif_entry, entry, keys=("intron_downstream_range_nt", "downstream_intron_range_nt"))
        )
        donor_downstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("downstream_intron_nt", "intron_downstream_nt"))
        )
        donor_start = _coerce_relative_offset(
            _nested_dict_value(
                window,
                motif_entry,
                entry,
                keys=("downstream_intron_start_relative_to_donor", "donor_downstream_start_nt"),
            )
        )
        if donor_downstream_range is not None:
            site = site or "donor"
            rel_start, rel_end = donor_downstream_range
        elif donor_downstream_nt is not None and (site == "donor" or donor_start is not None):
            site = site or "donor"
            rel_start = donor_start if donor_start is not None else 1
            rel_end = rel_start + donor_downstream_nt - 1

    if rel_start is None or rel_end is None:
        acceptor_upstream_range = _coerce_relative_range(
            _nested_dict_value(window, motif_entry, entry, keys=("intron_upstream_range_nt", "upstream_intron_range_nt"))
        )
        acceptor_upstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("upstream_intron_nt", "intron_upstream_nt"))
        )
        exon_downstream_nt = _coerce_positive_int(
            _nested_dict_value(
                window,
                motif_entry,
                entry,
                keys=("downstream_exon_nt", "exon_downstream_nt", "first_exon_nt", "exon_nt"),
            )
        )
        if acceptor_upstream_range is not None:
            site = site or "acceptor"
            upstream_min, upstream_max = acceptor_upstream_range
            rel_start = -max(abs(upstream_min), abs(upstream_max))
            rel_end = -min(abs(upstream_min), abs(upstream_max))
        elif acceptor_upstream_nt is not None and (site == "acceptor" or exon_downstream_nt is not None):
            site = site or "acceptor"
            rel_start = -acceptor_upstream_nt
            rel_end = max(0, (exon_downstream_nt or 1) - 1)

    if rel_start is None or rel_end is None:
        exon_upstream_nt = _coerce_positive_int(
            _nested_dict_value(
                window,
                motif_entry,
                entry,
                keys=("upstream_exon_nt", "exon_upstream_nt", "last_exon_nt", "exon_nt"),
            )
        )
        intron_downstream_nt = _coerce_positive_int(
            _nested_dict_value(window, motif_entry, entry, keys=("downstream_intron_nt", "intron_downstream_nt"))
        )
        if exon_upstream_nt is not None and (site == "donor" or intron_downstream_nt is not None):
            site = site or "donor"
            rel_start = -(exon_upstream_nt - 1)
            rel_end = intron_downstream_nt or 0

    if not site or (exon_label is None and exon_index is None) or rel_start is None or rel_end is None:
        return None
    if rel_start > rel_end:
        rel_start, rel_end = rel_end, rel_start

    normalized = {
        "anchor_site": site,
        "relative_start_nt": int(rel_start),
        "relative_end_nt": int(rel_end),
    }
    if exon_label is not None:
        normalized['exon_label'] = exon_label
    if exon_index is not None:
        normalized['exon_index'] = exon_index
    if transcript_id:
        normalized["reference_transcript_id"] = transcript_id
    if (
        window.get("feature_name")
        or entry.get("motif_name")
        or window.get("motif_name")
        or motif_entry.get("motif_name")
        or entry.get("name")
    ):
        motif_name = str(
            window.get("feature_name")
            or entry.get("motif_name")
            or window.get("motif_name")
            or motif_entry.get("motif_name")
            or entry.get("name")
            or ""
        ).strip()
        if motif_name:
            normalized["feature_name"] = motif_name
    return normalized


def _splice_relative_window_from_constraint_text(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    text = " ".join(
        str(entry.get(key) or "")
        for key in ("label", "name", "notes", "description", "objective")
    )
    if not text.strip():
        return None
    lowered = text.lower()
    exon_label = _coerce_standard_exon_constraint_label(entry.get("exon_label"))
    if exon_label is None:
        exon_match = re.search(r"\bexon\s*([0-9]+)\b", lowered, flags=re.IGNORECASE)
        if exon_match:
            exon_label = _coerce_standard_exon_constraint_label(exon_match.group(1))
    if exon_label is None:
        return None

    site = ""
    rel_start: Optional[int] = None
    rel_end: Optional[int] = None
    acceptor = re.search(
        r"(?P<up>\d+)\s*(?:nt|bp)?\s+upstream(?:\s+in\s+intron)?(?:.*?)first\s+(?P<down>\d+)\s*(?:nt|bp)?\s+(?:of\s+)?exon",
        lowered,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not acceptor:
        acceptor = re.search(
            r"\bacceptor\b[^.;]{0,180}?\bfrom\s+(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:start|acceptor)(?:[^.;]{0,120}?)\bthrough\s+"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+(?:into|within|inside)\s+(?:the\s+)?(?:exon\b|exon\s+[0-9]+)",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if not acceptor:
        acceptor = re.search(
            r"\bacceptor\b[^.;]{0,180}?(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:start|acceptor)(?:[^.;]{0,120}?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+(?:into|within|inside)\s+(?:the\s+)?(?:exon\b|exon\s+[0-9]+)",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if acceptor or "acceptor" in lowered:
        if acceptor:
            site = "acceptor"
            rel_start = -int(acceptor.group("up"))
            rel_end = int(acceptor.group("down")) - 1

    donor = re.search(
        r"last\s+(?P<up>\d+)\s*(?:nt|bp)?\s+(?:of\s+)?exon(?:.*?)"
        r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream(?:\s+into\s+intron|\s+in\s+intron)?",
        lowered,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not donor:
        donor = re.search(
            r"\bdonor\b[^.;]{0,180}?\bfrom\s+(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:end|donor)(?:[^.;]{0,120}?)\bthrough\s+"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if not donor:
        donor = re.search(
            r"\bdonor\b[^.;]{0,180}?(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:end|donor)(?:[^.;]{0,120}?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream",
            lowered,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if donor:
        site = "donor"
        rel_start = -(int(donor.group("up")) - 1)
        rel_end = int(donor.group("down"))
    elif "donor" in lowered and rel_start is None:
        donor_plus = re.search(
            r"donor\s*\+?\s*(?P<start>\d+)\s*(?:\.{2,}|to|-)\s*\+?\s*(?P<end>\d+)",
            lowered,
            flags=re.IGNORECASE,
        )
        if not donor_plus:
            donor_plus = re.search(
                r"(?:iss[-\s]?n1|silencer|enhancer|motif)[^.;]{0,180}?(?:from\s+)?\+?(?P<start>\d+)\s*"
                r"(?:\.{2,}|to|-)\s*\+?(?P<end>\d+)\s*(?:nt|bp)?\s+downstream\s+of\s+(?:the\s+)?"
                r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?donor",
                lowered,
                flags=re.IGNORECASE | re.DOTALL,
            )
        if donor_plus:
            site = "donor"
            rel_start = int(donor_plus.group("start"))
            rel_end = int(donor_plus.group("end"))

    if not site:
        site = "acceptor" if "acceptor" in lowered else "donor" if "donor" in lowered else ""
    if not site or rel_start is None or rel_end is None:
        return None
    transcript_id = str(
        entry.get("reference_transcript_id")
        or entry.get("exon_numbering_transcript_id")
        or entry.get("transcript_id")
        or ""
    ).strip()
    normalized = {
        "exon_label": exon_label,
        "anchor_site": site,
        "relative_start_nt": int(rel_start),
        "relative_end_nt": int(rel_end),
    }
    if transcript_id:
        normalized["reference_transcript_id"] = transcript_id
    feature_candidates: List[str] = []
    for pattern in (
        r"\b([A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+)\b[^.;]{0,100}\b(?:motif|silencer|enhancer)\b",
        r"\b(?:motif|silencer|enhancer)\b[^.;]{0,100}\b([A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+)\b",
    ):
        for feature_match in re.finditer(pattern, text, flags=re.IGNORECASE):
            feature_candidates.append(str(feature_match.group(1) or "").strip())
    ignored_feature_names = {
        "splice-site",
        "donor-proximal",
        "acceptor-proximal",
        "full-length",
    }
    feature_candidates = [
        item
        for item in feature_candidates
        if item and item.lower() not in ignored_feature_names
    ]
    if feature_candidates:
        feature_candidates.sort(
            key=lambda item: (
                not bool(re.search(r"\d", item)),
                item.lower(),
            )
        )
        normalized["feature_name"] = feature_candidates[0]
    elif any(token in lowered for token in ("motif", "silencer", "enhancer", "regulatory")):
        normalized["feature_name"] = "named_regulatory_site"
    return normalized


def _normalize_region_constraints(
    value: Any, *, context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    from . import motifs as motif_rules, overlap as overlap_rules
    from aso_agents.region_overlap import normalize_constraint_operator
    if not isinstance(value, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for idx, entry in enumerate(value, start=1):
        if not isinstance(entry, dict):
            continue
        window = entry.get("splice_relative_window")
        if (isinstance(window, dict) and isinstance(context, dict)
                and not any(obj.get(key) not in (None, "", [], {})
                            for obj in (window, entry)
                            for key in ("exon_label", "junction_exon_label", "target_exon", "exon", "exon_number"))):
            # A typed relative window can inherit its containing scope's one
            # explicit exon. Do not infer a window from an outcome, prose or
            # sibling program, and do not choose among multiple exon labels.
            labels = list(context.get("exon_labels") or []) if isinstance(context.get("exon_labels"), list) else []
            if context.get("exon_label") not in (None, "", [], {}):
                labels.append(context["exon_label"])
            resolved = [_coerce_standard_exon_constraint_label(label) for label in labels]
            if resolved and all(label is not None for label in resolved) and len(set(resolved)) == 1:
                entry = deepcopy(entry)
                entry["splice_relative_window"]["exon_label"] = resolved[0]
        norm: Dict[str, Any] = {}
        if type(entry.get('exon_index')) is int and entry['exon_index'] > 0:
            norm['exon_index'] = entry['exon_index']
        constraint_id = str(entry.get("constraint_id") or entry.get("id") or f"constraint_{idx:02d}").strip()
        norm["constraint_id"] = constraint_id
        label = str(entry.get("label") or entry.get("name") or entry.get("constraint_name") or constraint_id).strip()
        if label:
            norm["label"] = label
        operator = normalize_constraint_operator(entry.get("operator") or entry.get("region_operator"))
        if operator:
            norm["operator"] = operator
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            entry.get("aso_overlap_requirement")
            or entry.get("overlap_requirement")
            or entry.get("tile_overlap_requirement")
        )

        source_type = ""
        source_type_hint = str(
            entry.get("source_type")
            or entry.get("constraint_type")
            or entry.get("constraint_kind")
            or entry.get("source")
            or entry.get("type")
            or entry.get("kind")
            or ""
        ).strip().lower().replace("-", "_").replace(" ", "_")
        rows_payload: Any = None
        interval_rows_payload = None
        for interval_key in (
            "intervals_bed0_half_open",
            "bed_intervals",
            "bed0_intervals",
            "genomic_intervals",
            "intervals",
        ):
            if isinstance(entry.get(interval_key), list):
                interval_rows_payload = deepcopy(entry.get(interval_key))
                break
        coordinate_space = _normalize_region_coordinate_space(entry.get("coordinate_space"))
        splice_relative_window = _splice_relative_window_from_mapping(entry)
        if not splice_relative_window:
            splice_relative_window = _splice_relative_window_from_constraint_text(entry)
        rbp_binding = entry.get("rbp_binding")
        motif_tiling = entry.get("motif_tiling")
        mirna_binding = entry.get("mirna_binding") or entry.get("miRNA_binding")
        if source_type_hint in {"transcript_feature", "reference_feature"}:
            from aso_agents.transcript_features import normalize_feature_name
            if interval_rows_payload is not None or entry.get("rows") is not None:
                raise ValueError("transcript_feature_conflicting_explicit_intervals")
            source_type = "transcript_feature"
            coordinate_space = "cdna"
            norm["feature_name"] = normalize_feature_name(entry.get("feature_name"))
            for key in ("reference_transcript_id", "transcript_id", "isoform_label"):
                if entry.get(key):
                    norm[key] = deepcopy(entry[key])
        elif source_type_hint in {
            "user_provided_bed_intervals",
            "user_provided_intervals",
            "explicit_bed_intervals",
            "explicit_intervals",
            "bed_intervals",
            "bed",
            "user_bed",
            "genomic_interval_set",
            "interval_set",
            "genomic_intervals",
            "intervals",
        } or (interval_rows_payload is not None and not any(isinstance(entry.get(key), dict) for key in ("rbp_binding", "mirna_binding", "miRNA_binding", "motif_tiling"))):
            source_type = "explicit_rows"
            # BED describes the interval convention, not its reference space.
            # Preserve an explicit transcript coordinate contract across intake
            # normalization and late binding repairs.
            coordinate_space = coordinate_space or "genomic"
        elif (
            source_type_hint
            in {
                "splice_relative_window",
                "relative_splice_window",
                "splice_window",
                "junction_window",
                "relative_window",
                "donor_window",
                "acceptor_window",
            }
            and splice_relative_window
        ):
            source_type = "splice_relative_window"
            norm["splice_relative_window"] = splice_relative_window
            if splice_relative_window.get("exon_label") is not None:
                norm["exon_label"] = splice_relative_window.get("exon_label")
                if splice_relative_window.get("reference_transcript_id"):
                    norm["exon_numbering_transcript_id"] = splice_relative_window.get("reference_transcript_id")
                for key in ("reference_transcript_id", "transcript_id", "exon_numbering_transcript_id"):
                    if entry.get(key) not in (None, "", [], {}) and norm.get(key) is None:
                        norm[key] = deepcopy(entry.get(key))
                overlap_requirement = overlap_requirement or (
                    "any_overlap" if splice_relative_window.get("feature_name") else "full_containment"
                )
        elif source_type_hint in {"rbp_binding", "rbp", "encode_rbp", "eclip"} or isinstance(rbp_binding, dict) or isinstance(entry.get("rbp"), str):
            source_type = "rbp_binding"
            request = dict(rbp_binding) if isinstance(rbp_binding, dict) else {}
            if isinstance(entry.get("rbp"), str) and not request.get("rbp"):
                request["rbp"] = str(entry.get("rbp")).strip()
            if entry.get("assay") is not None and request.get("assay") is None:
                request["assay"] = entry.get("assay")
            if entry.get("biosample_hint") is not None and request.get("biosample_hint") is None:
                request["biosample_hint"] = entry.get("biosample_hint")
            nested_overlap = _canonicalize_overlap_keys(request)
            overlap_requirement = overlap_requirement or nested_overlap
            if request.get("rbp"):
                norm["rbp_binding"] = request
            else:
                source_type = ""
        elif (
            isinstance(mirna_binding, dict)
            or entry.get("mirnas") is not None
            or entry.get("miRNAs") is not None
            or entry.get("mirna_family_or_id") is not None
            or entry.get("miRNA_family_or_id") is not None
            or source_type_hint in {"mirna_binding", "targetscan_mirna", "mirna", "targetscan"}
        ):
            source_type = "mirna_binding"
            request = dict(mirna_binding) if isinstance(mirna_binding, dict) else {}
            for key in (
                "mirnas",
                "miRNAs",
                "mirna_family_or_id",
                "miRNA_family_or_id",
                "source",
                "database",
                "target_level",
                "operator",
                "max_sites",
                "transcript_id",
                "species_taxon_id",
                "release",
                "include_nonconserved",
                "min_pct",
                "site_types",
            ):
                if entry.get(key) is not None and request.get(key) is None:
                    request[key] = deepcopy(entry.get(key))
            nested_overlap = _canonicalize_overlap_keys(request)
            overlap_requirement = overlap_requirement or nested_overlap or "any_overlap"
            normalized_request = motif_rules._normalize_mirna_binding_request(request, {})
            if isinstance(normalized_request, dict):
                _canonicalize_overlap_keys(normalized_request)
            if normalized_request:
                norm["mirna_binding"] = normalized_request
            else:
                source_type = ""
        elif isinstance(motif_tiling, dict) or entry.get("motifs") is not None:
            request = dict(motif_tiling) if isinstance(motif_tiling, dict) else {}
            motif_probe = {"motif_tiling": deepcopy(request)}
            if entry.get("motifs") is not None and request.get("motifs") is None:
                motif_probe["motif_tiling"]["motifs"] = deepcopy(entry.get("motifs"))
            motif_request = motif_rules._extract_motif_tiling_request(motif_probe)
            if splice_relative_window and not motif_request:
                source_type = "splice_relative_window"
                norm["splice_relative_window"] = splice_relative_window
                if splice_relative_window.get("exon_label") is not None:
                    norm["exon_label"] = splice_relative_window.get("exon_label")
                if splice_relative_window.get("reference_transcript_id"):
                    norm["exon_numbering_transcript_id"] = splice_relative_window.get("reference_transcript_id")
                overlap_requirement = overlap_requirement or "any_overlap"
            else:
                source_type = "motif_tiling"
                request = dict(motif_tiling) if isinstance(motif_tiling, dict) else {}
                if entry.get("motifs") is not None and request.get("motifs") is None:
                    request["motifs"] = deepcopy(entry.get("motifs"))
                if entry.get("target_level") is not None and request.get("target_level") is None:
                    request["target_level"] = entry.get("target_level")
                if entry.get("operator") is not None and request.get("operator") is None:
                    request["operator"] = entry.get("operator")
                if entry.get("max_hits") is not None and request.get("max_hits") is None:
                    request["max_hits"] = entry.get("max_hits")
                if entry.get("strand_mode") is not None and request.get("strand_mode") is None:
                    request["strand_mode"] = entry.get("strand_mode")
                nested_overlap = _canonicalize_overlap_keys(request)
                overlap_requirement = overlap_requirement or nested_overlap
                norm["motif_tiling"] = request
        else:
            exon_label = _region_constraint_exon_label(entry)
            # A canonical nested splice-relative window is self-identifying: its
            # anchor, exon, and offsets provide the execution schema without a
            # redundant outer source_type or exon_label. Binding-source payloads
            # have already been handled above, so retaining it here cannot turn a
            # supported RBP/miRNA/motif request into a plain relative window.
            if splice_relative_window:
                source_type = "splice_relative_window"
                norm["splice_relative_window"] = splice_relative_window
                if splice_relative_window.get("exon_label") is not None:
                    norm["exon_label"] = splice_relative_window.get("exon_label")
                if splice_relative_window.get("reference_transcript_id"):
                    norm["exon_numbering_transcript_id"] = splice_relative_window.get("reference_transcript_id")
                overlap_requirement = overlap_requirement or (
                    "any_overlap" if splice_relative_window.get("feature_name") else "full_containment"
                )
            elif _is_exon_region_constraint_hint(source_type_hint) or exon_label is not None or norm.get('exon_index'):
                source_type = "exon"
                if exon_label is not None:
                    norm["exon_label"] = exon_label
                elif not norm.get('exon_index'):
                    source_type = ""
                for key in (
                    "transcript_id",
                    "exon_numbering_transcript_id",
                    "isoform_label",
                    "gene_symbol",
                ):
                    if entry.get(key) not in (None, "", [], {}):
                        norm[key] = deepcopy(entry.get(key))
                overlap_requirement = overlap_requirement or "full_containment"
            elif entry.get("genomic_rows") is not None:
                source_type = "explicit_rows"
                coordinate_space = "genomic"
                rows_payload = entry.get("genomic_rows")
            elif entry.get("cdna_rows") is not None:
                source_type = "explicit_rows"
                coordinate_space = "cdna"
                rows_payload = entry.get("cdna_rows")
            elif entry.get("rows") is not None:
                source_type = "explicit_rows"
                rows_payload = entry.get("rows")
            elif entry.get("bed_rows") is not None:
                source_type = "explicit_rows"
                rows_payload = entry.get("bed_rows")
        if not source_type:
            continue
        norm["source_type"] = source_type
        if overlap_requirement:
            norm["aso_overlap_requirement"] = overlap_requirement
            if source_type == "rbp_binding" and isinstance(norm.get("rbp_binding"), dict):
                norm["rbp_binding"] = dict(norm["rbp_binding"])
                norm["rbp_binding"]["aso_overlap_requirement"] = overlap_requirement
            if source_type == "motif_tiling" and isinstance(norm.get("motif_tiling"), dict):
                norm["motif_tiling"] = dict(norm["motif_tiling"])
                norm["motif_tiling"]["aso_overlap_requirement"] = overlap_requirement
            if source_type == "mirna_binding" and isinstance(norm.get("mirna_binding"), dict):
                norm["mirna_binding"] = dict(norm["mirna_binding"])
                norm["mirna_binding"]["aso_overlap_requirement"] = overlap_requirement
        if source_type == "explicit_rows":
            if not coordinate_space:
                coordinate_space = "genomic"
            rows_norm = _normalize_constraint_rows_payload(
                rows_payload, coordinate_space=coordinate_space,
                coordinate_convention=entry.get("coordinate_convention"),
            )
            if entry.get("coordinate_convention") == "one_based_inclusive":
                norm["coordinate_convention"] = "bed0_half_open"
            if not rows_norm and interval_rows_payload is None:
                continue
            norm["coordinate_space"] = coordinate_space
            if rows_norm:
                norm["rows"] = rows_norm
        elif coordinate_space:
            norm["coordinate_space"] = coordinate_space
        if interval_rows_payload is not None:
            norm["intervals_bed0_half_open"] = interval_rows_payload
        min_overlap = _coerce_positive_int(
            entry.get("min_overlap_bp")
            or entry.get("minimum_overlap_bp")
            or entry.get("min_overlap")
            or entry.get("minimum_overlap")
        )
        if min_overlap is not None:
            norm["minimum_overlap_bp"] = min_overlap
        for passthrough_key in (
            "allow_coordinate_conversion",
            "strand",
            "genome_build",
            "coordinate_convention",
            "score",
            "source",
        ):
            if passthrough_key not in norm and entry.get(passthrough_key) not in (None, "", [], {}):
                norm[passthrough_key] = deepcopy(entry.get(passthrough_key))
        if entry.get("notes") is not None:
            norm["notes"] = entry.get("notes")
        normalized.append(norm)
    return normalized


def _normalize_region_constraints_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    from . import overlap as overlap_rules
    if not isinstance(structured_goal, dict):
        return
    binding_site_constraints = (
        structured_goal.get("binding_site_constraints")
        if isinstance(structured_goal.get("binding_site_constraints"), dict)
        else {}
    )
    default_overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        structured_goal.get("aso_overlap_requirement")
        or structured_goal.get("overlap_requirement")
        or structured_goal.get("tile_overlap_requirement")
        or binding_site_constraints.get("aso_overlap_requirement")
        or binding_site_constraints.get("overlap_requirement")
        or binding_site_constraints.get("tile_overlap_requirement")
    )
    default_min_overlap_bp = _coerce_positive_int(
        structured_goal.get("minimum_overlap_bp")
        or structured_goal.get("min_overlap_bp")
        or binding_site_constraints.get("minimum_overlap_bp")
        or binding_site_constraints.get("min_overlap_bp")
        or binding_site_constraints.get("minimum_overlap")
    )
    if default_overlap_requirement:
        structured_goal["aso_overlap_requirement"] = default_overlap_requirement
    if default_min_overlap_bp is not None:
        structured_goal["minimum_overlap_bp"] = default_min_overlap_bp
    for alias in ("overlap_requirement", "tile_overlap_requirement", "min_overlap_bp", "min_overlap", "minimum_overlap"):
        structured_goal.pop(alias, None)
    if binding_site_constraints:
        structured_goal.pop("binding_site_constraints", None)
    def _empty_explicit_placeholder(entry: Dict[str, Any]) -> bool:
        return (
            entry.get("source_type") == "explicit_rows"
            and entry.get("intervals_bed0_half_open") == []
            and not entry.get("rows")
        )

    top_level = _normalize_region_constraints(structured_goal.get("region_constraints"), context=structured_goal)
    # The empty interval can be evidence for a typed-exon recovery when no
    # region was resolved. Once concrete region rows exist, it has no target
    # content and must not act as a second, empty filter over those rows.
    raw_programs = structured_goal.get("design_programs")
    programs_with_rows = (
        isinstance(raw_programs, list)
        and bool(raw_programs)
        and all(
            isinstance(program, dict) and bool(_normalize_region_rows(program.get("region_rows")))
            for program in raw_programs
        )
    )
    if _normalize_region_rows(structured_goal.get("region_rows")) or programs_with_rows:
        top_level = [entry for entry in top_level if not _empty_explicit_placeholder(entry)]
    if default_overlap_requirement:
        patched_top_level: List[Dict[str, Any]] = []
        for entry in top_level:
            if not isinstance(entry, dict):
                continue
            patched = dict(entry)
            if not overlap_rules._normalize_aso_overlap_requirement(patched.get("aso_overlap_requirement")):
                patched["aso_overlap_requirement"] = default_overlap_requirement
            entry_min_overlap = _coerce_positive_int(
                patched.get("minimum_overlap_bp")
                or patched.get("min_overlap_bp")
                or patched.get("min_overlap")
                or patched.get("minimum_overlap")
            )
            if entry_min_overlap is not None:
                patched["minimum_overlap_bp"] = entry_min_overlap
            if default_min_overlap_bp is not None and entry_min_overlap is None:
                patched["minimum_overlap_bp"] = default_min_overlap_bp
            for alias in ("min_overlap_bp", "min_overlap", "minimum_overlap", "overlap_requirement", "tile_overlap_requirement"):
                patched.pop(alias, None)
            if isinstance(patched.get("mirna_binding"), dict):
                patched["mirna_binding"] = dict(patched["mirna_binding"])
                _canonicalize_overlap_keys(patched["mirna_binding"])
                patched["mirna_binding"]["aso_overlap_requirement"] = patched["aso_overlap_requirement"]
            patched_top_level.append(patched)
        top_level = patched_top_level
    if top_level:
        structured_goal["region_constraints"] = top_level
    else:
        structured_goal.pop("region_constraints", None)

    if not isinstance(raw_programs, list):
        return
    for program in raw_programs:
        if not isinstance(program, dict):
            continue
        program_constraints = _normalize_region_constraints(program.get("region_constraints"), context=program)
        if _normalize_region_rows(program.get("region_rows")):
            program_constraints = [
                entry for entry in program_constraints if not _empty_explicit_placeholder(entry)
            ]
        program_overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            program.get("aso_overlap_requirement")
            or program.get("overlap_requirement")
            or program.get("tile_overlap_requirement")
        ) or default_overlap_requirement
        for alias in (
            "aso_overlap_requirement",
            "overlap_requirement",
            "tile_overlap_requirement",
            "min_overlap_bp",
            "min_overlap",
            "minimum_overlap",
            "minimum_overlap_bp",
        ):
            program.pop(alias, None)
        if program_overlap_requirement:
            patched_program_constraints: List[Dict[str, Any]] = []
            for entry in program_constraints:
                if not isinstance(entry, dict):
                    continue
                patched = dict(entry)
                if not overlap_rules._normalize_aso_overlap_requirement(patched.get("aso_overlap_requirement")):
                    patched["aso_overlap_requirement"] = program_overlap_requirement
                entry_min_overlap = _coerce_positive_int(
                    patched.get("minimum_overlap_bp")
                    or patched.get("min_overlap_bp")
                    or patched.get("min_overlap")
                    or patched.get("minimum_overlap")
                )
                if entry_min_overlap is not None:
                    patched["minimum_overlap_bp"] = entry_min_overlap
                if default_min_overlap_bp is not None and entry_min_overlap is None:
                    patched["minimum_overlap_bp"] = default_min_overlap_bp
                for alias in ("min_overlap_bp", "min_overlap", "minimum_overlap", "overlap_requirement", "tile_overlap_requirement"):
                    patched.pop(alias, None)
                if isinstance(patched.get("mirna_binding"), dict):
                    patched["mirna_binding"] = dict(patched["mirna_binding"])
                    _canonicalize_overlap_keys(patched["mirna_binding"])
                    patched["mirna_binding"]["aso_overlap_requirement"] = patched["aso_overlap_requirement"]
                patched_program_constraints.append(patched)
            program_constraints = patched_program_constraints
        if program_constraints:
            program["region_constraints"] = program_constraints
        else:
            program.pop("region_constraints", None)


def _derive_tile_length_from_goal(goal: Optional[Dict[str, Any]], chemistry: Any) -> Optional[int]:
    """Infer the desired tiling length from user constraints or chemistry guidance."""

    def _gather(obj: Optional[Dict[str, Any]], keys: Tuple[str, ...]) -> List[Any]:
        if not isinstance(obj, dict):
            return []
        return [obj.get(key) for key in keys if key in obj]

    candidates: List[Any] = []
    if isinstance(goal, dict):
        candidates.extend(_gather(goal, ("tile_len", "tile_length")))
        candidates.extend(_gather(goal.get("constraints"), ("tile_len", "tile_length", "length_nt", "length", "aso_length")))
        candidates.extend(_gather(goal.get("parameter_constraints"), ("tile_len", "tile_length", "length_nt", "length")))
    if isinstance(chemistry, dict):
        candidates.append(chemistry.get("length"))
        recommendation = chemistry.get("recommendation")
        if isinstance(recommendation, dict):
            candidates.extend(
                _gather(
                    recommendation,
                    ("tile_len", "tile_length", "length", "length_nt", "recommended_length"),
                )
            )
    for value in candidates:
        length = _coerce_positive_int(value)
        if length is not None:
            return length
    return None


def _extract_chemistry_label(value: Any) -> Optional[str]:
    from aso_chemistry import require_native_linkage_identity
    require_native_linkage_identity(value)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        direct = value.get("CHEMISTRY") or value.get("chemistry") or value.get("profile") or value.get("name")
        if isinstance(direct, str) and direct.strip():
            return direct
        recommendation = value.get("recommendation")
        if isinstance(recommendation, dict):
            return _extract_chemistry_label(recommendation)
    return None


def _normalize_chemistry_label(label: Optional[str], tile_len: Optional[int] = None) -> Optional[str]:
    from aso_chemistry import chemistry_label
    return chemistry_label(label)


def _chemistry_platform_for_label(label: Optional[str]) -> Optional[str]:
    from aso_chemistry import gapmer_architecture, STERIC_SUGARS
    normalized = _normalize_chemistry_label(label)
    if gapmer_architecture(normalized):
        return "gapmer"
    if normalized in STERIC_SUGARS:
        return "steric_blocker"
    return None


def _chemistry_length_for_label(label: Optional[str]) -> Optional[int]:
    from aso_chemistry import gapmer_architecture, STERIC_SUGARS
    normalized = _normalize_chemistry_label(label)
    architecture = gapmer_architecture(normalized)
    if architecture:
        return architecture.length
    if normalized in {*STERIC_SUGARS, "unspecified"}:
        return 20
    return None


def _normalize_requested_chemistry(value: Any) -> Optional[Dict[str, Any]]:
    from aso_chemistry import canonical_chemistry_configuration
    recommendation = canonical_chemistry_configuration(value)
    if not recommendation:
        return None
    payload = {"recommendation": recommendation}
    if isinstance(value, dict) and isinstance(value.get("chemical_requirements"), list):
        payload["chemical_requirements"] = deepcopy(value["chemical_requirements"])
    return payload


def _resolve_gapmer_chemistry(structured_goal: Optional[Dict[str, Any]], tile_len: Optional[int] = None) -> str:
    from aso_chemistry import require_native_linkage_identity
    require_native_linkage_identity(structured_goal, tile_len)
    if not isinstance(structured_goal, dict):
        structured_goal = {}
    if structured_goal.get("chemistry_policy") == "leave_unspecified":
        from ..pipeline.chemistry import _unselected_chemistry_payload
        _unselected_chemistry_payload(structured_goal)
        return "unspecified"
    raw_chemistry = structured_goal.get("chemistry")
    chem_label = _extract_chemistry_label(raw_chemistry)
    chem_label = _normalize_chemistry_label(chem_label, tile_len=tile_len)
    if not chem_label:
        constraints = structured_goal.get("constraints")
        if isinstance(constraints, dict):
            raw_chemistry = raw_chemistry or constraints.get("chemistry")
            chem_label = _normalize_chemistry_label(_extract_chemistry_label(raw_chemistry), tile_len=tile_len)
    if chem_label:
        from aso_chemistry import gapmer_architecture, require_modality_chemistry, require_chemistry_length
        if tile_len is not None:
            require_chemistry_length(chem_label, tile_len)
        if gapmer_architecture(chem_label):
            require_modality_chemistry("gapmer", chem_label)
        return chem_label
    if raw_chemistry:
        raise ValueError("Explicit chemistry is unresolved; preserve the request and resolve its architecture before tiling.")
    if tile_len == 16:
        return "3-10-3"
    if tile_len == 20:
        return "5-10-5"
    return "steric-hindrance"


def _variant_in_chemistry_gap(chemistry: str, position_1based: int) -> bool:
    from aso_chemistry import gapmer_architecture
    architecture = gapmer_architecture(chemistry)
    return bool(architecture and architecture.in_gap(position_1based))


def _apply_idt_configuration(aso: str, chemistry: str) -> str:
    """Encode the supported fully phosphorothioate MOE/DNA architectures."""
    if not aso:
        return ""
    from aso_chemistry import encode_idt_oligo
    return encode_idt_oligo(aso, chemistry)


def _format_idt_and_synthesis(seq: str, chemistry: str) -> Tuple[str, str, Optional[str]]:
    if not seq:
        return "", "", None
    synthesis = str(Seq(seq).reverse_complement())
    try:
        idt = _apply_idt_configuration(synthesis, chemistry)
        return idt, synthesis, None
    except Exception as exc:
        return "", synthesis, f"chemistry_failed:{chemistry}:{exc}"


def _coerce_non_negative_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            num = int(round(float(value)))
        except Exception:
            return None
        return num if num >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    word_values = {
        "zero": 0,
        "one": 1,
        "single": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    lowered = text.lower()
    if lowered in word_values:
        return word_values[lowered]
    digits: List[str] = []
    for ch in text.replace(",", ""):
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    num = int("".join(digits))
    return num if num >= 0 else None


ALLOW_ALL_HOMOPOLYMER_MAX_RUN = 9_999_999


def _allows_homopolymer_runs(structured_goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(structured_goal, dict):
        return False

    def _check(block: Any) -> bool:
        if not isinstance(block, dict):
            return False
        for key in (
            "allow_homopolymer_runs",
            "allow_homopolymers",
            "allow_homopolymer",
            "allow_all_homopolymers",
        ):
            if _coerce_bool(block.get(key)) is True:
                return True
        return False

    if _check(structured_goal):
        return True
    constraints_block = structured_goal.get("constraints")
    if _check(constraints_block):
        return True
    return False


def _apply_allow_all_homopolymers(structured_goal: Optional[Dict[str, Any]], parameter_constraints: Optional[Dict[str, Any]] = None) -> None:
    if not isinstance(structured_goal, dict):
        return
    max_run = ALLOW_ALL_HOMOPOLYMER_MAX_RUN
    per_base_limits = {base: max_run for base in ("A", "C", "G", "T")}

    structured_goal["homopolymer_max_run"] = max_run
    structured_goal["homopolymer_limits"] = per_base_limits
    homo_block = structured_goal.setdefault("homopolymers", {})
    homo_block["per_base_max"] = per_base_limits
    homo_block["max_run"] = max_run
    homo_block["avoid_sequences"] = []

    param_block = structured_goal.get("parameter_constraints")
    if isinstance(param_block, dict):
        param_block["homopolymer_max_run"] = max_run
        param_homo = param_block.setdefault("homopolymers", {})
        param_homo["per_base_max"] = per_base_limits
        param_homo["max_run"] = max_run
        param_homo["avoid_sequences"] = []
        param_block["allow_homopolymer_runs"] = True

    constraints_block = structured_goal.get("constraints")
    if isinstance(constraints_block, dict):
        constraints_block["homopolymer_max_run"] = max_run
        constraints_block["allow_homopolymer_runs"] = True
        constraints_homo = constraints_block.setdefault("homopolymers", {})
        constraints_homo["per_base_max"] = per_base_limits
        constraints_homo["max_run"] = max_run
        constraints_homo["avoid_sequences"] = []

    if isinstance(parameter_constraints, dict):
        parameter_constraints["homopolymer_max_run"] = max_run
        param_homo = parameter_constraints.setdefault("homopolymers", {})
        param_homo["per_base_max"] = per_base_limits
        param_homo["max_run"] = max_run
        param_homo["avoid_sequences"] = []
        parameter_constraints["allow_homopolymer_runs"] = True


def _ensure_homopolymer_constraint(structured_goal: Optional[Dict[str, Any]], user_request: str) -> None:
    """Normalize homopolymer limits without prompting the user."""
    if not isinstance(structured_goal, dict):
        return
    if _allows_homopolymer_runs(structured_goal):
        _apply_allow_all_homopolymers(structured_goal)
        return

    _ = user_request  # reserved for future text-based inference
    bases = ("A", "C", "G", "T")
    inferred_limits: Dict[str, int] = {}
    uniform_limits: List[int] = []

    def _merge_limit(base: str, candidate: Any) -> None:
        limit_val = _coerce_non_negative_int(candidate)
        if limit_val is None:
            return
        current = inferred_limits.get(base)
        if current is None or limit_val < current:
            inferred_limits[base] = limit_val

    def _apply_uniform_limit(candidate: Any) -> None:
        limit_val = _coerce_positive_int(candidate)
        if limit_val is None:
            return
        uniform_limits.append(limit_val)

    def _apply_per_base_limits(per_base: Any) -> None:
        if not isinstance(per_base, dict):
            return
        for base, value in per_base.items():
            base_norm = str(base).strip().upper()
            if base_norm in bases:
                _merge_limit(base_norm, value)

    def _apply_avoid_sequences(seqs: Any) -> None:
        if not isinstance(seqs, list):
            return
        for seq in seqs:
            seq_norm = str(seq).strip().upper()
            if not seq_norm or len(set(seq_norm)) != 1:
                continue
            base = seq_norm[0]
            if base not in bases:
                continue
            run_len = len(seq_norm) - 1
            if run_len > 0:
                _merge_limit(base, run_len)

    # Existing normalized constraints should not override explicit intake constraints.
    # Only fall back to parameter_constraints when no raw constraints block is present.
    param_constraints = structured_goal.get("parameter_constraints")
    has_raw_constraints = isinstance(structured_goal.get("constraints"), dict)
    if not has_raw_constraints and isinstance(param_constraints, dict):
        homo_entry = param_constraints.get("homopolymers")
        if isinstance(homo_entry, dict):
            _apply_uniform_limit(homo_entry.get("max_run"))
            _apply_per_base_limits(homo_entry.get("per_base_max"))
            _apply_avoid_sequences(homo_entry.get("avoid_sequences"))
        _apply_uniform_limit(param_constraints.get("homopolymer_max_run"))

    # Top-level homopolymer hints on the structured goal
    _apply_uniform_limit(structured_goal.get("homopolymer_max_run"))
    homo_top = structured_goal.get("homopolymers")
    if isinstance(homo_top, dict):
        _apply_uniform_limit(homo_top.get("max_run"))
        _apply_per_base_limits(homo_top.get("per_base_max"))
        _apply_avoid_sequences(homo_top.get("avoid_sequences"))

    # Constraint block may also carry homopolymer hints
    constraints_block = structured_goal.get("constraints")
    if isinstance(constraints_block, dict):
        homo_obj = constraints_block.get("homopolymers")
        if isinstance(homo_obj, dict):
            _apply_uniform_limit(homo_obj.get("max_run"))
            _apply_per_base_limits(homo_obj.get("per_base_max"))
            _apply_avoid_sequences(homo_obj.get("avoid_sequences"))
        _apply_uniform_limit(constraints_block.get("homopolymer_max_run"))

    # Fill missing bases with defaults, then apply explicit global caps if present.
    final_limits: Dict[str, int] = {base: DEFAULT_HOMOPOLYMER_LIMIT for base in bases}
    for base, value in inferred_limits.items():
        if base in final_limits:
            final_limits[base] = value

    uniform_limit = min(uniform_limits) if uniform_limits else None
    # Per-base limits are authoritative; only apply a uniform cap when no per-base values were found.
    apply_uniform_cap = uniform_limit is not None and not inferred_limits
    if apply_uniform_cap:
        for base in bases:
            final_limits[base] = min(final_limits[base], uniform_limit)

    if apply_uniform_cap:
        structured_goal["homopolymer_max_run"] = uniform_limit
    else:
        structured_goal.pop("homopolymer_max_run", None)
    structured_goal["homopolymer_limits"] = final_limits

    homo_block = structured_goal.setdefault("homopolymers", {})
    homo_block["per_base_max"] = final_limits
    if apply_uniform_cap:
        homo_block["max_run"] = uniform_limit
    else:
        homo_block.pop("max_run", None)

    param_block = structured_goal.setdefault("parameter_constraints", {})
    homo_param = param_block.setdefault("homopolymers", {})
    homo_param["per_base_max"] = final_limits
    if apply_uniform_cap:
        homo_param["max_run"] = uniform_limit
    else:
        homo_param.pop("max_run", None)

    sources = homo_param.setdefault("sources", [])
    if "inferred_default" not in sources:
        sources.append("inferred_default")


def _ensembl_variant_json(url: str) -> Any:
    """Fetch typed variant evidence from Ensembl with the runtime retry policy."""
    attempts = max(1, _coerce_positive_int(os.environ.get("ENSEMBL_REST_MAX_RETRIES")) or 3)
    timeout = max(5, _coerce_positive_int(os.environ.get("ENSEMBL_REST_TIMEOUT_SECONDS")) or 30)
    last_response: Optional[requests.Response] = None
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            response = requests.get(
                url,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                timeout=timeout,
                allow_redirects=True,
            )
            last_response = response
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(min(4.0, float(2**attempt)))
            continue
        if response.status_code == 429 or response.status_code >= 500:
            last_error = RuntimeError(f"HTTP {response.status_code}")
            if attempt + 1 < attempts:
                time.sleep(min(4.0, float(2**attempt)))
            continue
        if response.status_code == 404:
            return None
        try:
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            raise EnsemblServiceError(
                f"Ensembl variant lookup failed ({response.status_code}): {exc}",
                retryable=False,
                status_code=response.status_code,
            ) from exc
    status_code = last_response.status_code if last_response is not None else None
    detail = f"HTTP {status_code}" if status_code is not None else str(last_error or "connection failure")
    raise EnsemblServiceError(
        f"Ensembl variant lookup is unavailable after {attempts} attempts: {detail}",
        retryable=True,
        status_code=status_code,
    ) from last_error


def _variant_alleles_from_string(value: Any) -> Tuple[Optional[str], Optional[str]]:
    alleles = [str(item).strip().upper() for item in str(value or "").split("/") if str(item).strip()]
    if len(alleles) < 2:
        return None, None
    return alleles[0], alleles[-1]
