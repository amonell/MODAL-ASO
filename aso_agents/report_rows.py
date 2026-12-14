"""Read measurements and format report rows from saved results."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .run_layout import resolve_run_path as _run_path


_SAVED_METRICS = (
    ("phastcon", "Phastcon"),
    ("phylop", "PhyloP"),
    ("isoform_uniqueness_score", "isoform_uniqueness_score"),
    ("isoform_uniqueness_count", "isoform_uniqueness_count"),
)


def _metric_key(row, start, end, sequence):
    if not isinstance(row, dict):
        return None
    label = row.get(sequence)
    if not isinstance(label, str) or not label:
        return None
    try:
        return int(row.get(start)), int(row.get(end)), label
    except (TypeError, ValueError, OverflowError):
        return None


def _missing_metrics(targets, output_type):
    pending = {}
    for target in targets:
        if not isinstance(target, dict) or output_type not in (target.get("output_types") or []):
            continue
        groups = target.get("recommended_asos_by_type")
        subgroup = groups.get(output_type) if isinstance(groups, dict) else None
        for group in (target.get("recommended_asos"), subgroup):
            for item in group or []:
                key = _metric_key(item, "start", "end", "sequence")
                if key is not None and any(dest not in item for dest, _ in _SAVED_METRICS):
                    pending.setdefault(key, []).append(item)
    return pending


def add_saved_metrics(run_dir, targets):
    """Join only displayed entries. Apply nothing from an unreadable or partial table."""
    from .splice_recommendations import finite_number
    from .tile_stream import TileReadError, read_rows

    sources = (
        ("steric_tiling", ("tiling", "scored_tiles.json")),
        ("gapmer_tiling", ("gapmer_tiling", "gapmer_scored_uniqueness.json")),
    )
    for kind, filename in sources:
        pending = _missing_metrics(targets, kind)
        if not pending:
            continue
        path = _run_path(run_dir, *filename)
        if not path.is_file():
            continue
        matches = {}
        try:
            for row in read_rows(path, {}):
                key = _metric_key(row, "Start", "End", "Sequence")
                if key not in pending:
                    continue
                # Keep the final row for duplicate keys, just as the original index did.
                matches[key] = {dest: row[source] for dest, source in _SAVED_METRICS if source in row}
        except TileReadError:
            continue
        for key, values in matches.items():
            for field, raw in values.items():
                number = finite_number(raw)
                if number is None:
                    continue
                if field == "isoform_uniqueness_count":
                    if not number.is_integer():
                        continue
                    number = _optional_int(raw)
                    if number is None:
                        continue
                for item in pending[key]:
                    item.setdefault(field, number)


def _optional_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _summary_text(value: Any) -> str:
    return str(value or "").strip()


def _summary_rel_path(value: Any, run_dir: str) -> str:
    text = _summary_text(value)
    if not text:
        return ""
    path = Path(text).expanduser()
    run_path = Path(run_dir).expanduser()
    try:
        return path.relative_to(run_path).as_posix()
    except Exception:
        pass
    if path.is_absolute():
        try:
            return path.relative_to(run_path).as_posix()
        except Exception:
            pass
        try:
            resolved_run = run_path.resolve()
            return path.resolve().relative_to(resolved_run).as_posix()
        except Exception:
            pass
    run_name = run_path.name
    if run_name:
        parts = path.parts
        if run_name in parts:
            idx = parts.index(run_name)
            if idx + 1 < len(parts):
                return Path(*parts[idx + 1:]).as_posix()
    if "/runs/" in text:
        suffix = text.split("/runs/", 1)[1]
        parts = suffix.split("/", 1)
        if len(parts) == 2:
            return parts[1]
    return text


def _summary_sanitize_paths(markdown_text: str, run_dir: str) -> str:
    text = str(markdown_text or "")
    if not text:
        return ""
    run_path = Path(run_dir).expanduser()
    candidates: List[str] = []
    for candidate in (run_path, run_path.resolve() if run_path.exists() else None):
        if candidate is None:
            continue
        candidate_text = str(candidate)
        if candidate_text and candidate_text not in candidates:
            candidates.append(candidate_text)
    for root_text in sorted(candidates, key=len, reverse=True):
        text = text.replace(root_text + "/", "")
        text = text.replace(root_text, ".")
    run_name = run_path.name
    if run_name:
        text = text.replace(f"runs/{run_name}/", "")
        text = text.replace(f"runs/{run_name}", ".")
    return text


def _summary_detail_markdown(markdown_text: str) -> str:
    text = str(markdown_text or "").strip()
    if not text:
        return ""
    if text.startswith("# Run Output Summary"):
        marker = "\n## Detailed Response\n"
        if marker in text:
            return text.rsplit(marker, 1)[1].strip()
        return ""
    return text


def _summary_run_request(run_dir: str) -> str:
    request_path = _run_path(run_dir, "request.txt")
    if not request_path.exists():
        return ""
    try:
        return request_path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return ""


def _summary_fmt_float(value: Any, digits: int = 4) -> str:
    from .splice_recommendations import finite_number
    numeric = finite_number(value)
    return f"{numeric:.{digits}f}" if numeric is not None else "NA"


def _summary_candidate_name(row: Dict[str, Any]) -> str:
    return _summary_text(row.get("name") or row.get("Name") or row.get("aso_id") or row.get("id"))


def _summary_candidate_sequence(row: Dict[str, Any]) -> str:
    return _summary_text(
        row.get("sequence")
        or row.get("provided_input_sequence")
        or row.get("Sequence")
        or row.get("comparison_sequence")
    )


def _summary_candidate_rank(row: Dict[str, Any]) -> int:
    rank = _optional_int(row.get("selection_rank"))
    return int(rank) if rank is not None else 10**9


def _summary_offtarget_count(row: Dict[str, Any]) -> Optional[int]:
    """Distinct gene counts only; exact loci and repeat loci are different units."""
    for key in ("off_target_gene_count", "Times_mapped_off_target_genes", "times_mapped_off_target_genes"):
        value = _optional_int(row.get(key))
        if value is not None:
            return int(value)
    if row.get("off_target_exact_count_unit") == "genes":
        for key in ("Off_target_exact_count", "off_target_exact_count"):
            value = _optional_int(row.get(key))
            if value is not None:
                return int(value)
    return None


def _summary_isoform_hit_count(row: Dict[str, Any]) -> Optional[int]:
    for key in ("isoform_uniqueness_count", "isoform_hit_count"):
        value = _optional_int(row.get(key))
        if value is not None:
            return int(value)
    return None


def _summary_ranked_rows(rows: List[Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    candidates = [row for row in rows if isinstance(row, dict) and _summary_candidate_sequence(row)]
    return sorted(
        candidates,
        key=lambda row: (
            _summary_candidate_rank(row),
            _summary_offtarget_count(row) if _summary_offtarget_count(row) is not None else 10**9,
            _summary_candidate_name(row),
        ),
    )[:limit]


def _summary_candidate_table(rows: List[Dict[str, Any]]) -> List[str]:
    if not rows:
        return []
    lines = [
        "| rank | ASO/candidate | sequence | isoform score class | isoform score | matched / catalog isoforms | coverage fraction | off-target genes |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        rank = _summary_candidate_rank(row)
        off_count = _summary_offtarget_count(row)
        isoform_hits = _summary_isoform_hit_count(row)
        lines.append(
            f"| {rank if rank != 10**9 else 'NA'} | {_summary_candidate_name(row) or 'candidate'} | "
            f"{_summary_candidate_sequence(row)} | {row.get('isoform_uniqueness_class') or 'unknown'} | "
            f"{_summary_fmt_float(row.get('isoform_uniqueness_score'))} | "
            f"{isoform_hits if isoform_hits is not None else 'NA'} / {row.get('isoform_catalog_size') if row.get('isoform_catalog_size') is not None else 'NA'} | "
            f"{_summary_fmt_float(row.get('isoform_coverage_fraction'))} | "
            f"{off_count if off_count is not None else 'NA'} |"
        )
    return lines


_SPLICE_DELTA_KEYS = (
    "delta_inclusion_deletion",
    "delta_inclusion_replacement",
    "delta_deletion",
    "delta_replacement",
    "primary_delta_deletion",
    "primary_delta_replacement",
    "selected_delta_deletion",
    "selected_delta_replacement",
)


def _summary_primary_delta(value: Any) -> Optional[float]:
    from .splice_recommendations import finite_number
    items = value.split(",") if isinstance(value, str) else value if isinstance(value, list) else [value]
    parsed = (finite_number(item) for item in items)
    return max((item for item in parsed if item is not None), key=abs, default=None)


def _summary_effect_size_label(delta: Optional[float]) -> str:
    if delta is None:
        return "unknown"
    magnitude = abs(float(delta))
    if magnitude >= 0.8:
        return "very strong"
    if magnitude >= 0.5:
        return "strong"
    if magnitude >= 0.2:
        return "moderate"
    if magnitude >= 0.05:
        return "weak"
    return "negligible"


def _summary_unique_text_items(items: Any, limit: int = 12) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    if not isinstance(items, list):
        return out
    for item in items:
        text = _summary_text(item)
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def _summary_markdown_answer_lead(markdown_text: str) -> str:
    collected: List[str] = []
    started = False
    for raw in str(markdown_text or "").splitlines():
        line = raw.strip()
        if not started:
            if line.startswith("# "):
                started = True
            continue
        if line.startswith("#"):
            break
        if not line:
            if collected:
                break
            continue
        collected.append(line)
        if len(" ".join(collected)) >= 120:
            break
    return " ".join(collected).strip()


def _summary_splice_lookup(row: Dict[str, Any], key: str) -> Any:
    if row.get(key) not in (None, "", [], {}):
        return row.get(key)
    summary = row.get("splice_eval_summary") if isinstance(row.get("splice_eval_summary"), dict) else {}
    return summary.get(key)


def _summary_splice_delta(row: Dict[str, Any], key: str) -> Optional[float]:
    from .splice_prediction_records import explicitly_unscored
    if explicitly_unscored(_summary_splice_lookup(row, "splice_eval_status")):
        return None
    if key in {"delta_deletion", "delta_replacement"}:
        sites = _summary_splice_lookup(row, "splice_site_deltas")
        if isinstance(sites, list) and sites and all(
            isinstance(site, dict) and explicitly_unscored(site.get("evaluation_status")) for site in sites
        ):
            return None
    return _summary_primary_delta(_summary_splice_lookup(row, key))


def _summary_row_has_splice_score(row: Dict[str, Any]) -> bool:
    return any(_summary_splice_delta(row, key) is not None for key in _SPLICE_DELTA_KEYS)


def _summary_row_skip_delta(row: Dict[str, Any]) -> Optional[float]:
    return _summary_row_skip_measurement(row)[1]


def _summary_row_skip_measurement(row: Dict[str, Any]) -> Tuple[Optional[str], Optional[float]]:
    present = [(key, _summary_splice_delta(row, key)) for key in _SPLICE_DELTA_KEYS]
    present = [(key, value) for key, value in present if value is not None]
    return min(present, key=lambda item: item[1]) if present else (None, None)


def _summary_splice_site_label(row: Dict[str, Any]) -> str:
    for key in ("primary_label", "selected_label", "delta_names", "nearest_splice_site_label", "shared_context_label"):
        value = _summary_text(_summary_splice_lookup(row, key))
        if value:
            return value
    return ""


def _summary_genomic_span_text(row: Dict[str, Any]) -> str:
    span = row.get("genomic_span") if isinstance(row.get("genomic_span"), dict) else {}
    if not span:
        hits = row.get("mapping_hits") if isinstance(row.get("mapping_hits"), list) else []
        first_hit = hits[0] if hits and isinstance(hits[0], dict) else {}
        span = first_hit.get("genomic_span") if isinstance(first_hit.get("genomic_span"), dict) else {}
    chrom = span.get("chrom") or span.get("Chrom") or span.get("chr")
    start = span.get("start") if span.get("start") not in (None, "", [], {}) else span.get("Start")
    end = span.get("end") if span.get("end") not in (None, "", [], {}) else span.get("End")
    if chrom in (None, "", [], {}) or start in (None, "", [], {}) or end in (None, "", [], {}):
        return ""
    chrom_text = str(chrom)
    if not chrom_text.lower().startswith("chr"):
        chrom_text = f"chr{chrom_text}"
    return f"{chrom_text}:{start}–{end}"


def _summary_splice_rows_from_payload(payload: Dict[str, Any], run_dir: str) -> List[Dict[str, Any]]:
    """Use only the delivered evaluation's rows, preserving each input identity.

    A parent run can hold several evaluations of the same physical ASO at
    different requested sites. Name/sequence equality cannot bind their score
    or skip status to this evaluation. Missing fields stay unrecorded.
    """
    provided = payload.get("provided_asos")
    return [row for row in provided if isinstance(row, dict)] if isinstance(provided, list) else []


def _summary_top_splice_rows(rows: List[Dict[str, Any]], limit: int = 6) -> List[Dict[str, Any]]:
    candidates = [row for row in rows if _summary_row_has_splice_score(row)
                  and _summary_splice_lookup(row, "parameter_filter_status") in (None, "retained")]
    if not candidates:
        return []
    return sorted(candidates, key=lambda row: (_summary_row_skip_delta(row) if _summary_row_skip_delta(row) is not None else 0.0))[:limit]


def _summary_splice_table(rows: List[Dict[str, Any]]) -> List[str]:
    if not rows:
        return []
    lines = [
        "| ASO | splice site | delta_deletion | delta_replacement | delta_inclusion_deletion | delta_inclusion_replacement |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {_summary_candidate_name(row) or 'candidate'} | {_summary_splice_site_label(row) or 'NA'} | "
            f"{_summary_fmt_float(_summary_splice_delta(row, 'delta_deletion'), digits=6)} | "
            f"{_summary_fmt_float(_summary_splice_delta(row, 'delta_replacement'), digits=6)} | "
            f"{_summary_fmt_float(_summary_splice_delta(row, 'delta_inclusion_deletion'), digits=6)} | "
            f"{_summary_fmt_float(_summary_splice_delta(row, 'delta_inclusion_replacement'), digits=6)} |"
        )
    return lines
