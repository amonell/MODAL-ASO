"""Decode user-supplied entries from structured text and tables."""

import csv
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import artifacts as file_inventory, runtime as runtime_services
from aso_agents.delimited_tables import csv_field_capacity
from aso_agents.input_rows import (
    assign_input_row_ids, reconcile_file_expansions, reconcile_file_row_references,
)
from aso_agents.sequence_orientation import interpret_orientation, SEQUENCE_ROLES


def _normalize_aso_sequence(value: Any) -> Dict[str, Any]:
    raw = str(value or "").strip()
    compact = re.sub(r"[\s\-]+", "", raw).upper().replace("U", "T")
    invalid = sorted({ch for ch in compact if ch not in {"A", "C", "G", "T", "N"}})
    parse_mode = "plain_sequence"
    if raw and invalid and any(marker in raw.upper() for marker in ("/", "*", "MOE", "LNA", "PMO", "PS", "2OM", "2MOE", "RNA", "DNA")):
        extracted = file_inventory._extract_bases_from_annotated_aso(raw)
        if extracted:
            compact = extracted
            invalid = sorted({ch for ch in compact if ch not in {"A", "C", "G", "T", "N"}})
            parse_mode = "annotated_sequence"
    valid = bool(compact) and not invalid
    gc_count = sum(1 for ch in compact if ch in {"G", "C"})
    length = len(compact)
    gc_fraction = round(gc_count / length, 4) if length else None
    return {
        "raw_sequence": raw,
        "sequence": compact,
        "length": length,
        "gc_fraction": gc_fraction,
        "valid_bases": valid,
        "invalid_bases": invalid,
        "sequence_parse_mode": parse_mode,
    }


_PROVIDED_ASO_FILE_FIELDS: Tuple[str, ...] = (
    "provided_aso_files",
    "provided_aso_file",
    "aso_files",
    "aso_file",
    "aso_table",
    "aso_tables",
    "provided_aso_table",
    "provided_aso_tables",
)
_PROVIDED_ASO_TABLE_SUFFIXES: Set[str] = {".csv", ".tsv", ".txt", ".tab", ".json"}
_PROVIDED_ASO_FILE_CACHE: Dict[Tuple[str, float, int], List[Dict[str, Any]]] = {}
_ASO_SEQUENCE_COLUMN_KEYS: Set[str] = {
    "sequence",
    "seq",
    "aso_sequence",
    "oligo_sequence",
    "oligonucleotide_sequence",
    "target_sequence",
    "target_site_sequence",
    "bases",
}
_ASO_NAME_COLUMN_KEYS: Set[str] = {
    "name",
    "id",
    "aso_id",
    "aso_name",
    "oligo_id",
    "oligo_name",
    "identifier",
    "candidate_id",
    "molecule_id",
}
_ASO_CHEMISTRY_COLUMN_KEYS: Set[str] = {
    "chemistry",
    "chem",
    "modification",
    "modifications",
    "chemistry_string",
    "modified_sequence",
    "synthesis",
    "idt",
    "intended_chemistry",
}


def _normalize_aso_table_column_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _aso_sequence_candidate_score(value: Any) -> int:
    payload = _normalize_aso_sequence(value)
    if not payload.get("valid_bases") or int(payload.get("length") or 0) < 8:
        return 0
    raw = str(value or "").strip().upper().replace("U", "T")
    plain = bool(raw) and all(ch in {"A", "C", "G", "T", "N"} for ch in raw)
    return 3 if plain else 1


def _looks_like_aso_table_file_ref(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    path = Path(text).expanduser()
    if path.suffix.lower() in _PROVIDED_ASO_TABLE_SUFFIXES:
        return True
    if path.is_absolute():
        return path.exists() and path.is_file()
    repo_path = (runtime_services._repo_root() / path).resolve()
    return repo_path.exists() and repo_path.is_file()


def _provided_aso_file_path_from_spec(spec: Any) -> str:
    if isinstance(spec, dict):
        for key in ("path", "file", "file_path", "csv_path", "tsv_path", "txt_path", "source", "ref", "uri"):
            value = spec.get(key)
            if value not in (None, "", [], {}):
                return str(value).strip()
        return ""
    return str(spec or "").strip()


def _normalize_provided_aso_file_specs(value: Any) -> List[Any]:
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, list):
        return []
    return [deepcopy(item) for item in value if item not in (None, "", [], {})]


def _collect_provided_aso_file_specs(request_envelope: Dict[str, Any]) -> List[Any]:
    specs: List[Any] = []
    seen: Set[str] = set()

    def _add(spec: Any) -> None:
        path_text = _provided_aso_file_path_from_spec(spec)
        if not path_text or path_text in seen:
            return
        seen.add(path_text)
        specs.append(deepcopy(spec))

    for field in _PROVIDED_ASO_FILE_FIELDS:
        for spec in _normalize_provided_aso_file_specs(request_envelope.get(field)):
            _add(spec)

    provided = request_envelope.get("provided_asos")
    provided_items = provided if isinstance(provided, list) else [provided] if isinstance(provided, (str, dict)) else []
    for item in provided_items:
        if isinstance(item, dict):
            has_sequence = any(item.get(key) not in (None, "", [], {}) for key in ("sequence", "aso_sequence", "oligo_sequence", "target_sequence"))
            if not has_sequence and _provided_aso_file_path_from_spec(item):
                _add(item)
        elif isinstance(item, str) and _looks_like_aso_table_file_ref(item):
            _add(item)

    artifact_refs = request_envelope.get("artifact_refs")
    artifact_items = artifact_refs if isinstance(artifact_refs, list) else [artifact_refs] if isinstance(artifact_refs, (str, dict)) else []
    for item in artifact_items:
        artifact_type = ""
        role = ""
        if isinstance(item, dict):
            artifact_type = str(item.get("artifact_type") or item.get("type") or "").strip().lower()
            role = str(item.get("role") or item.get("source_kind") or "").strip().lower()
        path_text = _provided_aso_file_path_from_spec(item)
        if not path_text:
            continue
        # A file extension or sequence-looking content is not an input role.
        # In particular, references and manifests must not become observations.
        panel_roles = {"provided_asos", "provided_aso_set", "provided_aso_file",
                       "submitted_sets_csv", "submitted_aso_sets", "submitted_aso_set",
                       "aso_set", "aso_panel", "aso_table", "oligo_set", "oligo_panel",
                       "oligo_table", "candidate_asos"}
        if artifact_type in panel_roles or role in panel_roles:
            _add(item)

    return specs


def _provided_aso_file_path(spec: Any) -> Optional[Path]:
    path_text = _provided_aso_file_path_from_spec(spec)
    if not path_text:
        return None
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = (runtime_services._repo_root() / path).resolve()
    try:
        if path.exists() and path.is_file():
            return path
    except OSError:
        return None
    return None


def _header_looks_like_aso_table_header(fields: List[str]) -> bool:
    normalized = [_normalize_aso_table_column_key(field) for field in fields]
    known = _ASO_SEQUENCE_COLUMN_KEYS | _ASO_NAME_COLUMN_KEYS | _ASO_CHEMISTRY_COLUMN_KEYS
    if any(key in known for key in normalized):
        return True
    return any("sequence" in key or "chem" in key or key in {"aso", "oligo"} for key in normalized)


def _infer_aso_row_columns(fields: List[str]) -> Dict[str, int]:
    best_idx = -1
    best_score = 0
    for idx, value in enumerate(fields):
        score = _aso_sequence_candidate_score(value)
        if score > best_score:
            best_idx = idx
            best_score = score
    if best_idx < 0:
        return {}

    result: Dict[str, int] = {"sequence": best_idx}
    for idx, value in enumerate(fields):
        if idx == best_idx:
            continue
        text = str(value or "").strip()
        if not text:
            continue
        if "name" not in result and idx < best_idx and _aso_sequence_candidate_score(text) == 0:
            result["name"] = idx
        upper = text.upper()
        if "chemistry" not in result and any(marker in upper for marker in ("/", "*", "MOE", "LNA", "PMO", "PS", "2OM", "2MOE")):
            result["chemistry"] = idx
    if "name" not in result:
        for idx, value in enumerate(fields):
            if idx == best_idx:
                continue
            text = str(value or "").strip()
            if text and _aso_sequence_candidate_score(text) == 0:
                result["name"] = idx
                break
    return result


def _headered_aso_row_columns(headers: List[str], fields: List[str]) -> Dict[str, int]:
    keys = [_normalize_aso_table_column_key(header) for header in headers]

    def _find(candidates: Set[str]) -> Optional[int]:
        for idx, key in enumerate(keys):
            if key in candidates:
                return idx
        return None

    columns: Dict[str, int] = {}
    sequence_idx = _find(_ASO_SEQUENCE_COLUMN_KEYS)
    name_idx = _find(_ASO_NAME_COLUMN_KEYS)
    chemistry_idx = _find(_ASO_CHEMISTRY_COLUMN_KEYS)
    if sequence_idx is None:
        inferred = _infer_aso_row_columns(fields)
        sequence_idx = inferred.get("sequence")
    if sequence_idx is not None:
        columns["sequence"] = sequence_idx
    if name_idx is not None:
        columns["name"] = name_idx
    if chemistry_idx is not None:
        columns["chemistry"] = chemistry_idx
    role_idx = _find({"sequence_role"})
    if role_idx is not None:
        columns["sequence_role"] = role_idx
    return columns


def _safe_field(fields: List[str], idx: Optional[int]) -> str:
    if idx is None or idx < 0 or idx >= len(fields):
        return ""
    return str(fields[idx] or "").strip()


def _provided_aso_entry_from_fields(
    *,
    fields: List[str],
    headers: Optional[List[str]],
    source_path: Path,
    source_row: int,
) -> Optional[Dict[str, Any]]:
    if not fields:
        return None
    columns = (
        _headered_aso_row_columns(headers, fields)
        if headers
        else _infer_aso_row_columns(fields)
    )
    sequence_idx = columns.get("sequence")
    sequence = _safe_field(fields, sequence_idx)
    seq_payload = _normalize_aso_sequence(sequence)
    if not seq_payload.get("valid_bases") or int(seq_payload.get("length") or 0) < 8:
        return None
    name = _safe_field(fields, columns.get("name")) or f"{source_path.stem}_row_{source_row}"
    chemistry = _safe_field(fields, columns.get("chemistry"))
    metadata: Dict[str, Any] = {}
    if headers:
        for idx, header in enumerate(headers):
            if idx >= len(fields) or idx in {columns.get("sequence"), columns.get("name"), columns.get("chemistry")}:
                continue
            header_text = str(header or "").strip()
            if header_text:
                metadata[header_text] = fields[idx]
    entry = {
        "name": name,
        "sequence": sequence,
        "chemistry": chemistry or None,
        "source_file": str(source_path),
        "source_row": source_row,
        "input_metadata": metadata or None,
    }
    role = _safe_field(fields, columns.get("sequence_role"))
    if role:
        entry["sequence_role"] = role
    elif headers and sequence_idx is not None:
        selected_header = _normalize_aso_table_column_key(headers[sequence_idx])
        if selected_header in {"aso_sequence", "oligo_sequence"}:
            entry["sequence_role"] = "antisense_oligo_sequence"
        elif selected_header in {"target_sequence", "target_site_sequence"}:
            entry["sequence_role"] = "target_site_sequence"
    return entry


def _read_provided_aso_json_file(path: Path) -> List[Dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = []
        for key in ("provided_asos", "asos", "rows", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                items = value
                break
    else:
        items = []
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        row = dict(item)
        # Physical source identity belongs to ingestion, not generated JSON fields.
        for field, value in (("source_file", str(path)), ("source_row", idx)):
            if row.get(field) not in (None, value):
                metadata = dict(row.get("input_metadata") or {})
                metadata["declared_" + field] = row[field]
                row["input_metadata"] = metadata
            row[field] = value
        rows.append(row)
    return rows


def _read_provided_aso_delimited_file(path: Path) -> List[Dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception:
        return []
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    sample = "\n".join(lines[:20])
    delimiter: Optional[str]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,;")
        delimiter = dialect.delimiter
    except Exception:
        delimiter = "\t" if any("\t" in line for line in lines[:10]) else "," if any("," in line for line in lines[:10]) else None
    if delimiter:
        with csv_field_capacity(len(text)):
            reader_rows = list(csv.reader(lines, delimiter=delimiter))
    else:
        reader_rows = [line.split() for line in lines]
    reader_rows = [[str(field or "").strip() for field in row] for row in reader_rows if any(str(field or "").strip() for field in row)]
    if not reader_rows:
        return []
    headers: Optional[List[str]] = None
    data_rows = reader_rows
    if _header_looks_like_aso_table_header(reader_rows[0]):
        headers = reader_rows[0]
        data_rows = reader_rows[1:]
    rows: List[Dict[str, Any]] = []
    offset = 2 if headers else 1
    for idx, fields in enumerate(data_rows, start=offset):
        row = _provided_aso_entry_from_fields(
            fields=fields,
            headers=headers,
            source_path=path,
            source_row=idx,
        )
        if row:
            rows.append(row)
    return rows


def _read_provided_asos_from_file(path: Path) -> List[Dict[str, Any]]:
    try:
        stat = path.stat()
    except OSError:
        return []
    cache_key = (str(path.resolve()), float(stat.st_mtime), int(stat.st_size))
    cached = _PROVIDED_ASO_FILE_CACHE.get(cache_key)
    if cached is not None:
        return deepcopy(cached)
    if path.suffix.lower() == ".json":
        rows = _read_provided_aso_json_file(path)
    else:
        rows = _read_provided_aso_delimited_file(path)
    _PROVIDED_ASO_FILE_CACHE[cache_key] = deepcopy(rows)
    return rows


def _load_provided_asos_from_files(request_envelope: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_paths: Set[Path] = set()
    for spec in _collect_provided_aso_file_specs(request_envelope):
        path = _provided_aso_file_path(spec)
        if path is None or path.resolve() in seen_paths:
            continue
        path = path.resolve()
        seen_paths.add(path)
        rows.extend(_read_provided_asos_from_file(path))
    return rows


def _normalize_provided_asos(
    request_envelope: Dict[str, Any], *, include_file_rows: bool = True,
) -> List[Dict[str, Any]]:
    provided = request_envelope.get("provided_asos")
    if isinstance(provided, (str, dict)):
        provided = [provided]
    if not isinstance(provided, list):
        provided = []
    file_rows = _load_provided_asos_from_files(request_envelope) if include_file_rows else []
    normalized: List[Dict[str, Any]] = []
    inline_items: List[Any] = []
    for item in provided:
        if isinstance(item, dict):
            has_sequence = any(
                item.get(key) not in (None, "", [], {})
                for key in ("sequence", "aso_sequence", "oligo_sequence", "target_sequence", "Sequence", "seq")
            )
            if not has_sequence and _provided_aso_file_path_from_spec(item):
                continue
        elif isinstance(item, str) and _looks_like_aso_table_file_ref(item):
            continue
        inline_items.append(item)

    file_rows, inline_items = reconcile_file_row_references(
        file_rows, inline_items, lambda value: _normalize_aso_sequence(value)['valid_bases'],
        request_text=request_envelope.get("request_text"))
    for idx, item in enumerate(file_rows + inline_items, start=1):
        if isinstance(item, dict):
            base = dict(item)
            sequence_value = (
                base.get("sequence")
                or base.get("aso_sequence")
                or base.get("oligo_sequence")
                or base.get("target_sequence")
                or base.get("Sequence")
                or base.get("seq")
                or ""
            )
            seq_payload = _normalize_aso_sequence(sequence_value)
            name = str(base.get("name") or base.get("id") or base.get("aso_id") or base.get("Name") or f"provided_aso_{idx:02d}").strip()
            entry = {
                "aso_id": name or f"provided_aso_{idx:02d}",
                "name": name or f"provided_aso_{idx:02d}",
                "source": "provided",
                "chemistry": str(base.get("chemistry") or base.get("Chemistry") or "").strip() or None,
                "platform": str(base.get("platform") or base.get("Platform") or "").strip() or None,
                "notes": str(base.get("notes") or base.get("Notes") or "").strip() or None,
                **seq_payload,
            }
            # Preserve explicit row roles independently of mapping outcomes.
            # A task-wide declaration applies only to rows without their own
            # declaration; chemistry is a weaker, legacy input-role hint.
            target_string_was_selected = (
                base.get("target_sequence") not in (None, "", [], {})
                and all(base.get(key) in (None, "", [], {}) for key in (
                    "sequence", "aso_sequence", "oligo_sequence", "Sequence", "seq",
                ))
            )
            if target_string_was_selected:
                entry["declared_sequence_role"] = "target_site_sequence"
            elif any(base.get(key) not in (None, "", [], {}) for key in ("aso_sequence", "oligo_sequence")):
                entry["declared_sequence_role"] = "antisense_oligo_sequence"
            if base.get("sequence_role") in SEQUENCE_ROLES:
                entry["declared_sequence_role"] = base["sequence_role"]
            if "declared_sequence_role" in entry:
                entry["sequence_role_source"] = "supplied_row"
            for field in ("source_file", "source_row", "input_metadata", "input_origin", "input_reconciliation"):
                if base.get(field) not in (None, "", [], {}):
                    entry[field] = deepcopy(base.get(field))
            identity_keys = {"name", "id", "aso_id", "Name", "sequence", "aso_sequence",
                "oligo_sequence", "target_sequence", "Sequence", "seq", "chemistry", "Chemistry",
                "platform", "Platform", "notes", "Notes", "source_file", "source_row",
                "input_metadata", "input_origin", "input_row_id", "input_reconciliation", "sequence_role"}
            extra_metadata = {k: deepcopy(v) for k, v in base.items() if k not in identity_keys}
            if extra_metadata:
                entry["input_metadata"] = {**extra_metadata, **(entry.get("input_metadata") or {})}
            normalized.append(entry)
        else:
            seq_payload = _normalize_aso_sequence(item)
            normalized.append(
                {
                    "aso_id": f"provided_aso_{idx:02d}",
                    "name": f"provided_aso_{idx:02d}",
                    "source": "provided",
                    "chemistry": None,
                    "platform": None,
                    "notes": None,
                    **seq_payload,
                }
            )
    normalized = reconcile_file_expansions(normalized, len(file_rows), request_envelope.get("request_text"))
    assign_input_row_ids(normalized)
    for entry in normalized:
        shared_role = request_envelope.get("provided_sequence_role")
        if "declared_sequence_role" not in entry:
            if shared_role in SEQUENCE_ROLES:
                entry["declared_sequence_role"] = shared_role
                entry["sequence_role_source"] = "task_context"
            elif entry.get("chemistry") or entry.get("platform"):
                entry["declared_sequence_role"] = "antisense_oligo_sequence"
                entry["sequence_role_source"] = "supplied_row_chemistry"
        sequence = str(entry.get("sequence") or "")
        entry["reverse_complement_sequence"] = file_inventory._dna_reverse_complement(sequence) if sequence else ""
        entry["comparison_sequence"] = (
            entry["reverse_complement_sequence"]
            if entry.get("declared_sequence_role") == "antisense_oligo_sequence" else sequence
        )
    return normalized


def _entry_sequence_variants(entry: Dict[str, Any]) -> List[Dict[str, str]]:
    variants: List[Dict[str, str]] = []
    seen: Set[str] = set()

    def _push(sequence: Any, orientation: str) -> None:
        normalized = _normalize_aso_sequence(sequence).get("sequence")
        sequence_text = str(normalized or "").strip().upper()
        if not sequence_text or sequence_text in seen:
            return
        seen.add(sequence_text)
        variants.append({"sequence": sequence_text, "orientation": orientation})

    _push(entry.get("comparison_sequence"), "comparison_sequence")
    _push(entry.get("normalized_sequence"), "normalized_sequence")
    _push(entry.get("sequence"), "input_sequence")
    _push(entry.get("reverse_complement_sequence"), "reverse_complement")
    return variants


def _match_entry_against_sequence_set(
    entry: Dict[str, Any],
    sequence_set: Set[str],
) -> Dict[str, Any]:
    for variant in _entry_sequence_variants(entry):
        if variant["sequence"] in sequence_set:
            return {
                "matched": True,
                "matched_sequence": variant["sequence"],
                "match_orientation": variant["orientation"],
            }
    return {"matched": False, "matched_sequence": "", "match_orientation": ""}


def _display_match_orientation(
    input_sequence: Any,
    matched_sequence: Any,
    raw_orientation: Any,
) -> str:
    input_text = str(input_sequence or "").strip().upper()
    matched_text = str(matched_sequence or "").strip().upper()
    orientation = str(raw_orientation or "").strip().lower()
    if input_text and matched_text and input_text != matched_text and file_inventory._dna_reverse_complement(input_text) == matched_text:
        return "reverse_complement"
    return orientation


def _provided_aso_orientation_interpretation(entry: Dict[str, Any]) -> Dict[str, Any]:
    return interpret_orientation(entry)


def _provided_aso_orientation_markdown(payload: Dict[str, Any]) -> str:
    provided_asos = payload.get("provided_asos") if isinstance(payload.get("provided_asos"), list) else []
    lines: List[str] = []
    for entry in provided_asos:
        if not isinstance(entry, dict):
            continue
        orientation = entry.get("orientation_interpretation")
        if not isinstance(orientation, dict) or not orientation:
            continue
        name = str(entry.get("name") or entry.get("aso_id") or "provided ASO").strip()
        role = str(orientation.get("provided_sequence_role") or "").strip()
        input_sequence = str(orientation.get("input_sequence") or "").strip()
        target_sequence = str(orientation.get("matched_target_sequence") or "").strip()
        antisense_sequence = str(orientation.get("synthesized_antisense_sequence") or "").strip()
        note = str(orientation.get("interpretation_note") or "").strip()
        if not input_sequence or not target_sequence:
            continue
        role_text = role.replace("_", " ") if role else "unknown orientation"
        line = (
            f"- `{name}` input `{input_sequence}` is interpreted as `{role_text}`; "
            f"transcript-oriented target site `{target_sequence}`"
        )
        if antisense_sequence:
            line += f"; synthesized antisense sequence `{antisense_sequence}`"
        line += "."
        if note:
            line += f" {note}"
        lines.append(line)
    if not lines:
        return ""
    return "\n".join(["## Sequence Orientation", *lines]).strip()


def _provided_aso_reference_metrics_markdown(payload: Dict[str, Any]) -> str:
    """Render measured molecule and alignment annotations before prose assessment."""
    entries = payload.get("provided_asos") if isinstance(payload.get("provided_asos"), list) else []
    lines: List[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or entry.get("aso_id") or "provided ASO").strip()
        maximum = entry.get("maximum_homopolymer_run_nt")
        membership = entry.get("principal_reference_exon_membership")
        if not isinstance(membership, dict):
            membership = {}
        fragments = []
        if isinstance(maximum, int):
            fragments.append(f"maximum homopolymer run {maximum} nt")
        if membership.get("status") == "resolved":
            exons = membership.get("exons") if isinstance(membership.get("exons"), list) else []
            ordinals = [str(item.get("transcript_exon_ordinal")) for item in exons
                        if isinstance(item, dict) and item.get("transcript_exon_ordinal") is not None]
            if ordinals:
                mismatch = int(membership.get("alignment_mismatches") or 0)
                fragments.append(
                    f"principal {'exact' if mismatch == 0 else f'{mismatch}-mismatch'} antisense alignment "
                    f"on transcript `{membership.get('transcript_id')}` overlaps annotated exon ordinal(s) {', '.join(ordinals)}"
                )
        elif membership.get("reason"):
            fragments.append(f"exon assignment unmeasured ({membership['reason']})")
        if fragments:
            lines.append(f"- `{name}`: {'; '.join(fragments)}.")
    return "\n".join(["## Supplied-Molecule Reference Checks", *lines]).strip() if lines else ""
