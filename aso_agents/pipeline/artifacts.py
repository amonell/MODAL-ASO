"""Inventory submitted files, tables and directories with bounded previews."""

import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import artifact_paths as input_paths, runtime as runtime_services, state as run_state
from aso_agents.delimited_tables import open_table
from aso_agents.file_clarification import input_access_question
from aso_agents.report_inventories import comparison_rows
from aso_agents.run_layout import is_controller_rel


def _resolve_artifact_ref_paths(request_envelope: Dict[str, Any]) -> List[str]:
    refs = request_envelope.get("artifact_refs")
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list):
        return []
    resolved: List[str] = []
    seen: Set[str] = set()
    for item in refs:
        if isinstance(item, dict):
            raw = item.get("path") or item.get("run_dir") or item.get("ref")
        else:
            raw = item
        path = str(raw or "").strip()
        if not path or path in seen:
            continue
        seen.add(path)
        resolved.append(path)
    return resolved


def _artifact_ref_availability(refs: List[str]) -> Dict[str, List[str]]:
    usable: List[str] = []
    missing_local: List[str] = []
    for ref in refs:
        text = str(ref or "").strip()
        if not text:
            continue
        if not input_paths._artifact_ref_is_local_path(text):
            usable.append(text)
            continue
        path = input_paths._artifact_ref_path(text)
        if path.exists():
            usable.append(text)
        else:
            missing_local.append(str(path))
    return {"usable": usable, "missing_local": missing_local}


def _analysis_local_inputs(context: Dict[str, Any]) -> Dict[Path, bool]:
    """Map each declared local input to whether this task requires its presence."""
    from . import provided_inputs
    inputs: Dict[Path, bool] = {}
    for holder in (context, context.get("structured_goal")):
        if not isinstance(holder, dict):
            continue
        refs = holder.get("artifact_refs") or []
        if not isinstance(refs, list):
            refs = [refs]
        for ref in [*refs, *provided_inputs._collect_provided_aso_file_specs(holder)]:
            raw = provided_inputs._provided_aso_file_path_from_spec(ref)
            if isinstance(ref, dict) and not raw:
                raw = str(ref.get("run_dir") or "").strip()
            if raw and input_paths._artifact_ref_is_local_path(raw):
                path = input_paths._artifact_ref_path(raw)
                required = not isinstance(ref, dict) or ref.get("required") is not False
                inputs[path] = inputs.get(path, False) or required
    return inputs


def _missing_analysis_inputs(context: Dict[str, Any]) -> List[str]:
    missing = []
    for path, required in _analysis_local_inputs(context).items():
        if required and not ((path.is_file() and os.access(path, os.R_OK))
                             or (path.is_dir() and os.access(path, os.R_OK | os.X_OK))):
            missing.append(str(path))
    return missing


def _missing_candidate_tables(context: Dict[str, Any]) -> List[str]:
    """A preview (or another valid file) cannot replace a required source table."""
    from . import provided_inputs
    missing = []
    for ref in provided_inputs._collect_provided_aso_file_specs(context):
        if isinstance(ref, dict) and ref.get("required") is False:
            continue
        raw = provided_inputs._provided_aso_file_path_from_spec(ref)
        if not raw or not input_paths._artifact_ref_is_local_path(raw):
            continue
        path = input_paths._artifact_ref_path(raw)
        if not (path.is_file() and os.access(path, os.R_OK)):
            missing.append(str(path))
    return list(dict.fromkeys(missing))


def _missing_artifact_refs_question(missing_refs: Any = None) -> str:
    return input_access_question(missing_refs or [])


_TEXT_ARTIFACT_SUFFIXES = {
    ".json",
    ".md",
    ".txt",
    ".csv",
    ".tsv",
    ".log",
    ".html",
    ".gb",
    ".gbk",
    ".genbank",
    ".fa",
    ".fasta",
    ".gtf",
    ".gff",
    ".gff3",
    ".bed",
}
_SNAPGENE_ARTIFACT_SUFFIXES = {".dna", ".gb", ".gbk", ".genbank", ".snapgene"}
_ARTIFACT_INDEX_TABLE_SUFFIXES = {".csv", ".tsv", ".tab", ".json", ".xlsx"}
_ARTIFACT_INDEX_MAX_FILES = 400
_ARTIFACT_INDEX_MAX_DEPTH = 8
_ARTIFACT_INDEX_SAMPLE_ROWS = 5
_ARTIFACT_INDEX_ROW_SCAN_LIMIT = 20000
_ARTIFACT_INDEX_MAX_CELL_CHARS = 180
_ARTIFACT_INDEX_EXCLUDED_DIRS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "node_modules",
    "controller",
    "state_snapshots",
}


def _artifact_excerpt(path: Path, max_chars: int = 5000) -> str:
    if path.is_dir():
        entries = sorted(child.name for child in path.iterdir())
        preview = "\n".join(entries[:80])
        if len(entries) > 80:
            preview += f"\n... ({len(entries) - 80} more entries)"
        return preview
    suffix = path.suffix.lower()
    if suffix in _TEXT_ARTIFACT_SUFFIXES:
        try:
            with path.open(encoding="utf-8", errors="replace") as handle:
                text = handle.read(max_chars + 1)
        except Exception as exc:
            return f"<read failed: {exc}>"
        if len(text) > max_chars:
            return text[:max_chars] + "\n... <truncated>"
        return text
    return f"<binary_or_unsupported: {path.name}>"


def _artifact_index_rel_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return path.name


def _artifact_index_clean_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float, bool)):
        return value
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if len(text) > _ARTIFACT_INDEX_MAX_CELL_CHARS:
        return text[:_ARTIFACT_INDEX_MAX_CELL_CHARS] + "... <truncated>"
    return text


def _artifact_index_row_dict(headers: List[str], values: List[Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    for idx, value in enumerate(values):
        header = headers[idx] if idx < len(headers) and headers[idx] else f"column_{idx + 1}"
        row[str(header)] = _artifact_index_clean_cell(value)
    return row


def _artifact_kind(path: Path, rel_path: str = "") -> str:
    name = path.name.lower()
    rel = str(rel_path or path.name).replace("\\", "/").lower()
    suffix = path.suffix.lower()
    if path.is_dir():
        return "directory"
    if name == "report.md":
        return "run_report"
    if name in {"goal_intake_report.html", "report.html"}:
        return "html_report"
    if name == "generated_aso_set.json":
        return "generated_aso_set"
    if name == "generated_filter_trace.json":
        return "filter_trace"
    if name == "request_envelope.json":
        return "request_envelope"
    if name == "goal_intake.json":
        return "goal_intake"
    if name == "structured_goal.json":
        return "structured_goal"
    if name == "task_index.json":
        return "task_index"
    if ".route." in name or rel.startswith("strategy_routes/") or "/strategy_routes/" in rel:
        return "strategy_route_table"
    if "splice" in rel and suffix in _ARTIFACT_INDEX_TABLE_SUFFIXES:
        return "splice_prediction_table"
    if "existing_aso_evaluation" in name or "provided_aso" in rel:
        return "provided_aso_evaluation"
    if "scored_uniqueness" in name or "uniqueness_ranked" in name or "scored_tiles" in name:
        return "ranked_candidate_table"
    if suffix == ".xlsx":
        return "spreadsheet"
    if suffix in {".csv", ".tsv", ".tab"}:
        return "table"
    if suffix == ".json":
        return "json"
    if suffix in {".md", ".txt", ".log"}:
        return "text"
    if suffix in {".html", ".htm"}:
        return "html"
    return "other"


def _artifact_delimited_table_summary(path: Path) -> Dict[str, Any]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    rows_seen = 0
    sample_rows: List[Dict[str, Any]] = []
    headers: List[str] = []
    try:
        with open_table(path, errors="replace") as handle:
            sample_text = handle.read(8192)
            handle.seek(0)
            if path.suffix.lower() not in {".tsv", ".tab"}:
                try:
                    delimiter = csv.Sniffer().sniff(sample_text, delimiters="\t,;").delimiter
                except Exception:
                    delimiter = ","
            reader = csv.reader(handle, delimiter=delimiter)
            first = next(reader, None)
            if first is None:
                return {
                    "table_format": "delimited",
                    "delimiter": delimiter,
                    "row_count": 0,
                    "columns": [],
                    "sample_rows": [],
                }
            headers = [str(item or "").strip() or f"column_{idx + 1}" for idx, item in enumerate(first)]
            for raw_row in reader:
                rows_seen += 1
                if len(sample_rows) < _ARTIFACT_INDEX_SAMPLE_ROWS:
                    sample_rows.append(_artifact_index_row_dict(headers, list(raw_row)))
                if rows_seen >= _ARTIFACT_INDEX_ROW_SCAN_LIMIT:
                    break
    except Exception as exc:
        return {"table_format": "delimited", "error": str(exc)}
    return {
        "table_format": "delimited",
        "delimiter": "\\t" if delimiter == "\t" else delimiter,
        "row_count": rows_seen,
        "row_count_truncated": rows_seen >= _ARTIFACT_INDEX_ROW_SCAN_LIMIT,
        "columns": headers,
        "sample_rows": sample_rows,
    }


def _artifact_json_table_rows(payload: Any) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    metadata: Dict[str, Any] = {}
    if isinstance(payload, dict):
        metadata["top_level_keys"] = sorted(str(key) for key in payload.keys())[:80]
        for key in ("rows", "records", "candidates", "tiles", "results", "data"):
            rows = payload.get(key)
            if isinstance(rows, list):
                return [dict(row) for row in rows if isinstance(row, dict)], key, metadata
        return [], "", metadata
    if isinstance(payload, list):
        return [dict(row) for row in payload if isinstance(row, dict)], "<root>", metadata
    return [], "", metadata


def _artifact_json_summary(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return {"table_format": "json", "error": str(exc)}
    rows, container_key, metadata = _artifact_json_table_rows(payload)
    columns: List[str] = []
    seen: Set[str] = set()
    for row in rows[:100]:
        for key in row.keys():
            text = str(key)
            if text not in seen:
                seen.add(text)
                columns.append(text)
    sample_rows = [
        {str(key): _artifact_index_clean_cell(value) for key, value in row.items()}
        for row in rows[:_ARTIFACT_INDEX_SAMPLE_ROWS]
    ]
    summary = {
        "table_format": "json",
        "row_container": container_key,
        "row_count": len(rows),
        "columns": columns,
        "sample_rows": sample_rows,
        **metadata,
    }
    if isinstance(payload, dict):
        summary["object_key_count"] = len(payload)
    return summary


def _artifact_xlsx_summary(path: Path) -> Dict[str, Any]:
    try:
        from openpyxl import load_workbook
    except Exception as exc:
        return {"table_format": "xlsx", "error": f"openpyxl_unavailable: {exc}"}
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        return {"table_format": "xlsx", "error": str(exc)}
    sheets: List[Dict[str, Any]] = []
    try:
        for sheet_name in workbook.sheetnames[:12]:
            worksheet = workbook[sheet_name]
            rows_iter = worksheet.iter_rows(values_only=True)
            first = next(rows_iter, None)
            headers = [
                str(item).strip() if item not in (None, "") else f"column_{idx + 1}"
                for idx, item in enumerate(first or [])
            ]
            sample_rows: List[Dict[str, Any]] = []
            for row_idx, raw_row in enumerate(rows_iter, start=1):
                if row_idx > _ARTIFACT_INDEX_SAMPLE_ROWS:
                    break
                sample_rows.append(_artifact_index_row_dict(headers, list(raw_row or [])))
            sheets.append(
                {
                    "sheet_name": sheet_name,
                    "row_count": max(0, int(worksheet.max_row or 0) - 1),
                    "column_count": int(worksheet.max_column or len(headers) or 0),
                    "columns": headers,
                    "sample_rows": sample_rows,
                }
            )
    finally:
        try:
            workbook.close()
        except Exception:
            pass
    first_sheet = sheets[0] if sheets else {}
    return {
        "table_format": "xlsx",
        "sheet_count": len(sheets),
        "sheets": sheets,
        "row_count": first_sheet.get("row_count", 0),
        "columns": first_sheet.get("columns", []),
        "sample_rows": first_sheet.get("sample_rows", []),
    }


def _artifact_table_summary(path: Path) -> Optional[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".tab"}:
        return _artifact_delimited_table_summary(path)
    if suffix == ".json":
        return _artifact_json_summary(path)
    if suffix == ".xlsx":
        return _artifact_xlsx_summary(path)
    return None


def _artifact_text_summary(path: Path) -> Dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"error": str(exc)}
    lines = text.splitlines()
    headings = [
        line.strip("# ").strip()
        for line in lines
        if line.lstrip().startswith("#") and line.strip("# ").strip()
    ][:12]
    return {
        "line_count": len(lines),
        "char_count": len(text),
        "headings": headings,
        "excerpt": text[:1200] + ("\n... <truncated>" if len(text) > 1200 else ""),
    }


def _iter_artifact_index_files(path: Path) -> Tuple[List[Path], bool]:
    if path.is_file():
        return [path], False
    if not path.exists() or not path.is_dir():
        return [], False
    root_depth = len(path.parts)
    files: List[Path] = []
    truncated = False
    for child in sorted(path.rglob("*")):
        if len(files) >= _ARTIFACT_INDEX_MAX_FILES:
            truncated = True
            break
        try:
            rel_parts = child.relative_to(path).parts
        except Exception:
            rel_parts = child.parts[root_depth:]
        if any(part in _ARTIFACT_INDEX_EXCLUDED_DIRS for part in rel_parts):
            continue
        if is_controller_rel(rel_parts):
            continue
        if len(rel_parts) > _ARTIFACT_INDEX_MAX_DEPTH:
            continue
        if not child.is_file():
            continue
        files.append(child)
    return files, truncated


def _artifact_index_entry(path: Path, root: Path) -> Dict[str, Any]:
    rel_path = _artifact_index_rel_path(path, root)
    entry: Dict[str, Any] = {
        "path": str(path),
        "rel_path": rel_path,
        "name": path.name,
        "suffix": path.suffix.lower(),
        "kind": _artifact_kind(path, rel_path),
    }
    try:
        stat = path.stat()
        entry["size_bytes"] = int(stat.st_size)
        entry["modified_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime))
    except Exception:
        pass
    table_summary = _artifact_table_summary(path) if path.suffix.lower() in _ARTIFACT_INDEX_TABLE_SUFFIXES else None
    if isinstance(table_summary, dict):
        entry["table_summary"] = table_summary
    elif path.suffix.lower() in {".md", ".txt", ".log"}:
        entry["text_summary"] = _artifact_text_summary(path)
    return entry


def _build_artifact_index_for_path(path: Path) -> Dict[str, Any]:
    resolved = path.expanduser()
    if not resolved.is_absolute():
        resolved = (runtime_services._repo_root() / resolved).resolve()
    if not resolved.exists():
        return {"ref_path": str(path), "path": str(resolved), "exists": False}
    root = resolved if resolved.is_dir() else resolved.parent
    files, truncated = _iter_artifact_index_files(resolved)
    entries = [_artifact_index_entry(file_path, root) for file_path in files]
    by_kind: Dict[str, int] = {}
    for entry in entries:
        kind = str(entry.get("kind") or "other")
        by_kind[kind] = by_kind.get(kind, 0) + 1
    table_entries = [
        entry
        for entry in entries
        if isinstance(entry.get("table_summary"), dict)
        and not (entry["table_summary"].get("error") and not entry["table_summary"].get("columns"))
    ]
    key_kinds = {
        "run_report",
        "html_report",
        "generated_aso_set",
        "filter_trace",
        "strategy_route_table",
        "splice_prediction_table",
        "provided_aso_evaluation",
        "ranked_candidate_table",
        "spreadsheet",
        "request_envelope",
        "goal_intake",
    }
    key_artifacts = [
        {
            "rel_path": entry.get("rel_path"),
            "kind": entry.get("kind"),
            "size_bytes": entry.get("size_bytes"),
            "row_count": (entry.get("table_summary") or {}).get("row_count") if isinstance(entry.get("table_summary"), dict) else None,
            "columns": (entry.get("table_summary") or {}).get("columns", [])[:16] if isinstance(entry.get("table_summary"), dict) else [],
        }
        for entry in entries
        if str(entry.get("kind") or "") in key_kinds
    ]
    return {
        "ref_path": str(path),
        "path": str(resolved),
        "root_path": str(root),
        "exists": True,
        "is_dir": resolved.is_dir(),
        "file_count_indexed": len(entries),
        "file_count_truncated": truncated,
        "total_size_bytes_indexed": sum(int(entry.get("size_bytes") or 0) for entry in entries),
        "by_kind": dict(sorted(by_kind.items())),
        "files": entries,
        "tables": [
            {
                "rel_path": entry.get("rel_path"),
                "path": entry.get("path"),
                "kind": entry.get("kind"),
                "table_summary": entry.get("table_summary"),
            }
            for entry in table_entries
        ],
        "key_artifacts": key_artifacts,
    }


def _build_artifact_index(request_envelope: Dict[str, Any]) -> Dict[str, Any]:
    refs = _resolve_artifact_ref_paths(request_envelope)
    ref_indexes: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for ref in refs[:8]:
        path = input_paths._artifact_ref_path(ref) if input_paths._artifact_ref_is_local_path(ref) else Path(str(ref))
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        ref_indexes.append(_build_artifact_index_for_path(path))
    aggregate_kind_counts: Dict[str, int] = {}
    table_count = 0
    key_artifact_count = 0
    for item in ref_indexes:
        for kind, count in (item.get("by_kind") or {}).items():
            aggregate_kind_counts[str(kind)] = aggregate_kind_counts.get(str(kind), 0) + int(count or 0)
        table_count += len(item.get("tables") or [])
        key_artifact_count += len(item.get("key_artifacts") or [])
    return {
        "artifact_refs": refs,
        "ref_count": len(ref_indexes),
        "refs": ref_indexes,
        "aggregate": {
            "file_count_indexed": sum(int(item.get("file_count_indexed") or 0) for item in ref_indexes),
            "file_count_truncated": any(bool(item.get("file_count_truncated")) for item in ref_indexes),
            "table_count": table_count,
            "key_artifact_count": key_artifact_count,
            "by_kind": dict(sorted(aggregate_kind_counts.items())),
        },
    }


def _artifact_index_key_tables(artifact_index: Dict[str, Any], limit: int = 20) -> List[Dict[str, Any]]:
    tables: List[Dict[str, Any]] = []
    for ref in artifact_index.get("refs") or []:
        if not isinstance(ref, dict):
            continue
        root_path = str(ref.get("root_path") or ref.get("path") or "")
        for table in ref.get("tables") or []:
            if not isinstance(table, dict):
                continue
            summary = table.get("table_summary") if isinstance(table.get("table_summary"), dict) else {}
            tables.append(
                {
                    "root_path": root_path,
                    "rel_path": table.get("rel_path"),
                    "path": table.get("path"),
                    "kind": table.get("kind"),
                    "row_count": summary.get("row_count"),
                    "columns": summary.get("columns", [])[:20] if isinstance(summary.get("columns"), list) else [],
                    "sample_rows": summary.get("sample_rows", [])[:2] if isinstance(summary.get("sample_rows"), list) else [],
                    "table_format": summary.get("table_format"),
                }
            )
    tables.sort(
        key=lambda item: (
            0 if item.get("kind") in {"generated_aso_set", "strategy_route_table", "provided_aso_evaluation"} else 1,
            str(item.get("rel_path") or ""),
        )
    )
    return tables[:limit]


def _artifact_index_recommendation(kind: Any, rel_path: Any) -> str:
    kind_text = str(kind or "")
    rel = str(rel_path or "")
    if kind_text == "generated_aso_set":
        return "final generated ASO candidate table and top-level ranking fields"
    if kind_text == "strategy_route_table":
        return "route-specific splice-site candidates, splice deltas, coordinates, and off-target fields"
    if kind_text == "filter_trace":
        return "pass/fail/dropout reasons across generated candidate stages"
    if kind_text == "provided_aso_evaluation":
        return "provided-ASO ranking, off-target, isoform, and splice-evaluation outputs"
    if kind_text == "splice_prediction_table":
        return "splice-model predictions and per-site delta evidence"
    if kind_text == "ranked_candidate_table":
        return "ranked candidate spreadsheet/table with scoring and uniqueness fields"
    if kind_text == "run_report":
        return "human-readable run summary and chooser guidance"
    if kind_text == "spreadsheet" or rel.endswith(".xlsx"):
        return "human-readable spreadsheet version of a table"
    return "supporting run artifact"


def _artifact_index_request_wants_inventory(request_text: str) -> bool:
    text = str(request_text or "").lower()
    return bool(
        re.search(
            r"\b(?:where|which\s+files?|what\s+files?|look|inspect|readable|excel|xlsx|spreadsheet|jsons?|outputs?|artifacts?|summary|summari[sz]e|performance)\b",
            text,
        )
    )


def _artifact_analysis_request_prefers_inventory(request_text: str) -> bool:
    text = str(request_text or "").lower()
    return bool(
        re.search(r"\bwhere\s+(?:should|do|can)\s+i\s+look\b", text)
        or re.search(r"\b(?:which|what)\s+files?\b", text)
        or re.search(r"\b(?:excel|xlsx|spreadsheet|human[-\s]?readable|jsons?\s+are\s+not\s+readable)\b", text)
        or re.search(r"\bwhere\s+.*\b(?:choose|select|inspect|evaluate)\b", text)
    )


def _artifact_analysis_request_wants_generated_aso_ranking(request_text: str) -> bool:
    text = str(request_text or "").lower()
    if _artifact_analysis_request_prefers_inventory(text):
        return False
    return bool(
        re.search(r"\btop\s*\d*\b", text)
        or re.search(r"\b(?:rank|ranking|score|scoring|best|choose|select|prioriti[sz]e|likely\s+to\s+work|perform\s+well)\b", text)
        or (re.search(r"\b(?:asos?|candidates?|gapmers?)\b", text) and re.search(r"\b(?:return|list|show|evaluate)\b", text))
    )


def _build_artifact_index_analysis_response(
    *,
    artifact_context: Dict[str, Any],
    response_meta: Dict[str, Any],
    request_envelope: Dict[str, Any],
    explicit: bool = False,
) -> Optional[Dict[str, Any]]:
    artifact_index = artifact_context.get("artifact_index") if isinstance(artifact_context.get("artifact_index"), dict) else {}
    if not artifact_index:
        return None
    request_text = " ".join(
        str(value or "").strip()
        for value in (
            response_meta.get("request_text"),
            response_meta.get("parent_request_text"),
            request_envelope.get("request_text"),
            request_envelope.get("parent_request_text"),
        )
        if str(value or "").strip()
    )
    if not explicit and not _artifact_index_request_wants_inventory(request_text):
        return None
    aggregate = artifact_index.get("aggregate") if isinstance(artifact_index.get("aggregate"), dict) else {}
    key_tables = _artifact_index_key_tables(artifact_index, limit=18)
    if not key_tables and not aggregate.get("file_count_indexed"):
        return None
    lines = [
        "# Artifact Inventory",
        "",
        (
            f"Indexed {aggregate.get('file_count_indexed', 0)} file(s) across "
            f"{artifact_index.get('ref_count', 0)} referenced artifact root(s); "
            f"found {aggregate.get('table_count', 0)} table-like artifact(s)."
        ),
    ]
    if aggregate.get("file_count_truncated"):
        lines.append("Indexing hit the file-count cap, so the largest folder was summarized rather than exhaustively listed.")
    kind_counts = aggregate.get("by_kind") if isinstance(aggregate.get("by_kind"), dict) else {}
    if kind_counts:
        kind_text = ", ".join(f"{kind}: {count}" for kind, count in sorted(kind_counts.items()))
        lines.extend(["", f"Artifact classes: {kind_text}."])
    if key_tables:
        lines.extend(
            [
                "",
                "## Tables To Inspect",
                "",
                "| Artifact | Kind | Rows | Useful For | Key Columns |",
                "|---|---|---:|---|---|",
            ]
        )
        for table in key_tables:
            columns = [str(item) for item in table.get("columns") or [] if str(item).strip()]
            column_text = ", ".join(f"`{item}`" for item in columns[:8])
            if len(columns) > 8:
                column_text += f", +{len(columns) - 8} more"
            row_count = table.get("row_count")
            row_text = str(row_count) if row_count not in (None, "") else ""
            lines.append(
                "| `{rel}` | {kind} | {rows} | {useful} | {cols} |".format(
                    rel=table.get("rel_path") or table.get("path") or "",
                    kind=table.get("kind") or "",
                    rows=row_text,
                    useful=_artifact_index_recommendation(table.get("kind"), table.get("rel_path")),
                    cols=column_text,
                )
            )
    report_paths: List[str] = []
    for ref in artifact_index.get("refs") or []:
        for artifact in (ref.get("key_artifacts") or []) if isinstance(ref, dict) else []:
            if isinstance(artifact, dict) and artifact.get("kind") in {"run_report", "html_report"}:
                rel = str(artifact.get("rel_path") or "").strip()
                if rel:
                    report_paths.append(rel)
    if report_paths:
        lines.extend(["", "## Human-Readable Reports"])
        for rel in report_paths[:8]:
            lines.append(f"- `{rel}`")
    response = {
        "task_type": "analyze_artifact",
        "analysis_method": "deterministic_artifact_index",
        "request_text": response_meta.get("request_text"),
        "request_summary": response_meta.get("request_summary"),
        "answer_summary": f"Indexed {aggregate.get('file_count_indexed', 0)} artifact files and summarized {aggregate.get('table_count', 0)} table-like outputs.",
        "markdown": "\n".join(lines).strip() + "\n",
        "artifact_index": artifact_index,
        "artifact_context": artifact_context,
        "request_envelope": request_envelope,
        "evidence_refs": [str(table.get("rel_path") or table.get("path") or "") for table in key_tables if table.get("rel_path") or table.get("path")],
    }
    return response


def _artifact_feature_qualifier_values(feature: Any, keys: Tuple[str, ...]) -> List[str]:
    qualifiers = getattr(feature, "qualifiers", {}) or {}
    values: List[str] = []
    for key in keys:
        raw = qualifiers.get(key)
        if raw is None:
            continue
        if isinstance(raw, list):
            values.extend(str(item).strip() for item in raw if str(item).strip())
        else:
            text = str(raw).strip()
            if text:
                values.append(text)
    return values


def _artifact_isoform_group_from_texts(texts: List[str]) -> str:
    for text in texts:
        match = re.search(r"\bisoform\s*:\s*([^;]+)", text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    for text in texts:
        match = re.search(r"\bexon[\s_-]*(\d+)\b", text, flags=re.IGNORECASE)
        if match:
            prefix = text[: match.start()].strip(" \t\r\n-_:;")
            if prefix:
                return prefix
    return ""


def _summarize_snapgene_genbank_artifact(path: Path) -> Optional[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix not in _SNAPGENE_ARTIFACT_SUFFIXES:
        return None
    try:
        if suffix in {".gb", ".gbk", ".genbank"}:
            from Bio import SeqIO

            record = SeqIO.read(str(path), "genbank")
            feature_iterable = list(getattr(record, "features", []) or [])
            format_name = "genbank"
        else:
            from snapgene_reader import snapgene_file_to_dict, snapgene_file_to_seqrecord

            snap_dict = snapgene_file_to_dict(str(path))
            record = snapgene_file_to_seqrecord(str(path))
            feature_iterable = []
            for feature in snap_dict.get("features") or []:
                name = str(feature.get("name") or feature.get("label") or "").strip()
                note = str(feature.get("notes") or feature.get("note") or "").strip()
                feature_iterable.append(
                    {
                        "name": name,
                        "note": note,
                        "start": int(feature.get("start", 0) or 0),
                        "end": int(feature.get("end", 0) or 0),
                        "strand": feature.get("strand", 1),
                    }
                )
            format_name = "snapgene"
    except Exception as exc:
        return {
            "path": str(path),
            "format": "snapgene_or_genbank",
            "parseable": False,
            "error": str(exc),
        }

    exon_groups: Dict[str, Dict[str, Any]] = {}
    strategy_counts: Dict[str, int] = {}
    feature_count = 0

    for feature in feature_iterable:
        feature_count += 1
        if isinstance(feature, dict):
            label_values = [str(feature.get("name") or "").strip()]
            note_values = [str(feature.get("note") or "").strip()]
            texts = [item for item in (label_values + note_values) if item]
            start = int(feature.get("start", 0) or 0) + 1
            end = int(feature.get("end", 0) or 0)
            strand_raw = feature.get("strand", 1)
            strand = "-" if str(strand_raw).strip() in {"-", "-1"} else "+"
        else:
            label_values = _artifact_feature_qualifier_values(feature, ("label",))
            note_values = _artifact_feature_qualifier_values(feature, ("note",))
            texts = _artifact_feature_qualifier_values(feature, ("label", "note", "gene", "product"))
            start = int(feature.location.start) + 1
            end = int(feature.location.end)
            strand = "-" if int(feature.location.strand or 1) < 0 else "+"

        joined_text = " ".join(texts)
        exon_match = re.search(r"\bexon[\s_-]*(\d+)\b", joined_text, flags=re.IGNORECASE)
        if exon_match:
            group = _artifact_isoform_group_from_texts(texts) or "ungrouped"
            entry = exon_groups.setdefault(
                group,
                {
                    "isoform_label": group,
                    "exon_feature_count": 0,
                    "exon_numbers": set(),
                    "span_start": start,
                    "span_end": end,
                    "strand": strand,
                    "example_labels": [],
                },
            )
            entry["exon_feature_count"] += 1
            entry["span_start"] = min(int(entry["span_start"]), start)
            entry["span_end"] = max(int(entry["span_end"]), end)
            entry["strand"] = strand
            try:
                entry["exon_numbers"].add(int(exon_match.group(1)))
            except Exception:
                pass
            if label_values and len(entry["example_labels"]) < 3:
                entry["example_labels"].append(label_values[0])

        for note in note_values:
            match = re.search(r"\bStrategy\s*:\s*([^;\n\r]+)", note, flags=re.IGNORECASE)
            if match:
                strategy = match.group(1).strip()
                if strategy:
                    strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1

    selected_group: Optional[Dict[str, Any]] = None
    try:
        from aso_agents.snapgene_ingestion import load_snapgene_exons

        selected_df = load_snapgene_exons(path)
        selected_names = [str(item) for item in selected_df.get("exon_name", []).tolist()]
        selected_group = {
            "exon_feature_count": int(len(selected_df)),
            "first_exon": selected_names[0] if selected_names else None,
            "last_exon": selected_names[-1] if selected_names else None,
        }
        if selected_names:
            selected_group["isoform_label"] = _artifact_isoform_group_from_texts(selected_names) or None
    except Exception as exc:
        selected_group = {"parse_error": str(exc)}

    normalized_groups: List[Dict[str, Any]] = []
    for entry in exon_groups.values():
        item = dict(entry)
        numbers = sorted(int(num) for num in item.get("exon_numbers") or [])
        item["exon_numbers"] = numbers
        normalized_groups.append(item)
    normalized_groups.sort(key=lambda item: (-int(item.get("exon_feature_count") or 0), str(item.get("isoform_label") or "")))

    return {
        "path": str(path),
        "format": format_name,
        "parseable": True,
        "record_id": str(getattr(record, "id", "") or ""),
        "description": str(getattr(record, "description", "") or ""),
        "sequence_length": len(str(getattr(record, "seq", "") or "")),
        "feature_count": feature_count,
        "exon_groups": normalized_groups,
        "selected_exon_group": selected_group,
        "strategy_feature_counts": [
            {"strategy": strategy, "feature_count": count}
            for strategy, count in sorted(strategy_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def _build_snapgene_artifact_analysis_response(
    *,
    artifact_context: Dict[str, Any],
    response_meta: Dict[str, Any],
    request_envelope: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    entries = artifact_context.get("entries") if isinstance(artifact_context.get("entries"), list) else []
    summaries: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("exists") or entry.get("is_dir"):
            continue
        path_text = str(entry.get("path") or "").strip()
        if not path_text:
            continue
        summary = _summarize_snapgene_genbank_artifact(Path(path_text))
        if summary is not None:
            summaries.append(summary)
    if not summaries:
        return None

    parseable = [summary for summary in summaries if summary.get("parseable")]
    first_parseable = parseable[0] if parseable else summaries[0]
    summary_text = (
        f"Parsed {len(parseable)} SnapGene/GenBank artifact"
        f"{'' if len(parseable) == 1 else 's'}."
    )
    lines = ["# Artifact Analysis", "", summary_text]
    for summary in summaries:
        lines.extend(["", f"## {Path(str(summary.get('path') or '')).name}"])
        lines.append(f"- Path: {summary.get('path')}")
        if not summary.get("parseable"):
            lines.append(f"- Status: not parseable ({summary.get('error') or 'unknown error'})")
            continue
        description = str(summary.get("description") or "").strip()
        record_id = str(summary.get("record_id") or "").strip()
        lines.append(
            f"- Format: {summary.get('format')}; record: {record_id or 'unknown'}; "
            f"sequence length: {summary.get('sequence_length')} bp; features: {summary.get('feature_count')}"
        )
        if description and description != record_id:
            lines.append(f"- Description: {description}")
        groups = summary.get("exon_groups") if isinstance(summary.get("exon_groups"), list) else []
        if groups:
            group_bits = []
            for group in groups[:8]:
                label = str(group.get("isoform_label") or "ungrouped")
                count = int(group.get("exon_feature_count") or 0)
                numbers = group.get("exon_numbers") if isinstance(group.get("exon_numbers"), list) else []
                number_text = f" exons {numbers[0]}-{numbers[-1]}" if numbers else ""
                group_bits.append(f"{label} ({count}{number_text})")
            lines.append("- Exon groups: " + "; ".join(group_bits))
        selected = summary.get("selected_exon_group") if isinstance(summary.get("selected_exon_group"), dict) else {}
        if selected and not selected.get("parse_error"):
            label = str(selected.get("isoform_label") or "").strip()
            label_text = f" {label}," if label else ""
            lines.append(
                f"- Direct SnapGene exon parser selected:{label_text} "
                f"{selected.get('exon_feature_count')} exon features."
            )
        strategies = summary.get("strategy_feature_counts") if isinstance(summary.get("strategy_feature_counts"), list) else []
        if strategies:
            strategy_bits = [
                f"{item.get('strategy')} ({item.get('feature_count')})"
                for item in strategies[:8]
                if isinstance(item, dict)
            ]
            if strategy_bits:
                lines.append("- Strategy annotations: " + "; ".join(strategy_bits))

    response: Dict[str, Any] = {
        "task_type": "analyze_artifact",
        "analysis_method": "deterministic_snapgene_genbank_parser",
        "request_text": response_meta.get("request_text"),
        "request_summary": response_meta.get("request_summary"),
        "answer_summary": summary_text,
        "markdown": "\n".join(lines).strip() + "\n",
        "artifact_summaries": summaries,
        "artifact_context": artifact_context,
        "request_envelope": request_envelope,
    }
    if first_parseable.get("exon_groups"):
        response["primary_exon_groups"] = first_parseable.get("exon_groups")
    return response


_GOAL_ARTIFACT_PREVIEW_CHARS = 20_000


def _design_input_excerpt(path: Path, max_chars: int) -> str:
    """Leave whole reference files available for lookup without citing their first rows."""
    from ..reference_assets import is_catalog_reference

    try:
        if (path.is_file() and is_catalog_reference(path)
                and path.stat().st_size > _GOAL_ARTIFACT_PREVIEW_CHARS):
            return "<Installed reference. File prefix omitted. Use the declared path for lookup.>"
    except (OSError, ValueError, RuntimeError):
        # If installation metadata cannot be resolved, preserve the normal preview.
        pass
    return _artifact_excerpt(path, max_chars=max_chars)


def _directory_key_artifact_excerpts(path: Path, *, design_only: bool = False) -> Dict[str, str]:
    candidates: List[Path] = [
        run_state._run_path(path, "report.md"),
        run_state._run_path(path, "composite_report.md"),
        run_state._run_path(path, "existing_aso_evaluation.md"),
        run_state._run_path(path, "answer_question.md"),
        run_state._run_path(path, "artifact_analysis.md"),
        run_state._run_path(path, "request_envelope.json"),
        run_state._run_path(path, "goal_intake.json"),
        run_state._run_path(path, "generated_aso_set.json"),
        run_state._run_path(path, "generated_filter_trace.json"),
        run_state._run_path(path, "gapmer_tiling", "gapmer_uniqueness_ranked.csv"),
        run_state._run_path(path, "gapmer_tiling", "gapmer_scored_uniqueness.json"),
        run_state._run_path(path, "tiling", "steric_uniqueness_ranked.csv"),
        run_state._run_path(path, "tiling", "steric_scored_uniqueness.json"),
        run_state._run_path(path, "splice_site_comparisons.csv"),
    ]
    strategy_routes_dir = run_state._run_path(path, "strategy_routes")
    if strategy_routes_dir.exists() and strategy_routes_dir.is_dir():
        for child in sorted(strategy_routes_dir.iterdir()):
            if child.suffix.lower() in {".csv", ".json"}:
                candidates.append(child)
    # A supplied directory need not be a previous MODAL-ASO run. Surface ordinary
    # reference/data files by format, without depending on any conventional name.
    candidates.extend(child for child in sorted(path.iterdir())
                      if not child.name.startswith(".") and not child.is_symlink()
                      and child.is_file() and child.suffix.lower() in _TEXT_ARTIFACT_SUFFIXES)
    excerpts: Dict[str, str] = {}
    for candidate in candidates:
        if not candidate.exists() or candidate.is_dir():
            continue
        rel = str(candidate.relative_to(path))
        if rel in excerpts:
            continue
        preview = _design_input_excerpt if design_only else _artifact_excerpt
        excerpts[rel] = preview(candidate, max_chars=2500)
        if len(excerpts) >= 8:
            break
    return excerpts


def _artifact_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value in (None, "", [], {}):
            return default
        text = str(value).strip()
        if not text or text.lower() in {"none", "nan", "na", "n/a"}:
            return default
        return float(text)
    except Exception:
        return default


def _artifact_int(value: Any, default: int = 0) -> int:
    number = _artifact_float(value, None)
    if number is None:
        return default
    try:
        return int(number)
    except Exception:
        return default


def _artifact_truthy_or_missing(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    return str(value).strip().lower() in {"1", "true", "yes", "y", "pass", "passed", "ok"}


def _artifact_first_value(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _artifact_route_rank_from_text(*values: Any) -> Optional[int]:
    for value in values:
        text = str(value or "")
        match = re.search(r"rank[_-]?0*([0-9]+)", text, flags=re.IGNORECASE)
        if match:
            return _artifact_int(match.group(1), 999)
    return None


def _artifact_list_text(value: Any) -> str:
    if isinstance(value, list):
        return ";".join(str(item) for item in value if str(item).strip())
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if isinstance(item, list):
                rendered = ",".join(str(x) for x in item if str(x).strip())
            else:
                rendered = str(item)
            if rendered.strip():
                parts.append(f"{key}:{rendered}")
        return ";".join(parts)
    return str(value or "").strip()


def _load_generated_aso_rows_from_artifact(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        if path.is_dir():
            generated_path = run_state._run_path(path, "generated_aso_set.json")
            if generated_path.exists():
                rows.extend(_load_generated_aso_rows_from_artifact(generated_path))
            route_dir = run_state._run_path(path, "strategy_routes")
            if route_dir.exists() and route_dir.is_dir():
                rows.extend(_load_generated_aso_rows_from_artifact(route_dir))
            return rows
        if path.name == "generated_aso_set.json" and path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_rows = payload.get("rows") if isinstance(payload, dict) else []
            if isinstance(raw_rows, list):
                for row in raw_rows:
                    if isinstance(row, dict):
                        enriched = dict(row)
                        enriched.setdefault("_artifact_source_path", str(path))
                        rows.append(enriched)
            return rows
        if path.name.endswith(".route.csv"):
            for row in comparison_rows(path):
                row.setdefault("_artifact_source_path", str(path))
                rows.append(row)
    except Exception:
        return rows
    return rows


def _load_strategy_route_rows_from_dir(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for route_path in sorted(path.glob("*.route.csv")):
        rows.extend(_load_generated_aso_rows_from_artifact(route_path))
    return rows


def _artifact_candidate_record(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    annotations = row.get("source_annotations") if isinstance(row.get("source_annotations"), dict) else {}
    source_path = str(
        _artifact_first_value(
            row.get("_artifact_source_path"),
            row.get("source_path"),
            annotations.get("source_path"),
        )
        or ""
    )
    target_sequence = str(
        _artifact_first_value(
            row.get("sequence"),
            row.get("Sequence"),
            row.get("target_site_sequence"),
            row.get("Target_sequence"),
            annotations.get("target_site_sequence"),
        )
        or ""
    ).strip().upper()
    synthesis_sequence = str(
        _artifact_first_value(
            row.get("reverse_complement_sequence"),
            row.get("Synthesis"),
            row.get("synthesis_antisense_sequence"),
            row.get("chemistry_synthesis"),
            row.get("Chemistry_synthesis"),
            annotations.get("chemistry_synthesis"),
        )
        or ""
    ).strip().upper()
    if target_sequence and not synthesis_sequence:
        synthesis_sequence = _dna_reverse_complement(target_sequence)
    if not target_sequence and synthesis_sequence:
        target_sequence = _dna_reverse_complement(synthesis_sequence)
    if not target_sequence and not synthesis_sequence:
        return None

    route_label = str(
        _artifact_first_value(
            row.get("route_label"),
            row.get("selected_label"),
            row.get("shared_context_label"),
            row.get("primary_label"),
            annotations.get("primary_label"),
            annotations.get("selected_label"),
        )
        or ""
    ).strip()
    route_rank = _artifact_int(row.get("route_rank"), 0) or _artifact_route_rank_from_text(source_path, route_label) or 999

    direction = str(
        _artifact_first_value(
            row.get("selected_direction"),
            annotations.get("primary_direction"),
            row.get("primary_direction"),
        )
        or "decrease"
    ).strip().lower()
    delta_deletion = _artifact_float(
        _artifact_first_value(
            row.get("selected_delta_deletion"),
            row.get("primary_delta_deletion"),
            annotations.get("primary_delta_deletion"),
            row.get("shared_context_delta"),
        ),
        0.0,
    ) or 0.0
    delta_replacement = _artifact_float(
        _artifact_first_value(
            row.get("selected_delta_replacement"),
            row.get("primary_delta_replacement"),
            annotations.get("primary_delta_replacement"),
        ),
        0.0,
    ) or 0.0
    values = [delta_deletion, delta_replacement]
    if direction == "increase":
        directional_effect = max([value for value in values if value > 0] or [0.0])
    else:
        directional_effect = max([-value for value in values if value < 0] or [0.0])

    off_target_total = _artifact_int(
        _artifact_first_value(
            row.get("Off_target_total_upto_mismatch_count"),
            row.get("off_target_total_upto_mismatch_count"),
            annotations.get("off_target_total_upto_mismatch_count"),
        ),
        0,
    )
    off_target_weighted = _artifact_float(
        _artifact_first_value(
            row.get("Off_target_weighted_risk_score"),
            row.get("off_target_weighted_risk_score"),
            annotations.get("off_target_weighted_risk_score"),
        ),
        0.0,
    ) or 0.0
    gc_fraction = _artifact_float(
        _artifact_first_value(row.get("gc_fraction"), row.get("GC"), annotations.get("gc_fraction")),
        None,
    )
    if gc_fraction is not None and gc_fraction > 1:
        gc_fraction = gc_fraction / 100.0
    tile_score = _artifact_float(
        _artifact_first_value(row.get("Score"), row.get("tile_score"), annotations.get("tile_score")),
        0.0,
    ) or 0.0
    repeat_risk = str(
        _artifact_first_value(row.get("repeat_risk_class"), annotations.get("repeat_risk_class"))
        or "none"
    ).strip().lower()
    safeguard_status = _artifact_first_value(row.get("safeguards_passed"), row.get("safeguards_status"), annotations.get("safeguards_status"))
    pass_basic = (
        repeat_risk in {"", "none", "no_repeat_hits"}
        and _artifact_truthy_or_missing(_artifact_first_value(row.get("No_homopolymer"), row.get("no_homopolymer"), annotations.get("no_homopolymer")))
        and _artifact_truthy_or_missing(_artifact_first_value(row.get("No_secondary_structure"), row.get("no_secondary_structure"), annotations.get("no_secondary_structure")))
        and (safeguard_status == "not_configured" or _artifact_truthy_or_missing(safeguard_status))
    )
    if gc_fraction is not None and not (0.20 <= gc_fraction <= 0.80):
        pass_basic = False

    composite_rank_score = (
        directional_effect * 1000.0
        - float(off_target_total) * 8.0
        - off_target_weighted * 0.2
        + tile_score * 0.01
        - float(route_rank) * 0.001
    )
    return {
        "route_rank": route_rank,
        "route_label": route_label,
        "target_site_sequence": target_sequence,
        "synthesis_antisense_sequence": synthesis_sequence,
        "chrom": str(_artifact_first_value(row.get("chrom"), row.get("Chrom"), row.get("selected_site_chrom"), annotations.get("selected_site_chrom")) or "").strip(),
        "start": str(_artifact_first_value(row.get("start"), row.get("Start"), row.get("start_bp"), annotations.get("start_bp")) or "").strip(),
        "end": str(_artifact_first_value(row.get("end"), row.get("End"), row.get("end_bp"), annotations.get("end_bp")) or "").strip(),
        "strand": str(_artifact_first_value(row.get("strand"), row.get("Strand"), row.get("selected_site_strand"), annotations.get("selected_site_strand")) or "").strip(),
        "selected_exon_labels": _artifact_list_text(
            _artifact_first_value(
                annotations.get("selected_transcript_exon_labels"),
                row.get("selected_transcript_exon_labels"),
                row.get("selected_exon_index_pairs"),
                annotations.get("selected_exon_index_pairs"),
            )
        ),
        "selected_delta_deletion": round(delta_deletion, 4),
        "selected_delta_replacement": round(delta_replacement, 4),
        "directional_effect": round(directional_effect, 4),
        "tile_score": round(tile_score, 4),
        "gc_fraction": round(gc_fraction, 4) if gc_fraction is not None else None,
        "off_target_total_upto_mismatch_count": off_target_total,
        "off_target_weighted_risk_score": round(off_target_weighted, 4),
        "off_target_expression_sum": _artifact_float(
            _artifact_first_value(
                row.get("Off_target_expression_sum"),
                row.get("off_target_expression_sum"),
                annotations.get("off_target_expression_sum"),
            ),
            None,
        ),
        "off_target_expression_ratio": _artifact_float(
            _artifact_first_value(
                row.get("Off_target_expression_ratio"),
                row.get("off_target_expression_ratio"),
                annotations.get("off_target_expression_ratio"),
            ),
            None,
        ),
        "repeat_risk_class": repeat_risk or "none",
        "source_path": source_path,
        "passes_basic_filters": pass_basic,
        "composite_rank_score": round(composite_rank_score, 4),
    }


def _collect_artifact_aso_candidate_records(artifact_context: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries = artifact_context.get("entries") if isinstance(artifact_context.get("entries"), list) else []
    raw_rows: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("exists"):
            continue
        path_text = str(entry.get("path") or "").strip()
        if not path_text:
            continue
        path = Path(path_text)
        if path.is_dir() and path.name == "strategy_routes":
            raw_rows.extend(_load_strategy_route_rows_from_dir(path))
        else:
            raw_rows.extend(_load_generated_aso_rows_from_artifact(path))

    records: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str, str, str]] = set()
    for row in raw_rows:
        record = _artifact_candidate_record(row)
        if not record:
            continue
        key = (
            str(record.get("route_label") or ""),
            str(record.get("target_site_sequence") or ""),
            str(record.get("chrom") or ""),
            str(record.get("start") or ""),
            str(record.get("end") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        records.append(record)
    return records


def _select_top_artifact_asos(
    records: List[Dict[str, Any]],
    *,
    request_text: str,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    eligible = [record for record in records if record.get("passes_basic_filters")]
    if not eligible:
        eligible = list(records)
    eligible.sort(
        key=lambda record: (
            int(record.get("route_rank") or 999),
            -float(record.get("composite_rank_score") or 0.0),
            int(record.get("off_target_total_upto_mismatch_count") or 0),
        )
    )
    route_labels = {str(record.get("route_label") or "") for record in eligible if str(record.get("route_label") or "")}
    request_lower = str(request_text or "").lower()
    has_strategy_route_artifacts = any("strategy_routes" in str(record.get("source_path") or "") for record in eligible)
    diversify_routes = len(route_labels) > 1 and (
        has_strategy_route_artifacts
        or any(token in request_lower for token in ("co-skipping", "co skipping", "pair", "strategy", "route", "junction"))
    )
    selected: List[Dict[str, Any]] = []
    seen_sequences: Set[Tuple[str, str]] = set()
    if diversify_routes:
        by_route: Dict[str, List[Dict[str, Any]]] = {}
        for record in eligible:
            by_route.setdefault(str(record.get("route_label") or ""), []).append(record)
        for route_label in sorted(
            by_route,
            key=lambda label: min(int(item.get("route_rank") or 999) for item in by_route[label]),
        ):
            for record in sorted(
                by_route[route_label],
                key=lambda item: (-float(item.get("composite_rank_score") or 0.0), int(item.get("off_target_total_upto_mismatch_count") or 0)),
            )[:2]:
                key = (str(record.get("route_label") or ""), str(record.get("target_site_sequence") or ""))
                if key in seen_sequences:
                    continue
                selected.append(record)
                seen_sequences.add(key)
                if len(selected) >= limit:
                    break
            if len(selected) >= limit:
                break
    if len(selected) < limit:
        for record in sorted(
            eligible,
            key=lambda item: (-float(item.get("composite_rank_score") or 0.0), int(item.get("route_rank") or 999)),
        ):
            key = (str(record.get("route_label") or ""), str(record.get("target_site_sequence") or ""))
            if key in seen_sequences:
                continue
            selected.append(record)
            seen_sequences.add(key)
            if len(selected) >= limit:
                break
    return [dict(record, top_rank=index + 1) for index, record in enumerate(selected[:limit])]


def _build_generated_aso_artifact_analysis_response(
    *,
    artifact_context: Dict[str, Any],
    response_meta: Dict[str, Any],
    request_envelope: Dict[str, Any],
    explicit: bool = False,
) -> Optional[Dict[str, Any]]:
    request_text = " ".join(
        str(value or "").strip()
        for value in (
            response_meta.get("request_text"),
            response_meta.get("parent_request_text"),
            request_envelope.get("request_text"),
            request_envelope.get("parent_request_text"),
        )
        if str(value or "").strip()
    )
    if not explicit and not _artifact_analysis_request_wants_generated_aso_ranking(request_text):
        return None
    records = _collect_artifact_aso_candidate_records(artifact_context)
    if not records:
        return None
    top_asos = _select_top_artifact_asos(records, request_text=request_text, limit=10)
    if not top_asos:
        return None

    markdown_lines = [
        "# Artifact ASO Ranking",
        "",
        f"Loaded {len(records)} sequence-bearing ASO candidate row(s) from referenced artifacts.",
        "Ranking used route-passing candidates when available, direction-aware splice effect, off-target burden, repeat-risk fields, route rank, and tile score.",
        "",
        "| Rank | Route | Exon | Target-site sequence | Synthesis antisense | Coord | Effect | Del | Repl | OT <=mm | GC |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for record in top_asos:
        coord_bits = [str(record.get("chrom") or ""), f"{record.get('start')}-{record.get('end')}".strip("-")]
        coord = ":".join(bit for bit in coord_bits if bit)
        strand = str(record.get("strand") or "").strip()
        if strand:
            coord = f"{coord}({strand})" if coord else f"({strand})"
        gc_value = record.get("gc_fraction")
        gc_text = f"{float(gc_value):.2f}" if isinstance(gc_value, (int, float)) else ""
        markdown_lines.append(
            "| {rank} | {route} | {exon} | `{target}` | `{synth}` | {coord} | {effect:.4f} | {delv:.4f} | {repl:.4f} | {ot} | {gc} |".format(
                rank=record.get("top_rank"),
                route=record.get("route_label") or "",
                exon=record.get("selected_exon_labels") or "",
                target=record.get("target_site_sequence") or "",
                synth=record.get("synthesis_antisense_sequence") or "",
                coord=coord,
                effect=float(record.get("directional_effect") or 0.0),
                delv=float(record.get("selected_delta_deletion") or 0.0),
                repl=float(record.get("selected_delta_replacement") or 0.0),
                ot=int(record.get("off_target_total_upto_mismatch_count") or 0),
                gc=gc_text,
            )
        )

    source_paths = sorted({str(record.get("source_path") or "") for record in top_asos if str(record.get("source_path") or "").strip()})
    response: Dict[str, Any] = {
        "task_type": "analyze_artifact",
        "analysis_method": "deterministic_generated_aso_ranker",
        "request_text": response_meta.get("request_text"),
        "request_summary": response_meta.get("request_summary"),
        "answer_summary": f"Ranked {len(top_asos)} ASO candidates from {len(records)} artifact row(s).",
        "markdown": "\n".join(markdown_lines).strip() + "\n",
        "top_ranked_asos": top_asos,
        "candidate_row_count": len(records),
        "source_paths": source_paths,
        "artifact_context": artifact_context,
        "request_envelope": request_envelope,
    }
    return response


def _build_artifact_context(request_envelope: Dict[str, Any]) -> Dict[str, Any]:
    refs = _resolve_artifact_ref_paths(request_envelope)
    artifact_index = _build_artifact_index(request_envelope)
    entries: List[Dict[str, Any]] = []
    for ref in refs[:8]:
        path = Path(ref).expanduser()
        if not path.is_absolute():
            path = (runtime_services._repo_root() / path).resolve()
        if not path.exists():
            entries.append({"path": str(path), "exists": False})
            continue
        entries.append(
            {
                "path": str(path),
                "exists": True,
                "is_dir": path.is_dir(),
                "excerpt": _artifact_excerpt(path),
                "key_file_excerpts": _directory_key_artifact_excerpts(path) if path.is_dir() else {},
            }
        )
    return {"artifact_refs": refs, "entries": entries, "artifact_index": artifact_index}


def _dna_reverse_complement(sequence: str) -> str:
    normalized = str(sequence or "").strip().upper()
    if not normalized:
        return ""
    return normalized.translate(str.maketrans("ACGTUN", "TGCAAN"))[::-1]


def _extract_bases_from_annotated_aso(value: Any) -> str:
    raw = str(value or "").strip().upper()
    if not raw:
        return ""
    tokens = [token for token in re.split(r"[/\*\s,\-]+", raw) if token]
    if not tokens:
        return ""
    bases: List[str] = []
    for token in tokens:
        clean = re.sub(r"[^A-Z0-9+]", "", token)
        if not clean:
            continue
        if re.fullmatch(r"[ACGTUN]+", clean):
            bases.append(clean)
            continue
        match = re.search(r"([ACGTUN])$", clean)
        if match and re.search(r"[0-9]|[A-Z]{2,}", clean):
            bases.append(match.group(1))
    return "".join(bases).replace("U", "T")
