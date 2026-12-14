"""Write the existing JSON table format without building a second copy of every row."""

from __future__ import annotations

from contextlib import closing
from itertools import chain, islice
import json
from pathlib import Path

from .artifact_io import atomic_text
from .tile_stream import read_rows


# Keep short, hand-inspectable files byte-for-byte compatible. Larger tables
# remain a single JSON object, with one compact line per row.
COMPACT_FROM_ROWS = 256


def _write_table(handle, payload):
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if (
        not isinstance(rows, list)
        or len(rows) < COMPACT_FROM_ROWS
        or not all(isinstance(k, str) for k in payload)
    ):
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        return

    _write_compact(handle, payload, rows)


def _write_compact(handle, payload, rows):
    """When rows are streamed, the remaining metadata arrives after the final row."""
    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode
    position = list(payload).index("rows")
    handle.write("{\n")
    for key in list(payload)[:position]:
        handle.write("  " + encode(key) + ": " + encode(payload[key]) + ",\n")
    handle.write('  "rows": [\n')
    for index, row in enumerate(rows):
        if index:
            handle.write(",\n")
        handle.write("    ")
        handle.write(encode(row))
    handle.write("\n  ]")
    for key in list(payload)[position + 1:]:
        handle.write(",\n  " + encode(key) + ": " + encode(payload[key]))
    handle.write("\n}")


def write_tile_table(path, payload):
    """Keep row order, metadata, values and the previous file if encoding fails."""
    target = Path(path)
    if target.is_symlink():
        target = target.resolve()
    with atomic_text(target) as handle:
        _write_table(handle, payload)


def write_job_view(source, output, select, *, write_empty):
    """Filter once, buffering only enough rows to choose the original output format."""
    payload = {}
    read = kept = 0

    def selected(rows):
        nonlocal read, kept
        for row in rows:
            read += 1
            if isinstance(row, dict):
                result = select(row)
                if result is not None:
                    kept += 1
                    yield result

    with closing(read_rows(source, payload)) as records:
        rows = selected(records)
        first = list(islice(rows, COMPACT_FROM_ROWS))
        if len(first) < COMPACT_FROM_ROWS:
            if first or write_empty:
                payload["rows"] = first
                write_tile_table(output, payload)
        else:
            target = output.resolve() if output.is_symlink() else output
            with atomic_text(target) as handle:
                _write_compact(handle, payload, chain(first, rows))
    return read, kept
