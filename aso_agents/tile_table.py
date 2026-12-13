"""Write the existing JSON table format without building a second copy of every row."""

from __future__ import annotations

import json
from pathlib import Path

from .artifact_io import atomic_text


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

    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode
    handle.write("{\n")
    for index, (key, value) in enumerate(payload.items()):
        if index:
            handle.write(",\n")
        handle.write("  " + encode(key) + ": ")
        if key != "rows":
            handle.write(encode(value))
            continue
        handle.write("[\n")
        for position, row in enumerate(rows):
            if position:
                handle.write(",\n")
            handle.write("    ")
            handle.write(encode(row))
        handle.write("\n  ]")
    handle.write("\n}")


def write_tile_table(path, payload):
    """Keep row order, metadata, values and the previous file if encoding fails."""
    target = Path(path)
    if target.is_symlink():
        target = target.resolve()
    with atomic_text(target) as handle:
        _write_table(handle, payload)
