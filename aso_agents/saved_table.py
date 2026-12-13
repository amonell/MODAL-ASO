"""Stream a saved JSON rows array and fingerprint the exact bytes consumed."""
from __future__ import annotations

import hashlib
import math

import ijson


class _Reader:
    def __init__(self, file):
        self.file = file
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        chunk = self.file.read(size)
        self.digest.update(chunk)
        return chunk


class UniqueFields(dict):
    """Prevent a later JSON key from silently overwriting an earlier value."""

    def __setitem__(self, key, value):
        if key in self:
            raise ValueError(f"Duplicate JSON field {key!r}.")
        super().__setitem__(key, value)


def _check_root(events):
    keys = set()
    for i, (prefix, event, value) in enumerate(events):
        if i == 0 and event != "start_map":
            raise ValueError("Expected a JSON object containing a rows array.")
        if prefix == "" and event == "map_key":
            if value in keys:
                raise ValueError(f"Duplicate JSON field {value!r}.")
            # Empty names and dotted paths can alias ijson's rows.item prefix.
            if not value or value.startswith("rows."):
                raise ValueError("Ambiguous top-level field in saved table.")
            keys.add(value)
        elif prefix == "rows" and event not in ("start_array", "end_array"):
            raise ValueError("Expected an array of records under 'rows'.")
        # Keep integers intact on both backends. Convert decimal values to
        # the same finite binary floats used by the standard JSON loader.
        if event == "number" and not isinstance(value, int):
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("A saved table number is outside the supported range.")
        yield prefix, event, value
    if "rows" not in keys:
        raise ValueError("Expected a saved scored table with a rows array.")


def scan(path, visit):
    """Call visit(index, row) in file order, returning the table digest on success."""
    with path.open("rb") as file:
        reader = _Reader(file)
        events = _check_root(ijson.parse(reader))
        try:
            for index, row in enumerate(ijson.items(events, "rows.item", map_type=UniqueFields), 1):
                if not isinstance(row, dict):
                    raise ValueError(f"Row {index} must be an object.")
                visit(index, row)
        except (ijson.JSONError, OverflowError, UnicodeError) as exc:
            raise ValueError("Invalid JSON in the saved table. Check for truncation and nonfinite numbers.") from exc
    return reader.digest.hexdigest()
