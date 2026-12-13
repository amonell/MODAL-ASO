"""Represent repeated record fields and constant columns once in a large review.

The source, the observation boundaries and the schema for the answer stay
unchanged. Only the model's view of an already encoded context is repacked.
"""
from collections import Counter
import json


RECORD_ENCODING = "lossless_shared_json_v3"
_OPERATORS = frozenset(("$literal", "$ref", "$table", "$concat", "$record"))
_GUIDE = (
    "Read context as the original JSON. Resolve $ref only in shared_values. "
    "$literal keeps its object's keys as data. $concat joins lists and tables in order. "
    "For each $table, pair columns with the values of each row and include every common "
    "field in every row. For $record, the first item names a list in record_columns. "
    "Pair those field names with all remaining items in order. These names describe the "
    "representation only. Cite fields at their original paths in the expanded data."
)


def _spelling(value):
    # Equality alone conflates true, 1 and 1.0 and drops signs from signed zero.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _table(table, encode):
    columns, rows = table["columns"], table["rows"]
    common = {}
    varying = []
    for n, name in enumerate(columns):
        first = _spelling(rows[0][n])
        if (
            len(rows) >= 4
            and (len(rows) - 1) * (1 + len(first)) >= 64
            and all(_spelling(row[n]) == first for row in rows[1:])
        ):
            common[name] = encode(rows[0][n])
        else:
            varying.append(n)
    result = {
        "columns": [columns[i] for i in varying],
        "rows": [[encode(row[i]) for i in varying] for row in rows],
    }
    if common:
        result["common"] = common
    return {"$table": result}


def compact_records(document):
    """Share only identical ordered key sets. Never invent a missing field."""
    counts = Counter()

    def count(value):
        if isinstance(value, dict):
            if "$record" in value:
                # An input already uses our new marker. Leave it in its original format.
                return False
            if len(value) >= 2 and _OPERATORS.isdisjoint(value):
                counts[tuple(value)] += 1
            return all(count(item) for item in value.values())
        if isinstance(value, list):
            return all(count(item) for item in value)
        return True

    if not count(document["context"]) or not all(count(v) for v in document["shared_values"].values()):
        return document
    shapes = {}
    for shape, n in counts.items():
        if n >= 4 and (n - 1) * (len(_spelling(shape)) - 1) > n * 24 + 128:
            shapes[shape] = f"R{len(shapes)+1}"

    def encode(value):
        if isinstance(value, list):
            return [encode(child) for child in value]
        if not isinstance(value, dict):
            return value
        if "$literal" in value:
            return {"$literal": {k: encode(v) for k, v in value["$literal"].items()}}
        if "$table" in value:
            return _table(value["$table"], encode)
        if (name := shapes.get(tuple(value))) is not None:
            return {"$record": [name, *(encode(v) for v in value.values())]}
        return {k: encode(v) for k, v in value.items()}

    return {
        "context_encoding": RECORD_ENCODING,
        "decoding": _GUIDE,
        "record_columns": {name: list(shape) for shape, name in shapes.items()},
        "context": encode(document["context"]),
        "shared_values": {k: encode(v) for k, v in document["shared_values"].items()},
    }


def record_fields(document, values):
    fields = document.get("record_columns")
    if (
        not isinstance(fields, dict)
        or not isinstance(values, list)
        or not values
        or not isinstance(values[0], str)
    ):
        raise ValueError("Invalid evidence record")
    keys = fields.get(values[0])
    if (
        not isinstance(keys, list)
        or not keys
        or not all(isinstance(k, str) for k in keys)
        or len(set(keys)) != len(keys)
        or not _OPERATORS.isdisjoint(keys)
        or len(keys) != len(values) - 1
    ):
        raise ValueError("Unknown or malformed evidence record columns")
    return zip(keys, values[1:])
