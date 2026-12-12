"""Decode a single model-generated JSON value without interpreting surrounding prose."""
from __future__ import annotations

import json
import re


_FENCED_JSON = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.I | re.S)


def _object_without_duplicates(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Ambiguous JSON response with a repeated key")
        result[key] = value
    return result


def _invalid_number(_):
    raise ValueError("Non-finite number in structured model response")


def load_model_json(text: str):
    """Accept raw JSON or exactly one fenced JSON block. Leave validation to the caller."""
    raw = text.strip()
    match = _FENCED_JSON.fullmatch(raw)
    if match:
        raw = match.group(1)
    return json.loads(raw, object_pairs_hook=_object_without_duplicates, parse_constant=_invalid_number)
