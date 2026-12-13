"""Describe recorded prediction methods for readers of a supplied-panel report."""
from html import escape
from itertools import groupby
import json

from .splice_prediction_records import METHOD_FIELDS


_BACKENDS = {"splicetransformer": "SpliceTransformer", "openspliceai": "OpenSpliceAI"}
_OPERATIONS = {
    "span_deletion_with_output_zero_padding": "a span deletion with zero padding of the prediction",
    "length_preserving_N_mask": "an N mask that preserves sequence length",
    "same_length_repeat_replacement": "a repeated sequence of equal length",
}


def _label(value):
    if not isinstance(value, str) or not value.strip():
        return ""
    return escape(" ".join(value.split())).replace("`", "&#96;").replace("|", "&#124;")


def _rows(numbers):
    ranges = []
    for _, group in groupby(enumerate(numbers), key=lambda pair: pair[1] - pair[0]):
        values = [n for i, n in group]
        ranges.append(str(values[0]) if len(values) == 1 else f"{values[0]}–{values[-1]}")
    return ("Row " if len(numbers) == 1 else "Rows ") + ", ".join(ranges)


def _description(method):
    backend = _label(method.get("splice_eval_backend"))
    predictor = _BACKENDS.get(backend.lower(), backend)
    species = _label(method.get("splice_eval_species"))
    model = _label(method.get("splice_eval_model"))
    transcript = _label(method.get("splice_reference_transcript"))
    scope = _label(method.get("splice_reference_scope")).replace("_", " ")
    changes = method.get("perturbation_model")
    if isinstance(changes, str):
        try:
            changes = json.loads(changes)
        except ValueError:
            changes = None
    if not isinstance(changes, dict):
        changes = {}
    if not (predictor or model or changes):
        return "The prediction method was not recorded."
    identity = ", ".join(
        item
        for item in (predictor or "Predictor unspecified", species, model, transcript, scope)
        if item
    )
    details = [identity + "."]
    for key, suffix in (("first", "_deletion"), ("second", "_replacement")):
        operation = _label(changes.get(key))
        what = _OPERATIONS.get(operation, operation)
        details.append(
            f"Fields ending in `{suffix}` describe {what}."
            if what
            else f"The operation for `{suffix}` was not recorded."
        )
    for key, label in (
        ("context_len", "Context setting"),
        ("flanking_size_bp", "Flanking size setting"),
    ):
        value = changes.get(key)
        if type(value) is int and value > 0:
            details.append(f"{label} of {value:,} bases.")
    return " ".join(details)


def filter_notes(rows):
    """Give membership in the filtered table separately from measurement availability."""
    groups = {}
    for number, row in enumerate(rows, 1):
        status = (row.get("splice_eval_summary") or {}).get("parameter_filter_status")
        if status in ("excluded", "retained", "unknown"):
            groups.setdefault(status, []).append(number)
    if not groups:
        return []
    lines = [
        "## Parameter filter",
        "",
        "The filter applies after prediction. Each input keeps its recorded measurements.",
        "",
    ]
    for status, numbers in groups.items():
        lines.append(f"- **{_rows(numbers)}.** Filter status is {status}.")
    return lines + [""]


def prediction_method_notes(indexed):
    """Group matching method records, never transferring a method between input rows."""
    groups = {}
    for number, row in indexed:
        summary = row.get("splice_eval_summary")
        record = summary if isinstance(summary, dict) else row
        method = {key: record[key] for key in METHOD_FIELDS if key in record}
        key = json.dumps(method, ensure_ascii=False, sort_keys=True)
        groups.setdefault(key, []).append(number)
    if not groups:
        return []
    lines = ["## Prediction methods by input row", ""]
    for key, numbers in groups.items():
        lines.append(f"- **{_rows(numbers)}.** {_description(json.loads(key))}")
    return lines + [""]
