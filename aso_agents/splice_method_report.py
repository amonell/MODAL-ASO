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


def _changes(method):
    changes = method.get("perturbation_model")
    if isinstance(changes, str):
        try:
            changes = json.loads(changes)
        except ValueError:
            changes = None
    return changes if isinstance(changes, dict) else {}


_DISPLAY_OPERATIONS = {
    "span_deletion_with_output_zero_padding": "Span deletion with zero padding of the prediction",
    "length_preserving_N_mask": "N mask with unchanged sequence length",
    "same_length_repeat_replacement": "Replacement with an equal-length repeat",
}


def explorer_method(source):
    """Map the two saved fields in order. Neither the species nor the field name identifies an operation."""
    method = source
    summary = source.get("splice_eval_summary")
    if isinstance(summary, dict) and not any(k in source for k in METHOD_FIELDS):
        method = summary
    changes = _changes(method)
    backend = method.get("splice_eval_backend")
    backend = backend.strip() if isinstance(backend, str) else ""
    predictor = _BACKENDS.get(backend.lower(), backend)
    names = (predictor, method.get("splice_eval_species"), method.get("splice_eval_model"))
    identity = ", ".join(s.strip() for s in names if isinstance(s, str) and s.strip())
    operations = [changes.get(key) if isinstance(changes.get(key), str) else None for key in ("first", "second")]
    labels = [_DISPLAY_OPERATIONS.get(code, f"Simulation {i} (method unknown)")
              for i, code in enumerate(operations, 1)]
    settings = []
    for field, caption in (("context_len", "Context setting"), ("flanking_size_bp", "Flanking size setting")):
        n = changes.get(field)
        if type(n) is int and n > 0:
            settings.append(f"{caption} of {n:,} bases")
    return {"predictor": identity, "operations": operations, "labels": labels, "settings": ". ".join(settings)}


def _description(method):
    backend = _label(method.get("splice_eval_backend"))
    predictor = _BACKENDS.get(backend.lower(), backend)
    species = _label(method.get("splice_eval_species"))
    model = _label(method.get("splice_eval_model"))
    transcript = _label(method.get("splice_reference_transcript"))
    scope = _label(method.get("splice_reference_scope")).replace("_", " ")
    changes = _changes(method)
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
