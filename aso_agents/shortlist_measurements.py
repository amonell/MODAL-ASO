"""Keep the identifiers beside a measurement in a sparse evidence packet.

A path can occur for several candidates, and each can have a different site.
Use only siblings of the original value on that candidate's own record. Keep
the citation table and all nominated values intact, including missing cells.
"""
from copy import deepcopy
import json
import re

_INDEX = r"(?:0|[1-9][0-9]*)"
_CONTEXT = rf"/contexts/{_INDEX}/"
_RECORD = re.compile(
    _CONTEXT
    + rf"(?:safeguard_report|candidate_assessment/splice_safeguards/reports|source_annotations/primary_targets)/{_INDEX}"
)
_EFFECT = re.compile(_CONTEXT + rf"selected_effect_evidence/{_INDEX}")
_SITE = re.compile(_CONTEXT + rf"source_annotations/splice_site_deltas/{_INDEX}")
_COLUMNS = re.compile(_CONTEXT + "source_annotations")
_LABEL = re.compile(r"(?:acceptor|donor)@[1-9][0-9]*")
_ENDPOINT = re.compile(r"delta_(donor|acceptor|inclusion)_(?:deletion|replacement)")
_PAIR = {"delta_deletion", "delta_replacement"}
_EXON = re.compile(_CONTEXT + rf"exon_objective_evidence/{_INDEX}/measurements/{_INDEX}")
_SAFEGUARD = re.compile(_CONTEXT + rf"(?:safeguard_report|candidate_assessment/splice_safeguards/reports)/{_INDEX}")


def writing_guide(evidence):
    """Index existing short citations only. Same-valued columns can mean different things.

    An ID points to a column, never to a common value or a common site across
    candidates. Only the current packet can supply a citation after a repair.
    """
    predictions, checks = [], {}
    for row in evidence.get("facts", ()):
        paths = row.get("paths") if isinstance(row, dict) else None
        if not isinstance(paths, dict):
            continue
        for token, path in paths.items():
            if not isinstance(token, str) or not re.fullmatch(r"f_[1-9][0-9]{0,8}", token) or not isinstance(path, str):
                continue
            prefix, _, field = path.rpartition("/")
            owner = prefix.removesuffix("/prediction")
            if field == "directional_mean" and prefix != owner:
                if _EFFECT.fullmatch(owner):
                    predictions.append("site mean " + token)
                if _EXON.fullmatch(owner):
                    predictions.append("exon mean " + token)
            elif field == "values" and prefix != owner and _EFFECT.fullmatch(owner):
                predictions.append("site changes " + token)
            elif field == "values" and _EXON.fullmatch(owner):
                predictions.append("paired exon changes " + token)
            elif field in {"values", "note", "position"} and _SAFEGUARD.fullmatch(prefix):
                checks.setdefault(prefix, {})[field] = token
    groups = [", ".join(name + " " + record[name] for name in ("values", "note", "position") if name in record)
              for record in checks.values() if "values" in record]
    if not (predictions or groups):
        return ""
    index = ". ".join(predictions + groups)
    # Avoid privileging the first contexts or adding a large second directory.
    if len(index) > 650:
        return ""
    return (
        "\nPrediction column index (changes, directional means and safeguard records). " + index + ".\n"
        "Check available_for and each candidate's own context and values before citing. "
        "Cite the site or exon column for the stated prediction even when two numbers match. "
        "Label predictions as estimates. For a change opposing the goal, check the matching "
        "note and cite the source of the direction as well as the values. Leave missing evidence open.\n"
    )

_GUIDE = (
    "Each measurement_context item identifies the same saved record for the listed candidate IDs. "
    "Append each field name to its path. Use those names only for the measurements listed on that record. "
    "A canonical label identifies a record. For an endpoint measurement use the named endpoint and its own position. "
    "Keep delta_names in the recorded column order, including positions with missing values. "
    "If an identity is missing or inconsistent, leave it unresolved. Do not borrow a site from a different record."
)


def _parallel_names(names, values):
    def parts(value):
        if isinstance(value, str):
            return value.split(",")
        if isinstance(value, list) and all(
            type(v) in (str, int, float, type(None)) and "," not in str(v) for v in value
        ):
            return value
        return []

    labels = parts(names)
    if (
        not labels
        or len(labels) != len(parts(values))
        or not all(isinstance(v, str) and _LABEL.fullmatch(v.strip()) for v in labels)
    ):
        return False
    return len(set(v.strip() for v in labels)) == len(labels)


def _neighbors(path, value, source):
    parent, _, field = path.rpartition("/")
    if field in _PAIR and _COLUMNS.fullmatch(parent):
        if _parallel_names(source.get(parent + "/delta_names"), value):
            return parent, field, ("delta_names",)
    elif (field in _PAIR or field == "values") and _RECORD.fullmatch(parent):
        return parent, field, ("label", "site_kind", "position", "status")
    elif field in {"values", "mean_delta", "directional_mean"} and parent.endswith("/prediction"):
        owner = parent.removesuffix("/prediction")
        if _EFFECT.fullmatch(owner):
            return owner, "prediction/" + field, ("label",)
    elif _ENDPOINT.fullmatch(field) and _SITE.fullmatch(parent):
        return (
            parent,
            field,
            ("canonical_label", "site_kind", "evaluation_status", "donor/position", "acceptor/position"),
        )
    return None


def _identifier(key, value):
    if key in {"label", "canonical_label"}:
        return isinstance(value, str) and bool(_LABEL.fullmatch(value))
    if key == "delta_names":
        return True  # Both full columns have already been checked.
    if key.endswith("position"):
        return type(value) is int and value > 0
    return isinstance(value, str) and bool(value.strip())


def _records(source, shown):
    records = {}
    for path, value in shown.items():
        if "/delta_" not in path and not path.endswith(("/values", "/mean_delta", "/directional_mean")):
            continue
        neighbors = _neighbors(path, value, source)
        if not neighbors or path not in source or isinstance(value, dict):
            continue
        # A partial slice, mismatched value or bool in place of a zero
        # cannot establish the complete measurement behind this pointer.
        if source[path] is not value and (
            type(source[path]) is not type(value)
            or json.dumps(source[path], allow_nan=False) != json.dumps(value, allow_nan=False)
        ):
            continue
        parent, field, keys = neighbors
        if parent not in records:
            fields = {}
            for key in keys:
                sibling = parent + "/" + key
                if sibling not in shown and sibling in source and _identifier(key, source[sibling]):
                    fields[key] = source[sibling]
            records[parent] = (fields, [])
        records[parent][1].append(field)
    for parent, (fields, measurements) in records.items():
        if fields:
            yield {"path": parent, "measurements": sorted(measurements), "fields": fields}


def measurement_context(originals, visible, ids):
    """Supply exact missing names without creating new aliases or changing the available_for masks."""
    groups = {}
    for original, view, key in zip(originals, visible, ids, strict=True):
        if "review_facts" not in original:
            continue
        for note in _records(original["facts"], view["facts"]):
            identity = json.dumps(
                note, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            if identity not in groups:
                groups[identity] = {"ids": [], **deepcopy(note)}
            groups[identity]["ids"].append(key)
    if not groups:
        return {}
    return {"measurement_context": list(groups.values()), "measurement_guide": _GUIDE}
