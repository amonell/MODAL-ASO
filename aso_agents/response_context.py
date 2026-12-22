"""Lossless serialization of repeated report evidence for an LLM context.

This changes representation only. The scientific payload, response contract and
delivered artifacts keep their original data and identifiers.
"""
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import groupby
import json

from .response_records import RECORD_ENCODING, compact_records, record_fields


ENCODING = "lossless_shared_json_v1"
SEGMENTED_ENCODING = "lossless_shared_json_v2"
PATH_ENCODING = "lossless_shared_json_v4"
_ENCODINGS = (ENCODING, SEGMENTED_ENCODING, RECORD_ENCODING, PATH_ENCODING)
_MARKERS = {"$ref", "$table", "$literal"}
_SEGMENT_MARKERS = _MARKERS | {"$concat"}
_CONCAT_RULE = (
    "Apply the lossless_shared_json_v1 rules for $ref, $literal and $table. "
    "For $concat, read the enclosed lists and tables in order as one list. "
    "Each table has its own columns. An absent field stays absent."
)
# Two references cost 66 bytes, plus a key and separators in shared_values.
_MIN_SHARED_BYTES = 80
_TABLE_OVERHEAD = len('{"$table":{"columns":[],"rows":[]}}') - len('[]')


def _dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _table_columns(rows):
    """Choose a table when repeated field names offset its wrapper."""
    if len(rows) < 2 or not isinstance(rows[0], dict) or not rows[0]:
        return None
    keys = rows[0].keys()
    # A plain list and a table have identical cell values and row delimiters.
    # Count only the difference in column names and structural punctuation.
    if not all(isinstance(key, str) for key in keys):
        return None
    if (len(rows) - 1) * sum(len(key) + 3 for key in keys) <= _TABLE_OVERHEAD:
        return None
    if all(isinstance(row, dict) and row.keys() == keys for row in rows):
        return list(keys)
    return None


def _group_adjacent_rows(rows):
    """Use each run's own columns. Never pad irregular records with nulls."""
    if len(rows) < 3 or not all(isinstance(row, dict) and row.keys().isdisjoint(_SEGMENT_MARKERS)
                                for row in rows):
        return rows
    parts = []
    # Bound the extra punctuation for a list of lists. Count only field
    # names, so wide evidence values need no second serialization.
    saved = -len('{"$concat":[]}')
    for _, group in groupby(rows, key=dict.keys):
        run = list(group)
        cols = _table_columns(run)
        if cols:
            saved += (len(run)-1)*sum(len(k)+3 for k in cols) - _TABLE_OVERHEAD
            parts.append((run, cols))
        elif parts and parts[-1][1] is None:
            parts[-1][0].extend(run)
        else:
            parts.append((run, None))
    # Avoid another decoding step for a marginal reduction. The smallest
    # accepted saving also covers the once-per-request decoding rule.
    if len(parts) < 2 or saved-2*len(parts) < 1024:
        return rows
    return {"$concat": [
        {"$table": {"columns": cols, "rows": [[row[k] for k in cols] for row in run]}}
        if cols else run for run, cols in parts
    ]}


def encode_response_context(payload, *, min_shared_bytes=_MIN_SHARED_BYTES, group_mixed=True):
    """Store identical values once and encode rectangular object lists as tables.

    References are local JSON pointers, never filesystem or network resources.
    Rows retain their order; only identical column sets are eligible for a table.
    Literal marker objects are escaped, including ones supplied by a requester.
    """
    counts = Counter()
    fingerprints = {}

    def fingerprint(value):
        if isinstance(value, (dict, list)) and id(value) in fingerprints:
            return fingerprints[id(value)]
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
        result = (hashlib.sha256(raw).hexdigest(), len(raw))
        if isinstance(value, (dict, list)):
            fingerprints[id(value)] = result
        return result

    def count(value):
        if not isinstance(value, (dict, list, str)):
            return
        key, size = fingerprint(value)
        if size >= min_shared_bytes:
            counts[key] += 1
            # A shared parent emits its contents once. Counting them again
            # creates references with only one use in the rendered prompt.
            if counts[key] > 1:
                return
        if isinstance(value, dict):
            for child in value.values():
                count(child)
        elif isinstance(value, list):
            columns = _table_columns(value)
            if columns:
                # Table rows emit their cells, never a reference to a row.
                for row in value:
                    for column in columns:
                        count(row[column])
            else:
                for child in value:
                    count(child)

    count(payload)
    shared, identifiers = {}, {}

    def encode(value):
        if not isinstance(value, (dict, list, str)):
            return value
        key, size = fingerprint(value)
        if size >= min_shared_bytes and counts[key] > 1:
            if key not in identifiers:
                identifier = f"E{len(identifiers) + 1:05d}"
                identifiers[key] = identifier
                shared[identifier] = encode_value(value)
            return {"$ref": "#/shared_values/" + identifiers[key]}
        return encode_value(value)

    segmented = False
    markers = _SEGMENT_MARKERS if group_mixed else _MARKERS

    def encode_value(value):
        nonlocal segmented
        if isinstance(value, dict):
            encoded = {key: encode(child) for key, child in value.items()}
            if markers.intersection(value):
                return {"$literal": encoded}
            return encoded
        if isinstance(value, list):
            columns = _table_columns(value)
            if columns:
                return {"$table": {"columns": columns,
                                   "rows": [[encode(row[key]) for key in columns]
                                            for row in value]}}
            rows = [encode(child) for child in value]
            if group_mixed:
                grouped = _group_adjacent_rows(rows)
                if grouped is not rows:
                    segmented = True
                return grouped
            return rows
        return value

    context = encode(payload)
    if segmented:
        return {"context_encoding": SEGMENTED_ENCODING, "decoding": _CONCAT_RULE,
                "context": context, "shared_values": shared}
    return {"context_encoding": ENCODING, "context": context,
            "shared_values": shared}


def _path_groups(payload):
    """Recognize the two source columns of a wide comparison. Leave custom layouts alone."""
    evidence = payload.get("evidence") if isinstance(payload, dict) else None
    if not isinstance(evidence, dict):
        return None
    table, facts = evidence.get("field_table"), evidence.get("shared_facts")
    if (not isinstance(table, dict) or table.get("columns") != ["name", "source_paths", "values", "id_indices"]
            or not isinstance(table.get("rows"), list) or not isinstance(facts, list)
            or not all(isinstance(f, dict) for f in facts)
            or not all(isinstance(row, list) and len(row) == 4 for row in table["rows"])):
        return None
    groups = [f.get("paths") for f in facts] + [row[1] for row in table["rows"]]
    if all(isinstance(g, list) and all(isinstance(x, str) for x in g) for g in groups):
        return groups
    return None


def _map_paths(payload, transform):
    # Only copy the containers on the way to the source columns. A citation,
    # value or user instruction can contain the very same text as a path.
    evidence = payload["evidence"]
    table = evidence["field_table"]
    facts = [dict(f, paths=[transform(p) for p in f["paths"]]) for f in evidence["shared_facts"]]
    rows = [[name, [transform(p) for p in paths], values, ids] for name, paths, values, ids in table["rows"]]
    return dict(payload, evidence=dict(evidence, shared_facts=facts, field_table=dict(table, rows=rows)))


# Limit the number of abbreviations a reader needs to keep track of.
_PATH_KEYS = "ABCDEFGH"


def _source_prefixes(groups):
    counts = Counter()
    for group in groups:
        for path in group:
            if not path.startswith("/"):
                return {}
            # Only consider complete segments. Bound the work for an unusually
            # long label, preserving everything after the prefix verbatim.
            for i, char in enumerate(path[:192]):
                if char == "/" and i > 12:
                    counts[path[:i + 1]] += 1

    chosen = {}

    def savings(prefix):
        # An already shared ancestor would save some of these characters.
        base = max((len(p) for p in chosen.values() if prefix.startswith(p)), default=2)
        return counts[prefix] * (len(prefix) - base) - len(prefix) - 7

    for key in _PATH_KEYS:
        best = max(counts, key=savings, default=None)
        if best is None or savings(best) < 128:
            break
        chosen[key] = best
        # Shorter prefixes no longer need to cover the paths we just shortened.
        n = counts.pop(best)
        for i, char in enumerate(best[:-1]):
            if char == "/" and best[:i + 1] in counts:
                counts[best[:i + 1]] -= n
    return chosen


def _shorten_paths(payload):
    groups = _path_groups(payload)
    if not groups:
        return None
    prefixes = _source_prefixes(groups)
    if not prefixes:
        return None
    longest_first = sorted(prefixes.items(), key=lambda item: len(item[1]), reverse=True)

    def shorten(path):
        for key, prefix in longest_first:
            if path.startswith(prefix):
                return key + "/" + path[len(prefix):]
        return path

    compact = encode_response_context(_map_paths(payload, shorten))
    rule = (
        "Only in evidence.shared_facts paths and field_table source_paths, replace a leading letter "
        "and slash with the exact matching source_prefixes entry. Paths starting with / are complete. "
        "Use expanded paths for citations."
    )
    return _dump({"context_encoding": PATH_ENCODING, "decoding": _CONCAT_RULE + " " + rule,
                  "source_prefixes": prefixes,
                  "context": compact["context"], "shared_values": compact["shared_values"]})


def _expand_paths(payload, prefixes):
    if (not isinstance(prefixes, dict) or not 1 <= len(prefixes) <= len(_PATH_KEYS) or not _path_groups(payload)
            or not all(isinstance(k, str) and len(k) == 1 and k in _PATH_KEYS
                       and isinstance(p, str) and p.startswith("/") and p.endswith("/")
                       for k, p in prefixes.items())):
        raise ValueError("Invalid source prefixes or comparison table")

    def expand(path):
        if path.startswith("/"):
            return path
        key, sep, leaf = path.partition("/")
        if not sep or key not in prefixes:
            raise ValueError("Unknown source path prefix")
        return prefixes[key] + leaf

    return _map_paths(payload, expand)


def decode_response_context(document):
    """Expand our local representation for diagnostics and round-trip checks."""
    version = document.get("context_encoding")
    if version not in _ENCODINGS:
        raise ValueError("Unknown response context encoding")
    shared = document["shared_values"]

    def decode(value, stack=()):
        if isinstance(value, list):
            return [decode(child, stack) for child in value]
        if not isinstance(value, dict):
            return value
        if set(value) == {"$literal"}:
            return {key: decode(child, stack) for key, child in value["$literal"].items()}
        if set(value) == {"$ref"}:
            pointer = value["$ref"]
            if not isinstance(pointer, str) or not pointer.startswith("#/shared_values/"):
                raise ValueError("Only local evidence references are valid")
            identifier = pointer[len("#/shared_values/"):]
            if identifier in stack or identifier not in shared:
                raise ValueError("Cyclic or missing evidence reference")
            return decode(shared[identifier], (*stack, identifier))
        if version == RECORD_ENCODING and set(value) == {"$record"}:
            return {name: decode(cell, stack) for name, cell in record_fields(document, value["$record"])}
        if version in (SEGMENTED_ENCODING, RECORD_ENCODING, PATH_ENCODING) and set(value) == {"$concat"}:
            parts = value["$concat"]
            if not isinstance(parts, list) or not parts:
                raise ValueError("Evidence segments must be a nonempty list")
            rows = []
            for part in parts:
                if not (isinstance(part, list) or isinstance(part, dict) and set(part) == {"$table"}):
                    raise ValueError("Expected a list or table in evidence segments")
                rows.extend(decode(part, stack))
            return rows
        if set(value) == {"$table"}:
            table = value["$table"]
            columns = table["columns"]
            common = table.get("common", {}) if version == RECORD_ENCODING else {}
            if not isinstance(common, dict) or set(columns).intersection(common):
                raise ValueError("Invalid or overlapping common table fields")
            if len(set(columns)) != len(columns):
                raise ValueError("Duplicate evidence table columns")
            rows = []
            for row in table["rows"]:
                if len(row) != len(columns):
                    raise ValueError("Evidence table width mismatch")
                row_data = {key: decode(child, stack) for key, child in zip(columns, row)}
                row_data.update({key: decode(child, stack) for key, child in common.items()})
                rows.append(row_data)
            return rows
        return {key: decode(child, stack) for key, child in value.items()}

    result = decode(document["context"])
    if version == PATH_ENCODING:
        return _expand_paths(result, document.get("source_prefixes"))
    return result


def render_response_context(payload, *, group_mixed=True, share_records=False, context_first=False,
                            record_min_bytes=240_000, share_source_paths=False):
    """Keep ordinary inputs plain and use sharing only when it saves context."""
    plain = _dump(payload)
    reserved = isinstance(payload, dict) and payload.get("context_encoding") in _ENCODINGS
    if not reserved and len(plain.encode("utf-8")) < 24_000:
        return plain
    document = encode_response_context(payload, group_mixed=group_mixed)
    if context_first:
        # Pages for the same request can switch encoding when the columns
        # change. Keep the user's goal before the page-specific format tag.
        document = {"context": document["context"], **document}
    encoded = _dump(document)
    best = encoded if reserved or len(encoded.encode("utf-8")) < len(plain.encode("utf-8")) else plain
    if share_records and group_mixed and len(best.encode("utf-8")) >= record_min_bytes:
        compressed = compact_records(document)
        if context_first:
            compressed = {"context": compressed["context"], **compressed}
        compact = _dump(compressed)
        if len(compact.encode("utf-8")) * 10 <= len(best.encode("utf-8")) * 9:
            best = compact
    if share_source_paths and group_mixed and not context_first and len(best.encode("utf-8")) >= 24_000:
        compact = _shorten_paths(payload)
        if compact and len(compact.encode("utf-8")) * 10 <= len(best.encode("utf-8")) * 9:
            return compact
    return best


def panel_reference_alignment_summary(row):
    """Preserve each reference/context/orientation when thinning panel evidence.

    A primary-reference mapping label cannot represent a multi-reference result.
    These are summaries of retained records, not an additional alignment search
    or an inference about activity. Missing identity metadata stays missing.
    """
    groups = {}
    for field in ("mapping_hits", "near_match_candidates"):
        for hit in row.get(field) or []:
            identity = hit.get("reference_identity") or {}
            context = {
                "transcript_id": identity.get("transcript_id") or hit.get("transcript_id"),
                "species": identity.get("species"), "assembly": identity.get("assembly"),
                "version_attested": identity.get("version_attested"),
                "reference_source": identity.get("reference_source"),
                "rna_context": hit.get("rna_context"), "mapping_scope": hit.get("mapping_scope"),
                "strand": hit.get("strand"), "match_orientation": hit.get("match_orientation"),
            }
            key = _dump(context)
            if key not in groups:
                groups[key] = {**context, "exact_mapping_record_count": 0,
                               "retained_near_match_record_count": 0,
                               "minimum_retained_mismatches": None,
                               "recorded_requested_site_overlaps": [],
                               "has_recorded_reference_junction": False}
            group = groups[key]
            exact = field == "mapping_hits"
            group["exact_mapping_record_count" if exact else "retained_near_match_record_count"] += 1
            mismatch = 0 if exact else hit.get("mismatch_count")
            if isinstance(mismatch, int) and not isinstance(mismatch, bool) and mismatch >= 0:
                previous = group["minimum_retained_mismatches"]
                group["minimum_retained_mismatches"] = mismatch if previous is None else min(previous, mismatch)
            for overlap in hit.get("requested_site_overlaps") or []:
                if overlap not in group["recorded_requested_site_overlaps"]:
                    group["recorded_requested_site_overlaps"].append(deepcopy(overlap))
            group["has_recorded_reference_junction"] |= bool(hit.get("reference_junctions_spanned"))
    return {"groups": list(groups.values()),
            "scope": "All retained source records grouped by recorded reference identity, RNA context, strand and query orientation. Record counts may include repeated windows. Missing groups or identity fields are not evidence of a negative search or biological inactivity."}


def evaluation_response_batches(payload, *, target_context_bytes=240_000):
    """Partition a large panel at observation boundaries without sampling rows.

    Each assessment receives its complete original row and citation dictionary.
    A panel overview retains every other scientific/measurement field while
    avoiding repeated exhaustive alignment lists. No rank or biological verdict
    is computed here. The original complete payload remains the delivery source.
    """
    summary = payload.get("evaluation_summary") or {}
    rows = summary.get("provided_asos") or []
    if (payload.get("task_type") != "evaluate_existing_aso_set" or len(rows) < 2
            # Keep observation boundaries stable when only the wire format changes.
            or len(render_response_context(payload, group_mixed=False).encode("utf-8")) <= target_context_bytes):
        return [payload]
    ids = [row.get("input_row_id") for row in rows]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Large evaluation panels require distinct source input_row_id values")
    repeated_detail = {"mapping_hits", "near_match_candidates", "evidence_inventory",
                       "reference_tokens", "measurement_tokens"}
    overview = []
    for row in rows:
        item = {key: deepcopy(value) for key, value in row.items() if key not in repeated_detail}
        item["alignment_inventory_counts"] = {
            "exact_mapping_count": len(row.get("mapping_hits") or []),
            "retained_near_match_count": len(row.get("near_match_candidates") or []),
            "scope": "Counts of recorded retained hypotheses; not activity or an exhaustive binding count.",
        }
        item["reference_alignment_summary"] = panel_reference_alignment_summary(row)
        overview.append(item)
    shared_summary = {key: value for key, value in summary.items()
                      if key not in {"provided_asos", "measurement_evidence", "provided_aso_count"}}
    evidence = summary.get("measurement_evidence") or {}
    batches = []
    for row in rows:
        part = {key: deepcopy(value) for key, value in payload.items() if key != "evaluation_summary"}
        part_summary = deepcopy(shared_summary)
        # Put the shared panel before the record that differs on every call.
        # The source rows, comparison order and per-row citations stay intact.
        part_summary.update(provided_aso_count=1, full_panel_observation_count=len(rows),
                            panel_comparison_overview=deepcopy(overview))
        part_summary["assessment_scope"] = (
            "Return an assessment only for the observation in provided_asos. Its complete retained "
            "alignment evidence and original citation tokens are supplied. The panel_comparison_overview "
            "contains the other observations' recorded measurements, identities, chemistry and reference "
            "context for evidence-limited comparative ranking; its exhaustive alignment lists are assessed "
            "in their own observation requests. Do not supply assessments or borrow alignment citations "
            "for those other rows. Use recorded panel ranks only in their stated scope; if the available "
            "comparison evidence is insufficient, leave the ranking uncertain. No observation is discarded."
        )
        part_summary["provided_asos"] = [deepcopy(row)]
        part_summary["measurement_evidence"] = {
            key: deepcopy(value) for key, value in evidence.items()
            if value.get("input_row_id") == row["input_row_id"]
        }
        part["evaluation_summary"] = part_summary
        batches.append(part)
    return batches


def merge_evaluation_responses(responses, payload):
    """Assemble original per-observation judgments, without another science draw."""
    from .input_rows import assessment_coverage_errors, assessment_row_lookup
    assessments = [deepcopy(item) for response in responses
                   for item in response.get("evaluation_assessments") or []]
    rows = (payload.get("evaluation_summary") or {}).get("provided_asos") or []
    errors = assessment_coverage_errors(assessments, rows)
    if errors:
        raise ValueError("Evaluation response assembly failed: " + "; ".join(errors))
    resolve = assessment_row_lookup(rows)
    by_id = {resolve(item)["input_row_id"]: item for item in assessments}
    merged = {"evaluation_assessments": [by_id[row["input_row_id"]] for row in rows]}
    for key in ("answer_summary", "markdown"):
        values = [str(response.get(key) or "").strip() for response in responses]
        merged[key] = "\n\n".join(dict.fromkeys(value for value in values if value))
    for key in ("assumptions", "limitations", "evidence_refs", "suggested_followups"):
        values, seen = [], set()
        for response in responses:
            supplied = response.get(key) or []
            for value in supplied if isinstance(supplied, list) else [supplied]:
                identity = _dump(value)
                if identity not in seen:
                    values.append(deepcopy(value))
                    seen.add(identity)
        merged[key] = values
    # Preserve every original component, including unexpected model commentary.
    merged["original_component_responses"] = deepcopy(responses)
    return merged
