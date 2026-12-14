"""Reconcile the measurement table and its separately filtered view by input identity."""
import json
from pathlib import Path

from .input_rows import assessment_row_lookup
from .splice_prediction_records import METHOD_FIELDS, METRICS


def _read(path):
    if not path:
        return None
    try:
        payload = json.loads(Path(path).read_bytes())
    except (OSError, TypeError, ValueError):
        return None
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        return payload["rows"]
    return None


def _aligned(rows, tiles, transcript):
    """Preserve every input slot. A conflicting or duplicate result cannot fill it."""
    resolve = assessment_row_lookup(tiles)
    positions = {id(tile): i for i, tile in enumerate(tiles)}
    assigned = {}
    valid = rows is not None
    for row in rows or []:
        if not isinstance(row, dict):
            valid = False
            continue
        name = str(row.get("name") or row.get("Name") or "").strip()
        row_id = row.get("input_row_id")
        tile = (
            resolve({"name": name, "input_row_id": row_id})
            if name and ("input_row_id" not in row or isinstance(row_id, str) and row_id.strip())
            else None
        )
        if tile is None:
            valid = False
            continue
        i = positions[id(tile)]
        if (
            i in assigned
            or row.get("splice_reference_transcript") not in (None, "", transcript)
            or any(
                k in row and k in tile and (type(row[k]) is not type(tile[k]) or row[k] != tile[k])
                for k in ("Chrom", "Start", "End", "Strand", "Sequence")
            )
        ):
            assigned[i] = None
            valid = False
        else:
            assigned[i] = row
    return assigned, valid


def _observations(row):
    """Extra downstream annotations may differ but the measured record cannot."""
    fields = (
        *METHOD_FIELDS,
        *METRICS,
        "supplied_variant_overlap",
        "population_variant_screen",
        "delta_names",
        "splice_site_deltas",
        "splice_eval_status",
        "splice_eval_skip_reason",
    )
    return json.dumps({k: row[k] for k in fields if k in row}, sort_keys=True)


def supplied_splice_results(tiles, evaluation, transcript):
    """Return the prediction and separate filter membership for each submitted tile.

    Use only the paths returned by this particular call. Never infer absence from
    an unreadable table, or use a filtered row to replace a conflicting result.
    """
    filtered_path = evaluation.get("scored_tiles_path")
    original_path = evaluation.get("scored_tiles_path_unfiltered")
    info = evaluation.get("constraint_filtering")
    if not isinstance(info, dict):
        info = {} if info is None else {"error": "invalid_filter_report"}
    table = _read(filtered_path)
    complete = _read(original_path) if original_path else table
    results, verified = _aligned(complete, tiles, transcript)
    warnings = []
    status = [None] * len(tiles)
    if original_path or info.get("applied") or info.get("error"):
        subset, valid = _aligned(table, tiles, transcript)
        consistent = (
            verified
            and not info.get("error")
            and not (info.get("changed") and not original_path)
            and valid
            and len(results) == len(tiles)
            and all(
                i in results and _observations(r) == _observations(results[i]) for i, r in subset.items()
            )
            and all(
                info.get(k, n) == n
                for k, n in (
                    ("total_count", len(tiles)),
                    ("kept_count", len(subset)),
                    ("removed_count", len(tiles) - len(subset)),
                )
            )
        )
        if consistent:
            status = ["retained" if i in subset else "excluded" for i in range(len(tiles))]
        else:
            status = ["unknown"] * len(tiles)
            warnings.append(
                "The parameter filter could not be reconciled with the complete splice results. Filter membership is unknown."
            )
            if complete is None and valid:
                results = subset
    missing = len(tiles) - sum(row is not None for row in results.values())
    if missing:
        warnings.append(
            f"No unambiguous splice result was available for {missing} of {len(tiles)} submitted rows."
        )
    elif not verified and complete is not None:
        warnings.append("Some splice results did not match any submitted row and were ignored.")
    return [(results.get(i), state) for i, state in enumerate(status)], warnings
