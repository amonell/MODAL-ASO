"""Replay explicit criteria on a saved splice table without an LLM or reference downloads."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import tempfile

from .saved_table import UniqueFields, scan


def _object(entries):
    obj = UniqueFields()
    for key, value in entries:
        obj[key] = value
    return obj


def _read(path):
    # Parse and hash the same bytes. Never reopen an input to make a decision.
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=_object)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return data, hashlib.sha256(raw).hexdigest()


@contextmanager
def _destination(path):
    """Create a complete file without replacing existing files or following output links."""
    if os.path.lexists(path):
        raise FileExistsError(f"Choose a new output name. {path} already exists.")
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        stage = Path(staging) / "result.json"
        with stage.open("w", encoding="utf-8") as stream:
            yield stream
        os.link(stage, path)


def _publish(path, value):
    with _destination(path) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _check_record(row, index):
    from .splice_recommendations import finite_number

    for key in ("splice_eval_status", "shared_context_label", "shared_context_site_kind"):
        if row.get(key) is not None and not isinstance(row[key], str):
            raise ValueError(f"Row {index} has an invalid {key}.")
    for key in ("shared_context_delta", "shared_context_abs_delta"):
        if row.get(key) not in (None, "") and finite_number(row[key]) is None:
            raise ValueError(f"Row {index} needs a finite number or a missing value in {key}.")
    covers = row.get("shared_context_covers_all")
    if covers is not None and not isinstance(covers, bool):
        raise ValueError(f"Row {index} has an invalid shared_context_covers_all flag.")
    raw = row.get("splice_site_deltas")
    if isinstance(raw, str) and raw:
        try:
            raw = json.loads(raw, object_pairs_hook=_object)
        except ValueError as exc:
            raise ValueError(f"Row {index} has malformed splice_site_deltas.") from exc
    if raw not in (None, "") and (not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw)):
        raise ValueError(f"Row {index} needs a list of records in splice_site_deltas.")
    return raw


def _observations(row, index):
    from .splice_strategy_router_agent import _parse_site_metrics

    # Older exports use comma-separated columns. Preserve positions of missing
    # entries when reading arrays with the same parser, including measured zero.
    adapted = dict(row, splice_site_deltas=_check_record(row, index))
    for column in ("delta_names", "delta_deletion", "delta_replacement"):
        cells = row.get(column)
        if isinstance(cells, dict) or (column == "delta_names" and cells is not None
                                      and not isinstance(cells, (list, str))):
            raise ValueError(f"Row {index} has an invalid {column} column.")
        if isinstance(cells, list):
            if any(isinstance(value, (list, dict)) or "," in str(value) for value in cells):
                raise ValueError(f"Row {index} has an ambiguous cell in {column}.")
            adapted[column] = ",".join("" if value is None else str(value) for value in cells)
    names = [s.strip() for s in str(adapted.get("delta_names") or "").split(",") if s.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"Row {index} contains a duplicate site label.")
    try:
        metrics = _parse_site_metrics(adapted)
    except (TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Row {index} has invalid site records.") from exc
    status = str(row.get("splice_eval_status") or "").strip().lower()
    available = status in {"", "ok", "evaluated", "scored", "complete", "completed", "success"}
    return {m["label"]: (m["delta_deletion"], m["delta_replacement"]) if available else (None, None)
            for m in metrics}


def _coverage_summary(total, complete, by_site):
    """Report availability only. Bounds and shared context enter the separate row decision."""
    absent = sorted(label for label, count in by_site.items() if not count)
    if absent:
        status = "missing_site_measurements"
        message = (
            "At least one site lacks the required measurements in every row. "
            "Changing a threshold cannot supply missing measurements."
        )
    elif not complete:
        status = "no_joint_measurements"
        message = (
            "Each site has the required measurements in at least one row. "
            "No row has them at every site together. "
            "Changing a threshold cannot supply missing measurements."
        )
    else:
        status = "complete" if complete == total else "partial"
        message = (
            f"{complete:,} of {total:,} rows have all required measurements. "
            "The separate row decisions show which rows meet the criteria."
        )
    return {
        "status": status,
        "message": message,
        "rows_with_all_required_values": complete,
        "rows_missing_required_values": total - complete,
        "rows_with_required_values_by_site": dict(sorted(by_site.items())),
        "sites_missing_required_values": absent,
    }


def _table(path, plan=None, on_row=None, *, coverage=False):
    counts = Counter()
    total = 0
    complete = 0
    required = {}
    if coverage:
        # The direction check can use either primary value. Preservation
        # needs both values, even if one already violates the bound.
        required = {plan["primary_site"]: 1, **{g["label"]: 2 for g in plan["safeguards"]}}
    by_site = dict.fromkeys(required, 0)

    def visit(index, row):
        nonlocal total, complete
        total = index
        metrics = _observations(row, index)
        present = 0
        for label, pair in metrics.items():
            values = sum(v is not None for v in pair)
            counts[label] += int(values > 0)
            if label in required and values >= required[label]:
                by_site[label] += 1
                present += 1
        if coverage and present == len(required):
            complete += 1
        if on_row is not None:
            on_row(index, row, metrics)

    fingerprint = scan(path, visit)
    if plan is not None:
        if fingerprint != plan["sha256"]:
            raise ValueError("The scored table has changed since export. Check the source and export a new plan.")
        for label in [plan["primary_site"], *(g["label"] for g in plan["safeguards"])]:
            if label not in counts:
                raise ValueError(f"Unknown site {label!r}. Check labels with 'modal-aso plan inspect'.")
    return {
        "sha256": fingerprint,
        "input_rows": total,
        "available_sites": sorted(counts),
        "measured_rows_by_site": dict(sorted(counts.items())),
        **({"measurement_coverage": _coverage_summary(total, complete, by_site)} if coverage else {}),
    }


def _validate(plan, labels=None):
    keys = {"version", "scored_table", "sha256", "primary_site", "direction", "minimum_delta", "safeguards"}
    if set(plan) != keys or type(plan["version"]) is not int or plan["version"] != 1:
        raise ValueError("Invalid fields or version. Start with a plan from 'modal-aso plan export'.")
    def valid(label):
        return isinstance(label, str) and bool(label.strip()) and (labels is None or label in labels)

    if not valid(plan["primary_site"]) or plan["direction"] not in ("increase", "decrease"):
        raise ValueError("Choose a site listed by 'modal-aso plan inspect' and a direction of increase or decrease.")
    minimum = plan["minimum_delta"]
    if type(minimum) not in (int, float) or not 0 < minimum <= 1:
        raise ValueError("minimum_delta must be a number greater than zero and at most one.")
    if not isinstance(plan["safeguards"], list):
        raise ValueError("safeguards must be a list.")
    seen = {plan["primary_site"]}
    for guard in plan["safeguards"]:
        if (not isinstance(guard, dict) or set(guard) != {"label", "max_abs_delta"}
                or not valid(guard["label"]) or guard["label"] in seen
                or type(guard["max_abs_delta"]) not in (float, int) or not 0 <= guard["max_abs_delta"] <= 1):
            raise ValueError("Each protected site needs a distinct table label and an absolute bound in [0, 1].")
        seen.add(guard["label"])


def _decision(index, row, metrics, plan):
    from .splice_recommendations import finite_number
    from .splice_strategy_router_agent import _direction_passes, _shared_context_blocked

    label = plan["primary_site"]
    deletion, replacement = metrics.get(label, (None, None))
    if deletion is None and replacement is None:
        primary = "unmeasured"
    elif _direction_passes(plan["direction"], deletion, replacement, plan["minimum_delta"]):
        primary = "pass"
    else:
        primary = "below_threshold"
    safeguards = []
    for guard in plan["safeguards"]:
        a, b = metrics.get(guard["label"], (None, None))
        # Match the route check's tolerance and require both measurements.
        if any(v is not None and abs(v) > guard["max_abs_delta"] + 1e-9 for v in (a, b)):
            status = "outside_bound"
        elif a is None or b is None:
            status = "unmeasured"
        else:
            status = "pass"
        safeguards.append({**guard, "delta_deletion": a, "delta_replacement": b, "status": status})
    context = {
        "label": row.get("shared_context_label"), "site_kind": row.get("shared_context_site_kind"),
        "delta": finite_number(row.get("shared_context_delta")),
        "abs_delta": finite_number(row.get("shared_context_abs_delta")),
        "covers_all": row.get("shared_context_covers_all"),
    }
    blocked = _shared_context_blocked(
        context["label"], context["delta"], context["abs_delta"], target_labels={label},
        shared_kind=context["site_kind"], shared_covers_all=context["covers_all"],
        configured_guard_labels={g["label"] for g in safeguards},
    )
    return {
        "input_row": index, "aso_id": row.get("aso_id"), "splice_eval_status": row.get("splice_eval_status"),
        "skip_reason": row.get("splice_eval_skip_reason"),
        "primary": {"label": label, "delta_deletion": deletion, "delta_replacement": replacement, "status": primary},
        "safeguards": safeguards,
        "shared_context_blocked": blocked, "shared_context": context,
        "selected": primary == "pass" and all(g["status"] == "pass" for g in safeguards) and not blocked,
    }


def _replay(table_path, plan, plan_sha, output_path):
    # Spool qualifying input records to an unpublished file as they arrive.
    # Only the much smaller explanations need to remain in memory.
    decisions = []
    selected = 0
    with _destination(output_path) as stream:
        stream.write('{\n  "rows": [')

        def save(index, row, metrics):
            nonlocal selected
            decision = _decision(index, row, metrics, plan)
            decisions.append(decision)
            if decision["selected"]:
                stream.write(",\n" if selected else "\n")
                json.dump(row, stream, ensure_ascii=False, allow_nan=False)
                selected += 1

        info = _table(table_path, plan, save, coverage=True)
        measured = info["measured_rows_by_site"][plan["primary_site"]]
        stream.write("\n  ]")
        details = {
            "plan": plan, "plan_sha256": plan_sha, "input_rows": info["input_rows"],
            "primary_site_measured_rows": measured, "status": "measured" if measured else "unmeasured",
            "measurement_coverage": info["measurement_coverage"],
            "selected_count": selected, "decisions": decisions,
        }
        for key, value in details.items():
            stream.write(f',\n  "{key}": ')
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n}\n")


def cli(argv):
    parser = argparse.ArgumentParser(prog="modal-aso plan", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    example = sub.add_parser("example", help="Write the built-in four-row example")
    example.add_argument("--out", type=Path, required=True)
    inspect = sub.add_parser("inspect", help="List site labels and measurement coverage")
    inspect.add_argument("table", type=Path)
    export = sub.add_parser("export", help="Write an editable plan linked to a scored table")
    export.add_argument("table", type=Path)
    export.add_argument("--site", required=True)
    export.add_argument("--direction", choices=("increase", "decrease"), required=True)
    export.add_argument("--protect", nargs=2, action="append", default=[], metavar=("SITE", "MAX_ABS_DELTA"))
    export.add_argument("--minimum-delta", type=float, default=0.02, help="Minimum signed change (default 0.02)")
    export.add_argument("--out", type=Path, required=True)
    validate = sub.add_parser("validate", help="Check the input digest, labels and bounds")
    validate.add_argument("plan", type=Path)
    validate.add_argument("--coverage", action="store_true",
                          help="Count rows with all measurements needed by the plan, before applying thresholds")
    run = sub.add_parser("run", help="Check every row against this exact plan")
    run.add_argument("plan", type=Path)
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "example":
        example_file = files("aso_agents").joinpath("resources", "tutorial", "scored.json")
        _publish(args.out, json.loads(example_file.read_bytes()))
        return 0
    if args.action in {"inspect", "export"}:
        info = _table(args.table)
        if args.action == "inspect":
            print(json.dumps(info, indent=2))
            return 0
        plan = {
            "version": 1, "scored_table": os.path.relpath(args.table.resolve(), args.out.parent.resolve()),
            "sha256": info["sha256"], "primary_site": args.site, "direction": args.direction,
            "minimum_delta": args.minimum_delta,
            "safeguards": [{"label": label, "max_abs_delta": float(bound)} for label, bound in args.protect],
        }
        _validate(plan, info["available_sites"])
        _publish(args.out, plan)
        return 0
    plan, plan_sha = _read(args.plan)
    if (not isinstance(plan.get("scored_table"), str) or not plan["scored_table"].strip()
            or not isinstance(plan.get("sha256"), str) or len(plan["sha256"]) != 64):
        raise ValueError("Expected a scored_table path and its SHA-256 digest.")
    _validate(plan)
    table_path = args.plan.resolve().parent / plan["scored_table"]
    if args.action == "validate":
        print(json.dumps({"valid": True, **_table(table_path, plan, coverage=args.coverage)}, indent=2))
        return 0
    _replay(table_path, plan, plan_sha, args.out)
    return 0
