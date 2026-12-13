"""Summarize measured shortlist attempts from one or more saved run directories."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median


def _seconds(value):
    try:
        return type(value) in (float, int) and value >= 0 and math.isfinite(value)
    except OverflowError:
        return False


def _read_attempt(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid timing receipt at {path}") from exc
    if not isinstance(value, dict) or type(value.get("version")) is not int or value["version"] != 1:
        raise ValueError(f"Unsupported timing receipt at {path}")
    if (not all(isinstance(value.get(key), str) and value[key].strip()
                for key in ("input_sha256", "attempt_type", "status"))
            or not isinstance(value.get("reviewer"), dict) or not value["reviewer"]):
        raise ValueError(f"Missing timing identity or status at {path}")
    if value["status"] == "completed":
        wall, stages = value.get("wall_seconds"), value.get("stage_wall_seconds")
        if (not _seconds(wall) or not isinstance(stages, dict)
                or not all(_seconds(t) and t <= wall for t in stages.values())):
            raise ValueError(f"Invalid completed review time at {path}")
    return {**value, "receipt": str(path)}


def _summaries(attempts):
    groups = {}
    for kind in sorted({row["attempt_type"] for row in attempts}):
        group = [row for row in attempts if row["attempt_type"] == kind]
        completed = [row for row in group if row["status"] == "completed"]
        times = [row["wall_seconds"] for row in completed]
        stages = sorted({stage for row in completed for stage in row["stage_wall_seconds"]})
        groups[kind] = {"attempts": len(group), "completed": len(completed),
                        "statuses": dict(Counter(row["status"] for row in group)),
                        "median_completed_seconds": median(times) if times else None,
                        "completed_under_five_minutes": sum(t < 300 for t in times),
                        "completed_using_stage": {
                            stage: sum(stage in row["stage_wall_seconds"] for row in completed)
                            for stage in stages},
                        "median_stage_seconds_when_used": {
                            stage: median(row["stage_wall_seconds"][stage] for row in completed
                                          if stage in row["stage_wall_seconds"]) for stage in stages},
                        "slowest_completed": max(completed, key=lambda row: row["wall_seconds"], default=None)}
    return groups


def summarize(directories):
    paths = set()
    for directory in directories:
        found = set(directory.resolve().rglob("recommendation_review/timings/*.json"))
        if not found:
            raise ValueError(f"No shortlist timing receipts under {directory}")
        paths.update(path.resolve() for path in found)
    attempts = [_read_attempt(path) for path in sorted(paths)]
    # A repeated attempt in a new run directory is a distinct observation.
    # Reviewer settings include effort overrides for individual review steps.
    separate = defaultdict(list)
    for row in attempts:
        key = (row["input_sha256"], json.dumps(row["reviewer"], sort_keys=True))
        separate[key].append(row)
    by_input = [{"input_sha256": key[0], "reviewer": rows[0]["reviewer"], "groups": _summaries(rows)}
                for key, rows in sorted(separate.items())]
    return {"groups": _summaries(attempts), "by_input_and_reviewer": by_input, "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.directories), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
