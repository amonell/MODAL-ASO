"""Summarize measured shortlist attempts from one or more saved run directories."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def summarize(directories):
    paths = set()
    for directory in directories:
        found = set(directory.resolve().rglob("recommendation_review/timings/*.json"))
        if not found:
            raise ValueError(f"No shortlist timing receipts under {directory}")
        paths.update(found)
    attempts = []
    for path in sorted(paths):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("version") != 1:
            raise ValueError(f"Unsupported timing receipt at {path}")
        attempts.append({"receipt": str(path), **value})
    groups = {}
    for kind in sorted({row["attempt_type"] for row in attempts}):
        group = [row for row in attempts if row["attempt_type"] == kind]
        completed = [row for row in group if row["status"] == "completed"]
        times = [row["wall_seconds"] for row in completed]
        stages = sorted({stage for row in completed for stage in row["stage_wall_seconds"]})
        groups[kind] = {"attempts": len(group), "statuses": dict(Counter(row["status"] for row in group)),
                        "median_completed_seconds": median(times) if times else None,
                        "completed_under_five_minutes": sum(t < 300 for t in times),
                        "median_stage_seconds_when_used": {
                            stage: median(row["stage_wall_seconds"][stage] for row in completed
                                          if stage in row["stage_wall_seconds"]) for stage in stages},
                        "slowest_completed": max(completed, key=lambda row: row["wall_seconds"], default=None)}
    return {"groups": groups, "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.directories), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
