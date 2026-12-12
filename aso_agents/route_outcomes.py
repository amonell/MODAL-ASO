"""Read the result of primary routing without interpreting missing counts as zero."""

from typing import Any


def _count(value: Any) -> int | None:
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        try:
            value = int(value.strip())
        except ValueError:
            return None
    return value if type(value) is int and value >= 0 else None


def _unresolved(record: Any) -> bool:
    if not isinstance(record, dict) or any(record.get(k) for k in ("error", "errors", "executor_errors")):
        return True
    if any(record.get(flag, True) is not True for flag in ("success", "ok")):
        return True
    # Legacy receipts have no status. An explicit status must attest to completion.
    return "status" in record and str(record["status"]).strip().lower() not in {
        "ok", "success", "succeeded", "complete", "completed", "done",
    }


def primary_viability(summary: Any) -> bool | None:
    """True for a reported hit, False for a completed zero-hit search, None if unknown."""
    if _unresolved(summary):
        return None
    goals, jobs, steps = (summary.get(key, []) for key in ("goals", "jobs", "steps"))
    if any(not isinstance(rows, list) or any(_unresolved(row) for row in rows)
           for rows in (goals, jobs, steps)):
        return None
    results = [row.get("result") for row in steps]
    if any(_unresolved(row) for row in results):
        return None
    counts = [_count(row.get("count")) for row in goals]
    # A step count can concern an intermediate operation. It can contradict a
    # zero total but cannot by itself establish a completed zero-hit search.
    other_counts = ([_count(job.get("selected_tile_count")) for job in jobs]
                    + [_count(result.get("count")) for result in results])
    if any(counts) or any(other_counts):
        return True
    if not counts or None in counts or None in other_counts:
        return None
    if any("goal_count" in job for job in jobs):
        totals = [_count(job.get("goal_count")) for job in jobs]
        if None in totals or sum(totals) != len(goals):
            return None
    policy = summary.get("routing_policy", {})
    if not isinstance(policy, dict):
        return None
    if "conditional_fallback" in policy:
        fallback = policy["conditional_fallback"]
        if not isinstance(fallback, dict) or fallback.get("activated") is not True:
            return None
    return False
