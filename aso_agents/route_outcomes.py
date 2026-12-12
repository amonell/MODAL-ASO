"""Read the result of primary routing without interpreting missing counts as zero."""

from typing import Any


def _count(value: Any) -> int | None:
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        try:
            value = int(value.strip())
        except ValueError:
            return None
    return value if type(value) is int and value >= 0 else None


def _unresolved(record) -> bool:
    return (not isinstance(record, dict) or bool(record.get("error") or record.get("executor_errors"))
            or record.get("success") is False or record.get("ok") is False
            or str(record.get("status", "")).lower() in {
                "failed", "error", "skipped", "pending", "incomplete", "interrupted", "cancelled",
            })


def primary_viability(summary: Any) -> bool | None:
    """True for a reported hit, False for a completed zero-hit search, None if unknown."""
    if _unresolved(summary):
        return None
    goals, jobs, steps = (summary.get(key, []) for key in ("goals", "jobs", "steps"))
    if any(not isinstance(rows, list) or any(_unresolved(row) for row in rows)
           for rows in (goals, jobs, steps)):
        return None
    results = [row.get("result", {}) for row in steps]
    if any(_unresolved(row) for row in results):
        return None
    counts = [_count(row.get("count")) for row in goals]
    # A step count can concern an intermediate operation. It can contradict a
    # zero total but cannot by itself establish a completed zero-hit search.
    for rows, field in ((jobs, "selected_tile_count"), (results, "count")):
        if any(_count(row.get(field)) for row in rows):
            return True
    if any(counts):
        return True
    if counts and None not in counts:
        policy = summary.get("routing_policy")
        fallback = policy.get("conditional_fallback") if isinstance(policy, dict) else None
        if isinstance(fallback, dict) and fallback.get("activated") is not True:
            return None
        return False
    return None
