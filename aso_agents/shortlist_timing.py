"""Measure wall time for the review components of a single shortlist invocation."""

from collections import defaultdict
from contextvars import ContextVar
from functools import wraps
from threading import Lock
import time
import warnings

from .artifact_io import json_sha256, write_json


_active = ContextVar("shortlist_timing", default=None)
STAGES = {
    "explore": "filtering", "challenge": "independent_challenge",
    "membership_confirmation": "independent_challenge", "membership_origin_review": "independent_challenge",
    "nominate": "ranking", "rank": "ranking", "ranking_intent": "ranking", "select": "ranking",
    "evidence": "source_review", "explain": "explanation", "repair": "explanation", "summarize": "explanation",
    "audit": "evidence_audit", "evidence_audit": "evidence_audit", "audit_summary": "evidence_audit",
    "selection_reconsideration": "reconsideration",
}


def timed_component(function):
    @wraps(function)
    def measured(*args, **kwargs):
        timer = _active.get()
        if timer is None:
            return function(*args, **kwargs)
        kind = args[0] if args else kwargs.get("kind", kwargs.get("phase"))
        started = time.monotonic()
        try:
            return function(*args, **kwargs)
        finally:
            stopped = time.monotonic()
            with timer.lock:
                timer.spans[STAGES.get(kind, kind)].append((started, stopped))
    return measured


def union_seconds(spans):
    elapsed = 0.0
    last = float("-inf")
    for start, stop in sorted(spans):
        elapsed += max(0.0, stop - max(start, last))
        last = max(last, stop)
    return elapsed


class ReviewTiming:
    def __init__(self, directory, identity, reviewer, started):
        self.started = started
        self.spans = defaultdict(list)
        self.lock = Lock()
        root = directory / "recommendation_review"
        folder = root / "timings"
        self.path = None
        try:
            from .asset_store import file_lock
            key = json_sha256([identity, reviewer])
            with file_lock(folder / ".attempts.lock"):
                number = 1
                while (path := folder / f"{key}-{number:03d}.json").exists():
                    number += 1
                attempt_type = "first"
                if number > 1:
                    attempt_type = "continuation"
                elif ((directory / "recommendation_review.json").is_file() or
                      any((root / name).is_dir() for name in ("components", "exploration", "editorial"))):
                    attempt_type = "existing_receipts"
                self.record = {"version": 1, "input_sha256": identity, "reviewer": reviewer,
                               "attempt": number, "attempt_type": attempt_type, "status": "running"}
                write_json(path, self.record)
            self.path = path
        except OSError as exc:
            warnings.warn(f"Could not start shortlist timing: {exc}", RuntimeWarning)
        self.token = _active.set(self)

    def finish(self, status):
        from .review_limits import review_usage
        stopped = time.monotonic()
        _active.reset(self.token)
        if self.path is None:
            return
        elapsed = stopped - self.started
        measured = union_seconds(interval for spans in self.spans.values() for interval in spans)
        result = {**self.record, **review_usage(), "status": status, "wall_seconds": round(elapsed, 3),
                  "stage_wall_seconds": {k: round(union_seconds(v), 3) for k, v in sorted(self.spans.items())},
                  "other_wall_seconds": round(max(0.0, elapsed - measured), 3)}
        try:
            write_json(self.path, result)
        except OSError as exc:
            warnings.warn(f"Could not finish shortlist timing: {exc}", RuntimeWarning)
