"""Stop unplanned model work without turning a partial review into a verdict."""
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
import os
from threading import Lock
from time import monotonic

from .provider_recovery import interrupt


TURNS = "ASO_REVIEW_MAX_CALLS"
SECONDS = "ASO_REVIEW_MAX_SECONDS"
IDLE = "ASO_REVIEW_IDLE_SECONDS"
REASONS = frozenset({"review_call_limit", "review_time_limit"})
_active = ContextVar("active_model_review", default=None)


def _positive(name, default, parse):
    try:
        value = parse(os.environ.get(name, default))
        if value > 0 and isfinite(value):
            return value
    except (ValueError, OverflowError):
        pass
    raise ValueError(f"{name} must be a positive finite {parse.__name__}.")


class ReviewWindow:
    """A shared allowance for one invocation, including concurrent workers."""

    def __init__(self, stage, *, calls=64, seconds=1200):
        self.stage = stage
        self.max_calls = _positive(TURNS, calls, int)
        self.max_seconds = _positive(SECONDS, seconds, float)
        self.idle_seconds = min(self.max_seconds, _positive(IDLE, 300, float))
        self.lock = Lock()
        self.started = None
        self.calls = 0
        self.stop = None

    def check(self, count, *, dispatch=False):
        # Check cache misses before a wave starts, then reserve each model
        # request separately. A planning check must never consume a turn.
        with self.lock:
            now = monotonic()
            if self.stop is None:
                if self.started is not None and now - self.started >= self.max_seconds:
                    self.stop = ("review_time_limit",
                                 f"{self.stage} paused after {now - self.started:.0f} seconds "
                                 f"and {self.calls} model requests. Check progress before resuming. "
                                 f"{SECONDS} controls when new requests stop.")
                elif self.calls + count > self.max_calls:
                    self.stop = ("review_call_limit",
                                 f"{self.stage} paused after {self.calls} model requests. "
                                 f"The next step needs at least {count} more and the limit is "
                                 f"{self.max_calls}. Check the review scope before resuming. "
                                 f"{TURNS} controls the request limit.")
                elif dispatch:
                    if self.started is None:
                        self.started = now
                    self.calls += 1
            if self.stop is not None:
                interrupt(*self.stop)


@contextmanager
def review_window(stage, *, enabled=True, calls=64, seconds=1200):
    """An explicit resume gets a fresh allowance. Verified cached replies are free."""
    if not enabled or _active.get() is not None:
        yield
        return
    token = _active.set(ReviewWindow(stage, calls=calls, seconds=seconds))
    try:
        yield
    finally:
        _active.reset(token)


def check_wave(count, *, cached=0):
    window = _active.get()
    if window is not None and count > cached:
        window.check(count - cached)


def before_model_request():
    window = _active.get()
    if window is not None:
        window.check(1, dispatch=True)


def idle_timeout():
    """Bound stalled reads separately from the budget for starting new calls."""
    window = _active.get()
    return window.idle_seconds if window is not None else None


def review_usage():
    window = _active.get()
    if window is None:
        return {}
    return {"model_requests": window.calls, "max_model_requests": window.max_calls,
            "max_seconds": window.max_seconds, "idle_seconds": window.idle_seconds,
            "pause_reason": window.stop[0] if window.stop else None}
