"""Bound model and local work without turning a partial review into a verdict."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from math import isfinite
import os
from threading import Lock
from time import monotonic

from .provider_recovery import interrupt


TURNS = "ASO_REVIEW_MAX_CALLS"
SECONDS = "ASO_REVIEW_MAX_SECONDS"
IDLE = "ASO_REVIEW_IDLE_SECONDS"
RUN_TURNS = "ASO_RUN_MAX_CALLS"
RUN_SECONDS = "ASO_RUN_MAX_SECONDS"
RUN_IDLE = "ASO_RUN_IDLE_SECONDS"
TILING_ROWS = "ASO_RUN_MAX_AUTO_TILES"
REASONS = frozenset({"review_call_limit", "review_time_limit", "run_call_limit", "run_time_limit",
                     "repeated_controller_action", "automatic_tiling_size"})
_active = ContextVar("active_model_review", default=None)
_run = ContextVar("active_model_run", default=None)


def _positive(name, default, parse, env):
    try:
        value = parse(env.get(name, default))
        if value > 0 and isfinite(value):
            return value
    except (ValueError, OverflowError):
        pass
    raise ValueError(f"{name} must be a positive finite {parse.__name__}.")


class ReviewWindow:
    """A shared allowance for one invocation, including concurrent workers."""

    def __init__(self, stage, *, calls=64, seconds=1200, pipeline=False, env=None):
        self.stage = stage
        self.prefix = "run" if pipeline else "review"
        self.turns_key, self.time_key, idle = (
            (RUN_TURNS, RUN_SECONDS, RUN_IDLE) if pipeline else (TURNS, SECONDS, IDLE))
        env = os.environ if env is None else env
        self.max_calls = _positive(self.turns_key, calls, int, env)
        self.max_seconds = _positive(self.time_key, seconds, float, env)
        self.idle_seconds = min(self.max_seconds, _positive(idle, 300, float, env))
        self.max_auto_tiles = _positive(TILING_ROWS, 10_000, int, env) if pipeline else None
        self.lock = Lock()
        self.started = None
        self.suspended = None
        self.calls = 0
        self.stop = None

    def check_locked(self, count, now):
        if self.stop is None:
            if self.started is not None and now - self.started >= self.max_seconds:
                self.stop = (self.prefix + "_time_limit",
                             f"{self.stage} paused after {now - self.started:.0f} seconds "
                             f"and {self.calls} model requests. Check progress before resuming. "
                             f"{self.time_key} controls when new requests stop.")
            elif self.calls + count > self.max_calls:
                self.stop = (self.prefix + "_call_limit",
                             f"{self.stage} paused after {self.calls} model requests. "
                             f"The next step needs at least {count} more and the limit is "
                             f"{self.max_calls}. Check progress before resuming. "
                             f"{self.turns_key} controls the request limit.")
        if self.stop is not None:
            interrupt(*self.stop)


def run_allowance(env=None):
    return ReviewWindow("Pipeline", calls=160, seconds=2700, pipeline=True, env=env)


@contextmanager
def pipeline_window(allowance=None):
    """One CLI invocation spans many controller passes and any child runs."""
    if _run.get() is not None:
        yield
        return
    window = allowance or run_allowance()
    # Outside a controller pass the CLI may be waiting for the user's answer.
    if window.suspended is not None and window.started is not None:
        window.started += monotonic() - window.suspended
    token = _run.set(window)
    try:
        yield
    finally:
        _run.reset(token)
        window.suspended = monotonic()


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


def _windows():
    return tuple(w for w in (_run.get(), _active.get()) if w is not None)


def _admit(count, *, dispatch=False):
    # Lock parent before stage. If either refuses, neither spends a request.
    windows = _windows()
    if not windows:
        return
    with ExitStack() as stack:
        for window in windows:
            stack.enter_context(window.lock)
        now = monotonic()
        for window in windows:
            window.check_locked(count, now)
        if dispatch:
            for window in windows:
                if window.started is None:
                    window.started = now
                window.calls += 1


def check_wave(count, *, cached=0):
    if count > cached:
        _admit(count - cached)


def calls_remaining():
    """Smallest active allowance, for planning only. Dispatch still checks both."""
    remaining = []
    for window in _windows():
        with window.lock:
            window.check_locked(0, monotonic())
            remaining.append(window.max_calls - window.calls)
    return min(remaining, default=None)


def before_model_request():
    _admit(1, dispatch=True)


def check_wait():
    """Keep the original deadline while waiting for a slot or a cooldown."""
    _admit(0)


def local_seconds():
    """Share the active deadline with long-running tools, including on resume.

    A resumed run can begin with local work before the first model request.
    Standalone scientific functions outside a run or review keep their own
    policy. Checking time never spends a model request.
    """
    remaining = None
    for window in _windows():
        with window.lock:
            now = monotonic()
            if window.started is None:
                window.started = now
            window.check_locked(0, now)
            left = window.max_seconds - (now - window.started)
            remaining = left if remaining is None else min(remaining, left)
    return remaining


def automatic_tile_limit():
    window = _run.get()
    return window.max_auto_tiles if window is not None else None


def remaining_wait(seconds):
    """Limit a provider's own retry wait to the active time left."""
    for window in _windows():
        with window.lock:
            if window.stop is not None:
                return 0
            if window.started is not None:
                seconds = min(seconds, window.max_seconds - (monotonic() - window.started))
    return max(0, seconds)


def response_deadline():
    """Get the earliest absolute deadline for an admitted synchronous request.

    A later sibling exhausting the shared request count must not discard an
    answer already in flight. Read the clocks once when the request starts.
    """
    deadlines = []
    for window in _windows():
        with window.lock:
            if window.started is not None:
                deadlines.append(window.started + window.max_seconds)
    return min(deadlines, default=float("inf"))


def idle_timeout():
    """Bound stalled reads separately from the budget for starting new calls."""
    return min((w.idle_seconds for w in _windows()), default=None)


def review_usage():
    window = _active.get()
    if window is None:
        return {}
    return {"model_requests": window.calls, "max_model_requests": window.max_calls,
            "max_seconds": window.max_seconds, "idle_seconds": window.idle_seconds,
            "pause_reason": window.stop[0] if window.stop else None}
