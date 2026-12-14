"""Recover an unanswered request after temporary provider pressure."""
from contextlib import contextmanager
from threading import Condition
from time import monotonic

from .provider_recovery import INTERRUPTION_SIGNALS, ProviderInterruption

# Process-local, with no retained payloads. A lane is removed when the last
# user leaves. The existing resource locks still enforce cross-process limits.
_changed = Condition()
_lanes = {}


def capacity_rejection(provider, details):
    """A generic 429 may be an account limit. Require a shared-capacity signal."""
    status = details.get("status_code")
    if provider == "anthropic":
        return status == 529 and details.get("provider_reason") == "overloaded_error"
    limit = (details.get("provider_error") or {}).get("limit_source")
    return provider == "openrouter" and status == 429 and limit == "upstream_provider_shared_pool"


class _Lane:
    def __init__(self):
        self.active = 0
        self.waiting = 0
        self.capacity_waiters = 0
        self.capacity_attempted = False
        self.completed = None
        self.blocked = False

    def recovery(self, delay, remaining, *, capacity_only):
        """One completed answer may release one waiter after the provider pause.

        If every turn is waiting, no reply can arrive. Allow one turn to try
        after the final cooldown when all waiters confirmed shared overload.
        The caller must still rejoin normal admission and reserve its cost.
        """
        if delay > remaining:
            return None
        now = monotonic()
        earliest = now + delay
        deadline = now + remaining
        with _changed:
            self.waiting += 1
            self.capacity_waiters += int(capacity_only)
            try:
                while not self.blocked:
                    left = deadline - monotonic()
                    if left <= 0:
                        break
                    if self.completed is not None and self.completed >= earliest:
                        self.completed = None
                        return "peer_answer"
                    if self.waiting >= self.active:
                        # Decide once under the lock. A failed attempt or a
                        # departing waiter must not authorize the next waiter.
                        if not self.capacity_attempted:
                            self.capacity_attempted = True
                            if self.capacity_waiters == self.waiting:
                                return "provider_capacity"
                        break
                    _changed.wait(timeout=left)
                return None
            finally:
                self.waiting -= 1
                self.capacity_waiters -= int(capacity_only)


@contextmanager
def concurrent_turn(key):
    with _changed:
        lane = _lanes.setdefault(key, _Lane())
        lane.active += 1
    answered = blocked = False
    try:
        yield lane
        answered = True
    except INTERRUPTION_SIGNALS as exc:
        cause = exc if isinstance(exc, ProviderInterruption) else exc.args[0]
        blocked = cause.pause_batch
        raise
    finally:
        with _changed:
            lane.active -= 1
            lane.blocked |= blocked
            if answered and lane.waiting:
                lane.completed = monotonic()
            if not lane.active:
                del _lanes[key]
            _changed.notify_all()
