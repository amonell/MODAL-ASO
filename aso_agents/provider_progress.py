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
        self.completed = None
        self.blocked = False

    def recovery(self, delay, remaining, *, capacity_only):
        """One completed answer may release one waiter after the provider pause.

        In serial use there is no other request to confirm availability.
        A series of explicit upstream overloads can use the final scheduled
        cooldown instead. The caller must rejoin normal provider admission.
        """
        if delay > remaining:
            return None
        now = monotonic()
        earliest = now + delay
        deadline = now + remaining
        with _changed:
            if capacity_only and self.active == 1 and not self.blocked:
                return "provider_capacity"
            self.waiting += 1
            try:
                while not self.blocked:
                    left = deadline - monotonic()
                    if left <= 0:
                        break
                    if self.completed is not None and self.completed >= earliest:
                        self.completed = None
                        return "peer_answer"
                    if self.waiting >= self.active:
                        break
                    _changed.wait(timeout=left)
                return None
            finally:
                self.waiting -= 1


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
