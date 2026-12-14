"""Bound concurrent reviews and preserve the order of independent results."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from functools import partial

from .provider_recovery import guard_provider_workers


REVIEW_WORKERS = 4


def review_batches(batches, check, workers=REVIEW_WORKERS, *, on_completed=None):
    """Run independent batches and report each result once on the calling thread."""
    results = [None] * len(batches)

    def start(index):
        # A batch is a review with one independent job. The scheduler bounds
        # submitted jobs and propagates provider pauses from any active worker.
        (result,) = yield [partial(check, index, batches[index])]
        return index, result

    def store(pair):
        index, result = pair
        results[index] = result
        if on_completed is not None:
            on_completed(result)

    if len(batches) <= 1 or workers <= 1:
        for index, batch in enumerate(batches):
            store((index, check(index, batch)))
    else:
        review_entries(range(len(batches)), start, workers, store, lambda: None)
    return results


def review_entries(entries, start_review, workers, on_completed, on_page):
    """Schedule one page per ready entry in turn, sharing idle slots with long entries.

    Each review yields one batch of independent jobs. The following batch can
    depend on all answers in this one, so send them back in the original order
    only after the last job finishes. Limit both expanded reviews and submitted
    jobs to the same bound, even for a library with thousands of entries.
    """
    remaining = iter(entries)
    ready = deque()
    active = {}
    outstanding = {}
    pending = {}

    def advance(review, answers):
        try:
            jobs = review.send(answers)
        except StopIteration as finished:
            on_completed(finished.value)
            return
        if not jobs:
            raise ValueError("Evidence review supplied an empty batch.")
        active[review] = [None] * len(jobs)
        outstanding[review] = len(jobs)
        ready.append((review, deque(enumerate(jobs))))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        with guard_provider_workers(pending):
            while True:
                while len(active) < workers:
                    entry = next(remaining, None)
                    if entry is None:
                        break
                    advance(start_review(entry), None)
                while ready and len(pending) < workers:
                    review, jobs = ready.popleft()
                    index, job = jobs.popleft()
                    pending[executor.submit(copy_context().run, job)] = review, index
                    if jobs:
                        ready.append((review, jobs))
                if not pending:
                    return
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    review, index = pending.pop(future)
                    active[review][index] = future.result()
                    outstanding[review] -= 1
                    if not outstanding[review]:
                        del outstanding[review]
                        advance(review, active.pop(review))
                    on_page()
