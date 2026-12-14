"""Reuse parsed intake records only inside a synchronous, read-only planning pass."""

from contextlib import contextmanager
from contextvars import ContextVar


_inputs = ContextVar("planning_inputs", default=None)


@contextmanager
def planning_inputs():
    """A separate lifetime for every plan, including nested plans and exceptions."""
    records = {}
    token = _inputs.set(records)
    try:
        yield
    finally:
        _inputs.reset(token)
        records.clear()


def _identity(path):
    try:
        info = path.stat()
    except OSError:
        return None
    return (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)


def read_intake(path, load):
    """Share an unchanged input. Fallback and recovered records stay outside this function."""
    records = _inputs.get()
    if records is None:
        return load(path)
    before = _identity(path)
    if before is not None and path in records:
        saved, payload = records[path]
        if saved == before:
            return payload
    records.pop(path, None)
    payload = load(path)
    if before is not None and before == _identity(path) and isinstance(payload, dict):
        records[path] = (before, payload)
    return payload
