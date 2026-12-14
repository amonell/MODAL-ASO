"""Share one read-only scored table while executing a single routing plan."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
import stat

from .tile_stream import read_rows


@dataclass
class _Table:
    stamp: tuple | None = None
    rows: list | None = None
    schema: dict | None = None
    metrics: list | None = None

    def clear(self):
        self.rows = self.metrics = self.schema = self.stamp = None


_current = ContextVar("current_route_table", default=None)


@contextmanager
def one_plan():
    """Keep public tool arguments unchanged. Never share rows between executions."""
    table = _Table()
    token = _current.set(table)
    try:
        yield
    finally:
        _current.reset(token)
        # An exception traceback or a copied context can outlive a tool call.
        table.clear()


def _stamp(path):
    info = path.stat()
    if stat.S_ISREG(info.st_mode):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return None


def _read(path, fields):
    yield from read_rows(path, fields)
    if fields.get("rows") is not None:
        raise ValueError("Expected an array of rows in the scored table.")


def scored_table(json_path):
    """Decode rows as they arrive, avoiding a second copy of the entire JSON string."""
    path = Path(json_path)
    stamp = _stamp(path)
    current = _current.get()
    if current is not None:
        if stamp is not None and current.stamp == stamp:
            return current.rows, current.schema
        # Another step may read a different file, or replace a file at the same path.
        current.clear()
    fields = {}
    rows = list(_read(path, fields))
    schema = fields.get("schema") or {}
    if stamp is not None and stamp != _stamp(path):
        raise ValueError("The scored table changed while it was being read.")
    if current is not None and stamp is not None:
        current.rows, current.schema, current.stamp = rows, schema, stamp
    return rows, schema


def label_rows(json_path):
    """A standalone label query does not need to retain the full file."""
    if _current.get() is None:
        return _read(Path(json_path), {})
    return scored_table(json_path)[0]


def site_metrics(rows, parse):
    """The three consumers of a row use the same parsed measurements."""
    table = _current.get()
    if table is None or table.rows is not rows:
        return map(parse, rows)
    if table.metrics is None:
        table.metrics = list(map(parse, rows))
    return table.metrics
