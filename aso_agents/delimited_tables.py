"""Read tabular evidence without depending on the order of earlier exports."""
import csv
from contextlib import contextmanager
import os
from pathlib import Path
from threading import RLock


_FIELD_LIMIT_LOCK = RLock()


@contextmanager
def csv_field_capacity(size: int):
    """Raise csv's process-wide character limit only while consuming the table.

    Other readers in the same process must not restore the limit mid-record.
    Use the input size as a bound for a single decoded field, including on
    Python versions where the setter only accepts a signed C int.
    """
    with _FIELD_LIMIT_LOCK:
        previous = csv.field_size_limit()
        required = min(size, 2**31 - 1)
        if required > previous:
            csv.field_size_limit(required)
        try:
            yield
        finally:
            if required > previous and csv.field_size_limit() == required:
                csv.field_size_limit(previous)


@contextmanager
def open_table(path: Path, *, encoding="utf-8-sig", errors="strict"):
    """Keep the file size and the reader bound to the same open descriptor."""
    with path.open(encoding=encoding, errors=errors, newline="") as handle:
        with csv_field_capacity(os.fstat(handle.fileno()).st_size):
            yield handle
