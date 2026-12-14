"""Index complete rows during a merge without retaining a second copy of the table."""

import hashlib
import json


def _key(row):
    # Keep the original sorted JSON comparison. Python equality alone would
    # merge false, 0 and 0.0, for example.
    try:
        return json.dumps(row, sort_keys=True, default=str, ensure_ascii=False)
    except (ValueError, TypeError, OverflowError):
        return str(row)


def _fingerprint(key):
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()


class DistinctRows:
    """Preserve the first occurrence. Rows must remain unchanged during indexing."""

    def __init__(self):
        self._buckets = {}

    def add(self, row):
        """Return True only for a new full row, verifying all matching hashes."""
        key = _key(row)
        bucket = self._buckets.setdefault(_fingerprint(key), [])
        if any(_key(previous) == key for previous in bucket):
            return False
        bucket.append(row)
        return True
