"""Persist just the two lookup tables needed to resolve local GTF identifiers.

The source annotation remains authoritative. Each new process checks its bytes
before reusing a table. Store rows in file order, including repeated symbols
and identifiers. The caller reconstructs all aliases with the usual rules.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

from .paths import cache_root

Stamp = tuple[int, int, int, int, int]
Tables = tuple[list[dict[str, str]], dict[str, str]]

# Bump when parsing or the row representation changes.
_VERSION = b"gtf-lookup-1"
_FIELDS = {"gene_id", "gene_name", "gene_biotype", "seq_region_name", "start", "end", "strand"}
_MAX_BYTES = 128 * 1024 * 1024


def stamp(path: Path) -> Stamp:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _source_id(path: Path) -> bytes:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().encode("ascii")


def _location(path: Path, species: str) -> Path:
    key = hashlib.sha256(os.fsencode(path) + b"\0" + species.encode()).hexdigest()
    return cache_root() / "annotation-index" / (key + ".index")


def _check(path: Path, expected: Stamp) -> None:
    if stamp(path) != expected:
        raise OSError(f"Local annotation changed while reading {path}. Retry with a stable reference.")


def _decode(data: bytes) -> Tables | None:
    rows, aliases = json.loads(data)
    if not isinstance(rows, list) or not isinstance(aliases, dict):
        return None
    if any(
        not isinstance(row, dict) or row.keys() != _FIELDS
        or any(not isinstance(value, str) for value in row.values())
        for row in rows
    ):
        return None
    if not all(isinstance(value, str) for value in aliases.values()):
        return None
    return rows, aliases


def load(path: Path, species: str, expected: Stamp) -> Tables | None:
    try:
        file = _location(path, species)
        if file.is_symlink() or not file.is_file():
            return None
        size = file.stat().st_size
        if size > _MAX_BYTES:
            return None
        with file.open("rb") as f:
            version, source, digest = f.readline(180).rstrip(b"\n").split(b" ")
            if version != _VERSION or source != _source_id(path):
                return None
            data = f.read(size)
        if hashlib.sha256(data).hexdigest().encode("ascii") != digest:
            return None
        tables = _decode(data)
    except (OSError, ValueError, TypeError, RecursionError):
        return None
    _check(path, expected)
    return tables


def save(path: Path, species: str, expected: Stamp, tables: Tables) -> None:
    """A read-only or full cache must never prevent a successful lookup."""
    _check(path, expected)
    try:
        file = _location(path, species)
        file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = json.dumps(tables, separators=(",", ":")).encode("utf-8")
        if len(data) + 180 > _MAX_BYTES:
            return
        header = b" ".join((_VERSION, _source_id(path), hashlib.sha256(data).hexdigest().encode("ascii")))
        with tempfile.TemporaryDirectory(dir=file.parent) as work:
            tmp = Path(work) / "index"
            with tmp.open("xb") as f:
                f.write(header + b"\n")
                f.write(data)
            _check(path, expected)
            tmp.replace(file)
    except OSError:
        _check(path, expected)
