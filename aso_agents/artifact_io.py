"""Stream large JSON artifacts and content hashes without a second full string."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile


def controller_json(payload):
    """Keep short records readable and large checkpoints in compact JSON."""
    # Indentation of deep audit records can outweigh the data itself. Limit
    # the formatted prefix before switching to the fast compact encoder.
    parts = []
    remaining = 1024 * 1024
    for part in json.JSONEncoder(ensure_ascii=False, indent=2).iterencode(payload):
        remaining -= len(part)
        if remaining < 0:
            parts.clear()
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        parts.append(part)
    return "".join(parts)


def write_intake_records(records):
    """Stage all intake files before replacing any, encoding one at a time."""
    staged = []
    try:
        for target, payload in records:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target.parent, prefix="." + target.name + ".",
                delete=False,
            ) as handle:
                staged.append((Path(handle.name), target))
                handle.write(controller_json(payload))
        for temporary, target in staged:
            os.replace(temporary, target)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value):
    digest = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(',', ':')).iterencode(value):
        digest.update(chunk.encode('utf-8'))
    return digest.hexdigest()


@contextmanager
def atomic_text(path):
    """Publish a complete UTF-8 file only after the writer and flush succeed."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            yield handle
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, payload):
    """Atomic replacement leaves a previous valid export intact on write failure."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(path) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
