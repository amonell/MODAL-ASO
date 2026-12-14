"""Pin the public exon-name index and XML records for a reproducible run."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Mapping

ENV = "MODAL_ASO_EXON_SOURCE_MANIFEST"


def _index(path: Path) -> dict[str, str]:
    from .curated_exon_nomenclature import INDEX_URL, LRG_URL
    payload = json.loads(path.read_bytes())
    records = payload.get("records") if isinstance(payload, dict) else None
    if (not isinstance(records, dict) or payload.get("version") != 1
            or INDEX_URL not in records):
        raise ValueError("Invalid exon source manifest or missing public index.")
    for url, digest in records.items():
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid source digest in exon source manifest.")
        if url != INDEX_URL and not re.fullmatch(re.escape(LRG_URL).replace(r"\{\}", r"LRG_\d+"), url):
            raise ValueError("Unexpected record URL in exon source manifest.")
    return records


def _content(manifest: Path, records: Mapping[str, str], url: str) -> tuple[str, str]:
    digest = records.get(url)
    if digest is None:
        raise OSError("The requested reference is absent from the pinned exon sources.")
    path = manifest.parent / digest
    if path.is_symlink() or not path.is_file():
        raise OSError("A pinned exon record is missing or is a symbolic link.")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise OSError("The pinned exon record does not match its digest.")
    return content.decode("utf-8"), digest


def pinned(url: str) -> tuple[str, str] | None:
    """An explicit snapshot never silently mixes versions with live downloads."""
    if not os.environ.get(ENV):
        return None
    path = Path(os.environ[ENV]).expanduser().resolve()
    return _content(path, _index(path), url)


def verify(path: Path) -> str:
    records = _index(path)
    for url in records:
        _content(path, records, url)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(directory: Path, symbols: list[str]) -> Path:
    """Cache matching public records by digest, publishing the manifest last."""
    from .curated_exon_nomenclature import INDEX_URL, LRG_URL, _read
    if os.environ.get(ENV):
        raise ValueError(f"Unset {ENV} before preparing a fresh snapshot.")
    selected = {s.strip().casefold() for s in symbols if s.strip()}
    if not selected:
        raise ValueError("Specify at least one gene symbol.")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    if manifest.exists():
        raise FileExistsError("Use another directory to preserve the previous snapshot.")
    records = {}

    def fetch(url):
        body, digest = _read(url, 45)
        path = directory / digest
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(body.encode("utf-8"))
        records[url] = digest
        return _content(manifest, records, url)[0]

    index = csv.DictReader(io.StringIO(fetch(INDEX_URL)), delimiter="\t")
    found, accessions = set(), set()
    for row in index:
        name = (row.get("Symbol") or "").casefold()
        record = row.get("LRG") or ""
        if row.get("#tax_id") == "9606" and name in selected and re.fullmatch(r"LRG_\d+", record):
            found.add(name)
            accessions.add(record)
    if selected != found:
        raise ValueError("No public exon source found for " + ", ".join(sorted(selected - found)))
    for accession in sorted(accessions):
        fetch(LRG_URL.format(accession))
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump({"version": 1, "records": records}, handle, sort_keys=True, indent=2)
        handle.write("\n")
    return manifest


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    create = command.add_parser("snapshot")
    create.add_argument("directory", type=Path)
    create.add_argument("symbols", nargs="+")
    check = command.add_parser("verify")
    check.add_argument("manifest", type=Path)
    args = parser.parse_args()
    path = args.manifest if args.command == "verify" else snapshot(args.directory, args.symbols)
    print(verify(path), path)


if __name__ == "__main__":
    main()
