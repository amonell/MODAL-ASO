"""Read each report input once while preserving empty versus absent inventories."""
from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from aso_agents.delimited_tables import open_table

EXPRESSION_FIELDS = {
    "Off_target_expression_details",
    "off_target_expression_details",
    "Off_target_expression_tissue",
    "off_target_expression_tissue",
    "Target_gene_expression",
    "target_gene_expression",
    "Off_target_expression_sum",
    "Off_target_expression_sum_0mm",
    "Off_target_expression_sum_1mm",
    "Off_target_expression_sum_2mm",
    "Off_target_expression_sum_3mm",
    "off_target_expression_sum",
    "Off_target_expression_ratio",
    "off_target_expression_ratio",
    "Off_target_expression_weighted_risk",
    "off_target_expression_weighted_risk",
    "off_target_by_species",
    "off_target_search_provenance_by_species",
    "off_target_expression_by_species",
    "off_target_expression_risk_by_species",
    "worst_species_off_target_gene_count",
    "worst_species_off_target_expression_risk",
    "worst_species_off_target_expression_incomplete",
}
SEQUENCE_FIELDS = ("sequence", "Sequence", "seq", "ASO")


class InventoryUnavailable(Exception):
    """The source cannot establish presence or absence."""


def _records(path: Path, require_sequence: bool) -> Iterable[dict[str, Any]]:
    """Consume the whole file before accepting it as evidence, including delimited records."""
    if not path.is_file():
        raise ValueError("Missing inventory")
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            document = json.load(handle)
        if not isinstance(document, dict) or not isinstance(document.get("rows"), list):
            raise ValueError("Expected a rows array")
        yield from (row for row in document["rows"] if isinstance(row, dict))
    elif suffix in {".csv", ".tsv"}:
        with open_table(path) as handle:
            reader = csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ",", strict=True)
            if require_sequence and not set(reader.fieldnames or ()).intersection(SEQUENCE_FIELDS):
                raise ValueError("Missing sequence column")
            yield from reader
    else:
        raise ValueError("Unsupported inventory type")


def _rows(path: Path, *, require_sequence: bool = True) -> Iterable[dict[str, Any]]:
    try:
        yield from _records(path, require_sequence)
    except (OSError, ValueError, csv.Error) as exc:
        raise InventoryUnavailable(path) from exc


def comparison_rows(path: Path) -> list[dict[str, Any]]:
    """Compare complete tables, including exports without a sequence column."""
    try:
        return list(_rows(path, require_sequence=False))
    except InventoryUnavailable:
        return []


def sequence_inventory_available(path: Path) -> bool:
    """A valid zero-row table is available. A corrupt or absent table is unknown."""
    try:
        for _ in _rows(path):
            pass
    except InventoryUnavailable:
        return False
    return True


def collect_stage_inventories(
    stages: Mapping[str, Iterable[Path]], normalize: Callable[[Any], dict[str, Any]]
) -> dict[str, Any]:
    """Project shared files onto their stages without retaining the original rows."""
    sources = {key: list(dict.fromkeys(paths)) for key, paths in stages.items()}
    inventories = {key: set() for key in stages}
    available: set[Path] = set()
    uses: dict[Path, list[str]] = {}
    for stage, paths in sources.items():
        for path in paths:
            uses.setdefault(path, []).append(stage)

    for path, targets in uses.items():
        # Keep results local until EOF. A malformed final row invalidates the
        # source for every stage, even if earlier records could be parsed.
        sequences, annotated = set(), set()
        check_annotations = "expression_annotation" in targets
        try:
            for row in _rows(path):
                value = next((row[k] for k in SEQUENCE_FIELDS if row.get(k)), None)
                if not value:
                    continue
                sequence = normalize(value).get("sequence")
                if sequence:
                    sequences.add(str(sequence))
                    if check_annotations and not EXPRESSION_FIELDS.isdisjoint(row):
                        annotated.add(str(sequence))
        except InventoryUnavailable:
            continue
        available.add(path)
        for stage in targets:
            inventories[stage].update(annotated if stage == "expression_annotation" else sequences)

    return {
        "stage_sets": inventories,
        "sources": {key: [str(path) for path in paths if path in available] for key, paths in sources.items()},
    }
