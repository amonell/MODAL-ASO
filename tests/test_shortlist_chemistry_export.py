"""The ranked download should identify each saved molecule without a second file."""
import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from aso_chemistry import encode_idt_oligo
from aso_molecule import molecule_record
from aso_agents.candidate_assessment import write_assessment_artifacts


def candidate(architecture):
    sequence = "ACGT" * 5
    notation = "" if architecture in {"steric-pmo", "unspecified"} else encode_idt_oligo(sequence, architecture)
    return {"synthesized_antisense_sequence": sequence, "program_id": "one",
            "molecule_specification": molecule_record(sequence, architecture, notation)}


def export(tmp_path, rows):
    before = deepcopy(rows)
    paths = write_assessment_artifacts(rows, rows, {"chemistry": "other"}, tmp_path)
    assert rows == before
    with Path(paths["recommended_shortlist_csv"]).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        records = list(reader)
    saved = json.loads(Path(paths["recommended_shortlist_json"]).read_text())
    assert len(records) == len(saved["records"])
    assert reader.fieldnames[-3:] == ["chemistry_description", "chemistry_export_status", "molecule_specification"]
    return records, saved["records"]


def test_same_letters_different_chemistry_stay_distinct_in_their_reviewed_order(tmp_path):
    originals = [candidate(architecture) for architecture in ("steric-pmo", "steric-hindrance", "5-10-5")]
    rows, saved = export(tmp_path, originals)
    assert len(rows) == 3
    assert len({r["antisense_5to3"] for r in rows}) == 1
    for rank, (row, original, record) in enumerate(zip(rows, originals, saved, strict=True), 1):
        assert row["recommendation_order"] == str(rank)
        spec = json.loads(row["molecule_specification"])
        assert spec == original["molecule_specification"] == record["molecule_specification"]
        assert spec["antisense_5to3"] == row["antisense_5to3"]
        assert row["chemistry_export_status"] == spec["ordering_status"]
        assert "\n" not in row["chemistry_description"]
    assert "phosphorodiamidate" in rows[0]["chemistry_description"]
    assert rows[0]["chemistry_export_status"] == "vendor_notation_unsupported"
    assert "phosphorothioate" in rows[1]["chemistry_description"]
    assert "2′-MOE" in rows[1]["chemistry_description"]
    assert "10 DNA" in rows[2]["chemistry_description"]


@pytest.mark.parametrize("change,status", [("absent", "unavailable"), ("sequence", "inconsistent"),
                                            ("notation", "inconsistent"), ("tampered", "inconsistent"),
                                            ("unspecified", "chemistry_unspecified")])
def test_export_never_fills_a_gap_from_the_goal_or_another_row(tmp_path, change, status):
    row = candidate("unspecified" if change == "unspecified" else "steric-hindrance")
    if change == "absent":
        row.pop("molecule_specification")
    elif change == "sequence":
        row["synthesized_antisense_sequence"] = "TGCA" * 5
    elif change == "notation":
        row["IDT"] = "unverified"
    elif change == "tampered":
        row["molecule_specification"]["linkages_5to3"][0] = "PO"
    rows, saved = export(tmp_path, [row, candidate("steric-pmo")])
    assert rows[0]["chemistry_export_status"] == status
    assert rows[0]["chemistry_description"] == ""
    assert rows[0]["molecule_specification"] == ""
    assert saved[0]["molecule_specification"] == row.get("molecule_specification")
    assert rows[1]["chemistry_export_status"] == "vendor_notation_unsupported"


def test_empty_download_keeps_the_same_header(tmp_path):
    assert export(tmp_path, []) == ([], [])


def test_same_sequence_cannot_hide_a_mismatched_physical_record(tmp_path):
    from aso_agents.candidate_assessment import _write_shortlist_csv

    _, saved = export(tmp_path, [candidate("steric-pmo")])
    out = tmp_path / "crossed.csv"
    _write_shortlist_csv(out, saved, [candidate("steric-hindrance")])
    with out.open(encoding="utf-8", newline="") as f:
        row, = csv.DictReader(f)
    assert row["chemistry_export_status"] == "inconsistent"
    assert row["chemistry_description"] == row["molecule_specification"] == ""
