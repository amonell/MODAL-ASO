from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from Bio import SeqIO

from aso_agents.genbank_export import export_to_genbank, read_route_csv


@pytest.fixture
def csv_budget():
    original = csv.field_size_limit(131072)
    try:
        yield
    finally:
        csv.field_size_limit(original)


def test_route_export_preserves_later_fields_and_rows_past_a_large_cell(tmp_path, csv_budget):
    fasta = tmp_path / "local.fa"
    fasta.write_text(">chr1\n" + "A" * 700 + "\n", encoding="utf-8")
    (tmp_path / "structured_goal.json").write_text(json.dumps({
        "gene_symbol": "EXAMPLE", "species": "human",
        "patient_reference": {"fasta_path": str(fasta)},
        "all_transcripts_full": {"record": {
            "chrom": "1", "strand": 1, "exons_tx": [{"index": 1, "start": 1, "end": 300}],
        }},
    }), encoding="utf-8")
    route = tmp_path / "route.csv"
    large = 'a,"quoted"\r\n' + "evidence, " * 25_000
    with route.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Start", "evidence", "End", "Strand", "Score"])
        writer.writerow([21, large, 33, "+", "0"])
        writer.writerow([59, "", 71, "-", "0.15"])
    (tmp_path / "strategy_router_summary.json").write_text(json.dumps({"goals": [
        {"count": 2, "csv_path": str(route), "goal_label": "example"}
    ]}), encoding="utf-8")
    path = export_to_genbank(tmp_path, tmp_path / "output.gb")
    record = SeqIO.read(path, "genbank")
    features = [f for f in record.features if "Strategy: example" in f.qualifiers.get("note", [])]
    assert [(int(f.location.start), int(f.location.end), f.location.strand)
            for f in features] == [(21, 33, 1), (59, 71, -1)]
    assert "Score=0" in features[0].qualifiers["note"]
    assert "Score=0.15" in features[1].qualifiers["note"]
    assert read_route_csv(route)[0]["evidence"] == large
    assert csv.field_size_limit() == 131072


def test_route_reader_preserves_a_higher_limit_and_utf8_header(tmp_path, csv_budget):
    route = tmp_path / "quoted.csv"
    route.write_text('\ufefffirst,second\n"one,two",0\n', encoding="utf-8")
    csv.field_size_limit(1_000_000)
    assert read_route_csv(route) == [{"first": "one,two", "second": "0"}]
    assert csv.field_size_limit() == 1_000_000


def test_route_reader_restores_limit_after_a_read_error(tmp_path, csv_budget):
    route = tmp_path / "unreadable.csv"
    route.write_bytes(b"key,value\nlarge," + b"z" * 230_000 + b"\xff")
    with pytest.raises(UnicodeDecodeError):
        read_route_csv(route)
    assert csv.field_size_limit() == 131072


def test_export_to_genbank_uses_generated_gapmer_candidates(tmp_path: Path) -> None:
    fasta_path = tmp_path / "reference.fa"
    fasta_path.write_text(">chr1\n" + "ACGT" * 300 + "\n", encoding="utf-8")
    (tmp_path / "structured_goal.json").write_text(
        json.dumps(
            {
                "gene_symbol": "PCSK9",
                "species": "human",
                "patient_reference": {"fasta_path": str(fasta_path)},
                "all_transcripts_full": {
                    "ENST_TEST": {
                        "chrom": "1",
                        "strand": 1,
                        "exons_tx": [{"index": 1, "start": 301, "end": 500}],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    generated_dir = tmp_path / "artifacts" / "candidates"
    generated_dir.mkdir(parents=True)
    (generated_dir / "generated_aso_set.json").write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "sequence": "ACGTACGTACGTACGTACGT",
                        "length": 20,
                        "chrom": "chr1",
                        "start": 320,
                        "end": 339,
                        "strand": "+",
                        "site_label": "ENST_TEST_cdna20-39",
                        "source_modality": "gapmer",
                        "selection_rank": 1,
                        "off_target_gene_count": 0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "snapgene" / "aso_export.gb"

    result = export_to_genbank(tmp_path, output_path)

    assert result == output_path
    record = SeqIO.read(output_path, "genbank")
    aso_features = [
        feature
        for feature in record.features
        if any("rank 1" in label for label in feature.qualifiers.get("label", []))
    ]
    assert len(aso_features) == 1
    assert int(aso_features[0].location.start) == 319
    assert int(aso_features[0].location.end) == 339
    assert any("Off-target gene count: 0" in note for note in aso_features[0].qualifiers["note"])
