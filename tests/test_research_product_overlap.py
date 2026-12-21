"""Exonic bases, spliced continuity and locus span are separate questions."""
import csv
import json
from pathlib import Path

import pytest

from aso_agents.research_agent import run_research_panel
from aso_agents.research_context import binding_context, product_context
from aso_agents.research_evidence import lead_review, trace_intervals
from aso_agents.research_reference import ResearchReference
from test_research_evidence import intervals
from test_research_panel import REQUEST, call, inputs, proposal, script, submit


def reference(strand, extra=0):
    txs = {"A.1": [(1, 3), (8, 14), (20, 23)], "B.2": [(1, 3), (18, 23)],
           "C.1": [(1, 3), (9, 14)], "D.1": [(1, 3), (5, 6), (8, 14)],
           "E.1": [(19, 30)], "F.1": [(2, 12)]}
    for index in range(extra):
        txs[f"C{index}.1"] = [(1, 3), (9, 14)]
    rows = {k: dict(chrom="chrZ", strand=strand, gene="TEST", exons=v) for k, v in txs.items()}
    return ResearchReference(rows, None, assembly="test", annotation="v1")


@pytest.mark.parametrize("strand", ["+", "-"])
def test_disjoint_counts_for_split_site_keep_all_blocks_and_every_accession(strand):
    ref = reference(strand)
    row = dict(intervals((2, 3), (8, 9)), target_strand=strand)
    cov = binding_context(row, ref, product_context("A.1 vs B.2", ref))
    assert cov["mature_transcripts_with_exact_blocks"] == ["A.1"]
    matches = cov["exon_overlap"]
    assert matches["submitted_bases"] == 4
    assert matches["partial_bases"] == {"B.2": 2, "C.1": 3}
    # D includes an intervening exon. F has extra exonic bases between submitted blocks.
    assert matches["all_bases_other_structure"] == ["D.1", "F.1"]
    assert matches["no_exonic_bases"] == ["E.1"]
    assert matches["outside_span"] == ["E.1"]
    note = lead_review(cov, trace_intervals([row], [], reference=ref))
    summary = note["exon_overlap"]
    assert summary["catalog_size"] == 6
    assert summary["exact"] == 1 and summary["partial"] == 2
    assert summary["other_structure"] == 2 and summary["none"] == 1
    assert summary["checked_transcripts"]["B.2"]["exonic_bases"] == 2
    assert summary["checked_transcripts"]["A.1"]["exact"] is True


@pytest.mark.parametrize("strand", ["+", "-"])
def test_intronic_and_outside_a_transcript_are_separate(strand):
    ref = reference(strand)
    row = dict(intervals((15, 17)), target_strand=strand)
    cov = binding_context(row, ref, product_context("A.1 vs E.1", ref))
    matches = cov["exon_overlap"]
    assert len(matches["no_exonic_bases"]) == 6
    assert matches["outside_span"] == ["C.1", "D.1", "E.1", "F.1"]
    note = lead_review(cov, trace_intervals([row], [], reference=ref))["exon_overlap"]
    assert note["checked_transcripts"]["A.1"]["outside_span"] is False
    assert note["checked_transcripts"]["E.1"]["outside_span"] is True


def test_single_base_and_bounded_review_without_truncating_catalog():
    ref = reference("-", extra=120)
    row = dict(intervals((8, 9)), target_strand="-")
    cov = binding_context(row, ref)
    assert len(cov["exon_overlap"]["partial_bases"]) == 121
    info = lead_review(cov, trace_intervals([row], [], reference=ref))["exon_overlap"]
    assert info["partial"] == 121 and len(json.dumps(info)) < 1000
    assert info["checked_transcripts"]["A.1"]["exonic_bases"] == 2


def test_report_and_table_use_the_same_counts(monkeypatch, inputs, tmp_path):
    path = inputs["transcripts"]
    catalog = json.loads(path.read_text())
    for name, exons in [("OTHER.1", [[2, 3], [9, 12]]), ("OUT.1", [[11, 12]])]:
        catalog[name] = dict(catalog["TEST.2"], exons=exons)
    path.write_text(json.dumps(catalog))
    script(monkeypatch, [call("inspect_transcripts", {}, 1)], submit(proposal(), 2))
    result = run_research_panel(REQUEST, output_dir=tmp_path / "run", **inputs)
    assert result["status"] == "completed" and result["submissions"] == 1
    report = Path(result["report"]).read_text()
    with Path(result["table"]).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert row["exon_overlap"] in report
        assert row["exon_overlap"] == (
            "Across 3 annotated transcripts we found 1 with the exact blocks, 1 with partial exon "
            "overlap, 0 with all bases in another arrangement and 1 with no exon overlap.")
    checks = json.loads(Path(result["evidence"]).read_text())
    assert checks["binding_blocks"][0]["exon_overlap"]["partial_bases"] == {"OTHER.1": 2}
    assert checks["binding_blocks"][1]["exon_overlap"]["partial_bases"] == {"OTHER.1": 3}
