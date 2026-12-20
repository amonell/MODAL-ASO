"""A spreadsheet must preserve the scope and gaps in every tool result."""
import csv
from copy import deepcopy
import json
from pathlib import Path

import pytest

from aso_agents.artifact_io import file_sha256
from aso_agents.research_context import binding_context
from aso_agents.research_evidence import capture_predictions, lead_review, observe_predictions, trace_intervals
from aso_agents.research_panel import publish
from aso_agents.splice_prediction_records import SITE_METRICS
from test_research_evidence import catalog, intervals, score


def export(tmp_path, edit=None, *, strand="+", calls=1):
    ref = catalog(strand)
    tiles, output = score()
    data = output["results"][0]
    tiles[0]["strand"] = data["strand"] = strand
    data["splice_site_deltas"][0]["label"] = "=untrusted"
    if edit:
        edit(output)
    draft = dict(chemistry="supplied", limitations="Unresolved.", decision="Exploratory only.", entries=[
        dict(intervals(*blocks), rank=i, target_strand=strand, site="test", preservation="Uncertain.",
             rationale="hypothesis", antisense_5to3="AAAA")
        for i, blocks in enumerate([((8, 11),), ((2, 3), (8, 9)), ((19, 22),)], 1)])
    with capture_predictions("genome.fa") as recorded:
        for _ in range(calls):
            observe_predictions(tiles, output, prediction_strand=strand)
    evidence = trace_intervals(draft["entries"], recorded, reference=ref)
    before = deepcopy(evidence)
    result = publish(tmp_path / "test", draft, ref, [{}, {}, {}], observations=recorded)
    assert evidence == before == json.loads(Path(result["evidence"]).read_text())["splice_predictions"]
    root = tmp_path / "test"
    relative = json.loads((root / "delivery.json").read_text())
    sheet = root / relative["measurements"]
    assert sheet == Path(result["measurements"])
    assert file_sha256(sheet) == result["measurements_sha256"] == relative["measurements_sha256"]
    report = Path(result["report"]).read_text()
    assert relative["measurements"] in report
    with sheet.open(newline="") as handle:
        sheet_rows = list(csv.DictReader(handle))
    with Path(result["table"]).open(newline="") as handle:
        panel = list(csv.DictReader(handle))
    coverage = binding_context(draft["entries"][0], ref)
    return sheet_rows, panel, report, lead_review(coverage, evidence)


def test_every_window_keeps_precision_and_scope_including_repeats(tmp_path):
    data, panel, _, _ = export(tmp_path, calls=6)
    assert len(data) == 14
    assert [r["rank"] for r in data] == ["1"] * 12 + ["2", "3"]
    for n in range(6):
        scored, skipped = data[2*n:2*n+2]
        assert scored["call"] == skipped["call"] == str(n+1)
        assert scored["input_row"] == skipped["input_row"] == "1"
        assert [scored["site_index"], skipped["site_index"]] == ["1", "2"]
        assert scored["label"] == "'=untrusted"
        assert scored["prediction_transcript"] == scored["binding_transcript"] == "A.1"
        assert scored["reference"] == "supplied genome"
        assert "N mask" in scored["first_simulation"]
        assert scored["acceptor_center1"] == "8" and scored["donor_center1"] == "14"
        assert scored["acceptor_window_bp"] == "1" and scored["donor_window_bp"] == "2"
        assert scored["delta_acceptor_deletion"] == "0"
        assert float(scored["delta_donor_replacement"]) == -0.00399999999
        assert scored["delta_inclusion_deletion"] == ""
        assert skipped["site_status"] == "outside_evaluated_window"
        assert all(skipped[k] == "" for k in SITE_METRICS)
    assert "split" in data[-2]["reason"] and "no matching" in data[-1]["reason"]
    assert data[-2]["call"] == data[-1]["input_row"] == ""
    assert panel[0]["scored_site_records"] == panel[0]["unscored_site_records"] == "6"
    assert panel[1]["scored_site_records"] == panel[2]["scored_site_records"] == "0"
    assert all(x["preservation"] == "Uncertain." for x in panel)


@pytest.mark.parametrize("strand,kind", [("+", "donor"), ("-", "acceptor")])
def test_combined_score_at_transcript_end_never_counts_as_two_junctions(tmp_path, strand, kind):
    def change(out):
        item = out["results"][0]["splice_site_deltas"][0]
        item[kind]["position"] = 34
        item["delta_inclusion_deletion"] = 0
    data, panel, report, audit = export(tmp_path, change, strand=strand)
    first = data[0]
    assert first["delta_inclusion_deletion"] == "0" and first[kind + "_match"] == "transcript end"
    assert first["pair_scope"] == "includes transcript end"
    assert panel[0]["pairs_at_transcript_ends"] == "1"
    assert "transcript end" in report and "two splice junctions" in report
    assert audit["pairs_at_transcript_ends"]["count"] == 1
    example, = audit["pairs_at_transcript_ends"]["examples"]
    assert example == dict(call=1, row=1, site=1, transcript="A.1", terminal=[kind])


def test_pair_requires_two_verified_distinct_boundaries_on_one_exon(tmp_path):
    def change(out):
        item, skipped = out["results"][0]["splice_site_deltas"]
        item["delta_inclusion_replacement"] = 0.5
        other = deepcopy(item)
        other["donor"]["position"] = 22
        out["results"][0]["splice_site_deltas"].append(other)
    data, _, _, audit = export(tmp_path, change)
    assert [r["pair_scope"] for r in data[:3]] == [
        "same exon", "no pair score", "different exons"]
    assert "pairs_at_transcript_ends" not in audit


@pytest.mark.parametrize("mode", ["none", "skipped", "conflict", "unverified", "failed"])
def test_missing_results_never_supply_a_value_or_an_assumed_reference(tmp_path, mode):
    def change(out):
        item = out["results"][0]
        if mode == "skipped":
            item.update(splice_eval_status="skipped", splice_eval_skip_reason="@raw")
        if mode == "conflict":
            item["splice_site_deltas"][0]["acceptor"]["chrom"] = "other"
        if mode == "unverified":
            out["ref_fasta"] = "other.fa"
            out["transcript_id"] = "unknown"
            item["splice_site_deltas"][0]["delta_inclusion_replacement"] = 1
        if mode == "failed":
            out["error"] = "failed"
    data, _, _, audit = export(tmp_path, change, calls=int(mode != "none"))
    if mode == "unverified":
        assert data[0]["reference"] == "other genome (unverified)"
        assert data[0]["acceptor_match"] == "" and data[0]["pair_scope"] == "unresolved"
    else:
        assert all(data[0][k] == "" for k in SITE_METRICS)
    if mode == "skipped":
        assert data[0]["reason"] == "'@raw"
    assert "pairs_at_transcript_ends" not in audit
