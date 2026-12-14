"""Regression tests for saved results and explicitly specified regions."""
import json

import pytest

import run_goal_intake as runtime
from aso_agents import pipeline_tools, report_explainer


def region_goal(strand):
    intervals = [(10, 40), (5000, 5030), (14000, 14040)]
    if strand == "-":
        intervals.reverse()
    transcript = {"id": "TX1", "chrom": "chr2", "strand": strand,
                  "exons_tx": [{"index": i, "start": a, "end": b}
                               for i, (a, b) in enumerate(intervals, 1)]}
    base = {**transcript, "exons_tx": [dict(e) for e in transcript["exons_tx"]]}
    base["exons_tx"][1].update(start=1000, end=10000)
    return {"isoform_transcripts": {"TX1": base, "TX2": transcript}, "explicit_splice_targets": [
        {"chrom": "chr2", "strand": strand, "start": 1000, "end": 10000, "isoform_label": "TX1"}]}


@pytest.mark.parametrize("strand", ["+", "-"])
def test_named_span_keeps_annotated_internal_junctions(strand):
    goal = region_goal(strand)
    sites = runtime._build_splice_sites_for_eval(goal, "TX1", 10)
    internal = {(s["site_kind"], s[s["site_kind"]]["position"]) for s in sites}
    expected = {("acceptor", 5000), ("donor", 5030)} if strand == "+" else {("acceptor", 5030), ("donor", 5000)}
    assert expected <= internal
    assert not any(s[s["site_kind"]]["position"] in (10, 14040) for s in sites)
    assert len(goal["explicit_splice_targets"]) == 1


def fallback_goal():
    site = {"site": "donor", "position": 5010, "chrom": "chr2", "strand": "+",
            "canonical_label": "donor@5010", "exon_indices": {"TX": 2}, "delta_direction":"decrease"}
    return {"splice_site_plan": [site], "splice_isoform_objectives": [
        {"isoform_label":"TX", "exon_labels":[2, 3], "desired_abundance":"decrease", "desired_effect":"skipping"}]}


@pytest.mark.parametrize(("values", "count", "delta"), [([None, None], 0, None), ([0.0, None], 1, 0.0), ([0.0, 0.0], 2, 0.0)])
def test_skipped_and_measured_zero_are_distinct(tmp_path, values, count, delta):
    path = tmp_path / "scored.json"
    rows = [{"delta_names":"donor@5010", "delta_deletion":str(v) if v is not None else "NA",
             "delta_replacement":"NA", "splice_eval_status":"evaluated" if v is not None else "skipped_no_nearby_splice_site"}
            for v in values]
    path.write_text(json.dumps({"rows":rows}))
    targets = pipeline_tools._routing_target_entries(fallback_goal(), scored_path=str(path))
    assert len(targets) == 1
    target = targets[0]
    assert target["observed_directional_max_delta"] == delta
    assert target["observed_support"] == count
    assert target["measurement_count"] == count
    assert target["candidate_count_assessed"] == len(values)
    table = report_explainer._render_route_goal_table(
        report_explainer._route_goal_rows({"goals":[{**target,"rank":1,"count":2}]}, None))
    assert f"{count}/2" in table[-1]
    if count == 0:
        assert "0.000" not in table[-1]


def test_nonconsecutive_result_indices_and_duplicate_rejection():
    from aso_agents.splice_coverage import align_results, measured_row
    rows = [{}, {}, {}]
    hits = [{"row_index": 3, "delta_inclusion_deletion": 0.0}, {"row_index": 1, "delta_inclusion_deletion": 0.1}]
    ordered = align_results(rows, hits)
    assert [measured_row(row) for row in ordered] == [True, False, True]
    assert ordered[2] is hits[0]
    with pytest.raises(ValueError, match="row_index"):
        align_results(rows, [hits[0], hits[0]])
    with pytest.raises(ValueError, match="ambiguous"):
        align_results(rows, [{"delta_inclusion_deletion": 0.1}])


def test_list_valued_export_and_true_zero():
    from aso_agents.splice_strategy_router_agent import _parse_site_metrics
    values = _parse_site_metrics({"delta_names":["a","b"], "delta_deletion":[0,None],
                                 "delta_replacement":[0.2,None]})
    assert values[0]["delta_deletion"] == 0 and values[1]["delta_deletion"] is None


def test_supplied_snvs_use_bed_edges_and_report_unassessed(tmp_path):
    from aso_agents.supplied_snv import SuppliedSNVs
    path=tmp_path/"patient.vcf"
    path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"+
                    "".join(f"chr1\t{x}\t.\tA\tT\t.\tPASS\t.\n" for x in (10,11,20,21)))
    snvs=SuppliedSNVs({"vcf_path":str(path)})
    row={"Chrom":"chr1","Start":10,"End":20}
    assert [v["pos_1based"] for v in snvs.annotate(row)["matches"]]==[11,20]
    assert snvs.annotate({"Chrom":"chr1","Start":40,"End":50})["matches"]==[]
    assert snvs.annotate({})["matches"] is None
    assert SuppliedSNVs({}).annotate(row)["matches"] is None
    path.write_text("malformed variant calls\n")
    assert SuppliedSNVs({"vcf_path":str(path)}).annotate(row)["status"]=="supplied_variant_calls_unreadable"
