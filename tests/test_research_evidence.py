"""Synthetic reporting checks for the research controller."""
from copy import deepcopy
import json

import pytest

from aso_agents.research_context import binding_context, product_context, product_report, requested_transcripts
from aso_agents.research_context import boundary_context, intron_location
from aso_agents.research_evidence import capture_predictions, observe_predictions, prediction_report, trace_intervals
from aso_agents.research_evidence import coverage_report
from aso_agents.research_reference import ResearchReference


def catalog(strand="+"):
    def record(*exons):
        return dict(chrom="chrZ", strand=strand, gene="SYNTHETIC", exons=exons)
    return ResearchReference({
        "A.1": record([1, 3], [8, 14], [19, 22], [30, 34]),
        "B.5": record([2, 3], [8, 14], [30, 37]),
        "C.4": record([1, 3], [8, 14], [19, 22]),
        "C.3": record([1, 3], [8, 14], [19, 22]),
    }, None, assembly="example build", annotation="v2")


def test_no_guessing_versions_or_request_substrings():
    ref = catalog()
    assert requested_transcripts("A vs B.5 and A.1.", ref) == ["A.1", "B.5"]
    assert not requested_transcripts("C.99 A.11 C A_1 AC.3", ref)
    assert requested_transcripts("C.3 C.4", ref) == ["C.3", "C.4"]
    assert product_context("C versus C.4 and unknown transcripts.", ref) == {}


@pytest.mark.parametrize("strand", ["+", "-"])
def test_all_different_intervals_include_terminal_exons(strand):
    ref = catalog(strand)
    context = product_context("Compare A.1 and B", ref)
    assert context["shared_exact_exons"] == 1
    order = context["products"]["A.1"]["other_exons"]
    if strand == "+":
        assert order == [[1, 1, 3], [3, 19, 22], [4, 30, 34]]
    else:
        assert order == [[1, 30, 34], [2, 19, 22], [4, 1, 3]]
    assert "30–37" in product_report(context)
    assert "19–22" in product_report(context)
    assert "8–14" not in product_report(context)


def intervals(*pairs):
    return {"rank": 1, "transcript_id": "A.1", "chrom": "chrZ", "target_strand": "+",
            "blocks": [{"start1": a, "end1": b} for a, b in pairs], "allele": "reference"}


@pytest.mark.parametrize("strand", ["+", "-"])
def test_shared_blocks_require_exact_exonic_continuity(strand):
    def names(*pairs):
        return binding_context(intervals(*pairs), catalog(strand))["mature_transcripts_with_exact_blocks"]
    assert names((8, 11)) == ["A.1", "B.5", "C.4", "C.3"]
    assert names((13, 14), (30, 32)) == ["B.5"]
    assert names((13, 14), (19, 20)) == ["A.1", "C.4", "C.3"]
    assert names((13, 20)) == names((15, 18)) == []


def score():
    tile = dict(chrom="chrZ", start=7, end=11, strand="+", antisense="AAAA")
    first = {"label": "example", "acceptor": {"position": 8, "window_bp": 1},
             "donor": {"position": 14, "window_bp": 2}, "evaluation_status": "evaluated",
             "delta_acceptor_deletion": 0, "delta_donor_replacement": -0.00399999999,
             "delta_inclusion_deletion": None}
    other = dict(first, evaluation_status="outside_evaluated_window", delta_inclusion_deletion=1)
    result = dict(row_index=1, **tile, splice_site_deltas=[first, other])
    return [tile], dict(transcript_id="A.1", splice_eval_backend="openspliceai",
                        ref_fasta="genome.fa", perturbation_model={"first": "length_preserving_N_mask",
                            "second": "same_length_repeat_replacement", "flanking_size_bp": 81},
                        results=[result])


def test_only_original_predictions_are_used_and_no_rerun():
    inputs, result = score()
    before = deepcopy(result)
    assert observe_predictions(inputs, result) is result
    with capture_predictions("genome.fa") as observations:
        assert observe_predictions(inputs, result) is result
        assert result == before
        with capture_predictions("other") as inner:
            observe_predictions(inputs, result)
        assert len(inner) == 1 and inner[0]["reference"] == "other genome (unverified)"
        observe_predictions(inputs, result)
    result["results"][0]["splice_site_deltas"][0]["acceptor"]["position"] = 99
    observe_predictions(inputs, result)
    link = trace_intervals([intervals((8, 11))], observations)
    assert len(link["runs"]) == len(link["ranked"][0]["observations"]) == 2
    a, b = link["ranked"][0]["observations"][0]["sites"]
    assert a["acceptor"] == {"position": 8, "window_bp": 1}
    assert a["scores"] == {"delta_acceptor_deletion": 0, "delta_donor_replacement": -0.00399999999}
    assert b["scores"] == {}
    report = prediction_report(link)
    assert "N mask" in report and "OpenSpliceAI" in report and "81 bases" in report
    assert "| 0 / — | — / -0.004 | — / — | scored |" in report
    assert "| — / — | — / — | — / — | outside window |" in report
    json.dumps(link, allow_nan=False)


@pytest.mark.parametrize("problem", ["wrong reference interval", "missing row", "split", "wrong strand",
                                     "invalid index", "backend error", "skipped row", "off by one"])
def test_no_projection_of_summary_numbers_or_mismatched_evidence(problem):
    inputs, result = score()
    row, = result["results"]
    entry = intervals((8, 11))
    if problem == "wrong reference interval":
        row["end"] += 1
    if problem == "missing row":
        result["results"] = []
    if problem == "split":
        entry = intervals((8, 9), (10, 11))
    if problem == "wrong strand":
        entry["target_strand"] = "-"
    if problem == "invalid index":
        row["row_index"] = 0
    if problem == "backend error":
        result["error"] = "unavailable"
    if problem == "skipped row":
        row.update(splice_eval_status="skipped_no_measurement", splice_eval_skip_reason="skipped")
    if problem == "off by one":
        inputs[0]["start"] += 1
    with capture_predictions("genome.fa") as observations:
        observe_predictions(inputs, result)
    evidence = trace_intervals([entry], observations)
    assert "-0.004" not in prediction_report(evidence)
    assert not any(site["scores"] for item in evidence["ranked"][0]["observations"] for site in item["sites"])


def test_report_without_a_predictor_says_so():
    assert "No in-process splice predictions" in prediction_report(trace_intervals([], []))


@pytest.mark.parametrize("strand,exon,edge,first,last", [("+", 1, 3, 1, 3), ("-", 3, 8, 2, 4)])
def test_intronic_offsets_in_rna_order(strand, exon, edge, first, last):
    ref = catalog(strand)
    assert intron_location(intervals((4, 6)), ref) == {
        "after_exon": exon, "last_exonic_base1": edge, "first1": first, "last1": last}
    assert intron_location(intervals((3, 7)), ref) is None
    assert intron_location(intervals((4, 8)), ref) is None
    assert intron_location(intervals((2, 3), (8, 9)), ref) is None


@pytest.mark.parametrize("strand,kind,edge,intronic,terminal", [
    ("+", "acceptor", 8, 7, 1), ("+", "donor", 14, 15, 34),
    ("-", "donor", 8, 7, 1), ("-", "acceptor", 14, 15, 34)])
def test_boundary_annotation_only_for_resolved_transcripts(strand, kind, edge, intronic, terminal):
    ref = catalog(strand)

    def check(pos, name="A", **extra):
        return boundary_context(ref, name, dict(position=pos, **extra), kind)

    assert check(edge)["match"] == "exon edge"
    assert check(edge)["transcript_id"] == "A.1"
    assert check(intronic)["match"] == "adjacent intronic base"
    assert check(intronic)["base1"] == edge
    assert check(terminal)["match"] == "transcript end"
    assert check(11)["match"] == "other"
    assert check(edge, chrom="chrY") is check(edge, name="A.9") is check(edge, name="C") is None


def test_report_displays_annotated_windows_and_never_copies_a_primary_score():
    _, result = score()
    result["results"][0]["delta_inclusion_deletion"] = -0.936
    result["results"][0]["splice_site_deltas"][0]["donor"]["position"] = 15
    tile = {"seq_region_name": "chrZ", "chromStart": "7", "chromEnd": "11", "Strand": "plus"}
    with capture_predictions("genome.fa") as observations:
        observe_predictions([tile], result)
        observe_predictions([tile], result)
    entries = [intervals((8, 11)), dict(intervals((4, 6)), rank=2)]
    evidence = trace_intervals(entries, observations, reference=catalog())
    report = prediction_report(evidence)
    assert "8 ±1 (exon 2, exon edge)" in report
    assert "15 ±2 (exon 2, adjacent intronic base)" in report
    assert "-0.936" not in report
    assert "1 of 2 ranked intervals" in coverage_report(evidence)
    assert not any("annotation" in site for site in result["results"][0]["splice_site_deltas"])
