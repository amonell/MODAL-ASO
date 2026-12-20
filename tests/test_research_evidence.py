"""Synthetic reporting checks for the research controller."""
from copy import deepcopy
import json

import pytest

from aso_agents.research_context import binding_context, product_context, product_report, requested_transcripts
from aso_agents.research_context import boundary_context, intron_location, junction_report
from aso_agents.research_evidence import capture_predictions, observe_predictions, prediction_report, trace_intervals
from aso_agents.research_evidence import coverage_report, lead_junction_report, lead_review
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


@pytest.mark.parametrize("strand,near,far", [("+", "donor", "acceptor"), ("-", "acceptor", "donor")])
def test_distances_exclude_ends_and_use_each_transcript(strand, near, far):
    ref = catalog(strand)
    context = product_context("A.1 and B.5", ref)
    info = binding_context(intervals((15, 17)), ref, context)
    edges = info["junction_edges"]
    assert list(edges) == ["A.1", "B.5"]
    assert edges["A.1"][near] == {"edges_checked": 3, "distance_bp": 1,
                                    "nearest": [{"exon": 2 if strand == "+" else 3, "base1": 14}]}
    assert edges["B.5"][near]["edges_checked"] == 2
    assert edges["A.1"][far]["distance_bp"] == 2
    assert edges["B.5"][far]["distance_bp"] == 7
    end = binding_context(intervals((1, 1)), ref)["junction_edges"]["A.1"]
    assert end[near]["distance_bp"] == 2 and end[far]["distance_bp"] == 7
    report = junction_report([info])
    assert "1 bp" in report and "A.1" in report and "B.5" in report and "C.4" not in report


def test_all_tied_edges_kept_and_gap_is_not_a_block():
    row = intervals((13, 14), (30, 32))
    row["transcript_id"] = "B.5"
    # Compare with A.1 as well. Only edges 14 and 30 are covered,
    # even though there are additional edges between these blocks.
    ref = catalog()
    info = binding_context(row, ref, product_context("B and A", ref))
    edges = info["junction_edges"]["A.1"]
    assert edges["donor"]["nearest"] == [{"exon": 2, "base1": 14}]
    assert edges["acceptor"]["nearest"] == [{"exon": 4, "base1": 30}]
    assert junction_report([info]).count("Overlap") == 4
    tied = binding_context(intervals((13, 14), (19, 22), (30, 31)), ref)
    assert tied["junction_edges"]["A.1"]["donor"]["nearest"] == [
        {"exon": 2, "base1": 14}, {"exon": 3, "base1": 22}]
    ref = ResearchReference({"A.1": {"chrom": "chrZ", "gene": "TEST", "strand": "+",
                                      "exons": [[1, 40]]}}, None, assembly="build", annotation="v1")
    single = binding_context(intervals((1, 40)), ref)
    assert single["junction_edges"]["A.1"]["donor"]["distance_bp"] is None
    assert junction_report([single]).count("No annotated junction") == 2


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


@pytest.mark.parametrize("change", [{}, {"end_1based": 98}, {"strand": "-"}, {"chrom": "other"},
                                     {"start_1based": True}, {"start_1based": 12}, {"start_1based": None}])
def test_report_only_pairs_consistent_evaluation_spans(change):
    inputs, result = score()
    scope = {"chrom": "chrZ", "strand": "+", "start_1based": 1, "end_1based": 99}
    result["results"][0]["cryptic_splice_evidence"] = {
        "deletion": {"scope": scope}, "replacement": {"scope": {**scope, **change}}}
    with capture_predictions("genome.fa") as observations:
        observe_predictions(inputs, result)
    evidence = trace_intervals([intervals((8, 11))], observations)
    observation, = evidence["ranked"][0]["observations"]
    assert observation["evaluation_span"] == (None if change else [1, 99])
    assert ("1–99" in prediction_report(evidence)) == (not change)
    assert "1–98" not in prediction_report(evidence)
    assert "1 of 1" in coverage_report(evidence)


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


def test_lead_boundary_summary_is_transcript_rank_and_metric_specific():
    ref = catalog()
    row = intervals((8, 11))
    inputs, result = score()
    coverage = [binding_context(row, ref, product_context("A.1 and B.5", ref))]
    with capture_predictions("genome.fa") as observed:
        observe_predictions(inputs, result)
        # The second call evaluated only a pair, not the individual junctions.
        other = deepcopy(result)
        site = other["results"][0]["splice_site_deltas"][0]
        site.update(delta_donor_replacement=None, delta_acceptor_deletion=None, delta_inclusion_deletion=0.03)
        observe_predictions(inputs, other)
        # An unscored record carries old numeric fields that must never be reused.
        site.update(evaluation_status="outside_evaluated_window", delta_donor_replacement=0.2)
        observe_predictions(inputs, other)
        result["results"][0]["splice_site_deltas"][0]["donor"]["position"] = 15
        observe_predictions(inputs, result)
    evidence = trace_intervals([row], observed, reference=ref)
    report = lead_junction_report(coverage, evidence)
    assert "is 3 bp from the exon 2 donor (at the edge in call 1 and one base into the intron in call 4)" in report
    assert "covers the exon 2 acceptor (at the edge in calls 1, 4)" in report
    assert report.split("* B.5.")[1].count("no site-specific value recorded") == 2
    assert "call 2" not in report and "call 3" not in report
    review = lead_review(coverage[0], evidence)
    assert review["calls_with_site_values"] == [1, 2, 4]
    notes = {(x["transcript"], x["boundary"]): x for x in review["boundaries"]}
    assert notes["B.5", "acceptor"]["recorded"] == notes["B.5", "donor"]["recorded"] == 0
    donor = notes["A.1", "donor"]
    assert donor["distance_bp"] == 3 and donor["recorded"] == 2
    assert [x["call"] for x in donor["examples"]] == [1, 4]
    assert donor["examples"][1]["center"] == "adjacent intronic base"
    assert donor["examples"][0]["changes"] == "— / -0.004"
    assert notes["A.1", "acceptor"]["examples"][0]["changes"] == "0 / —"
    evidence["ranked"][0]["rank"] = 2
    assert lead_junction_report(coverage, evidence).count("no site-specific value recorded") == 4
    assert lead_junction_report([], evidence) == ""
    simple = lead_junction_report(coverage, trace_intervals([row], []))
    assert "Call numbers" not in simple and "3 bp" in simple


@pytest.mark.parametrize("strand", ["+", "-"])
def test_intronic_summary_checks_both_ends_even_when_nearest_edges_are_in_one_exon(strand):
    ref = catalog(strand)
    entry = intervals((15, 16))
    context = binding_context(entry, ref, product_context("A.1 and B.5", ref))
    summary = lead_junction_report([context], trace_intervals([entry], []))
    side = "acceptor" if strand == "+" else "donor"
    nearest = context["junction_edges"]["B.5"][side]
    assert nearest["nearest"][0]["base1"] == 8
    assert context["flanking_edges"]["B.5"][side] == {
        "base1": 30, "exon": 3 if strand == "+" else 1, "distance_bp": 14}
    assert "14 bp from" in summary.split("* B.5.")[1]
    assert "3 bp from" in summary.split("* A.1.")[1].split("* B.5.")[0]
    for row in [intervals((13, 17)), intervals((13, 14), (19, 20)), intervals((8, 14))]:
        assert binding_context(row, ref)["flanking_edges"] == {}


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


@pytest.mark.parametrize("strand,other", [("+", "-"), ("-", "+")])
def test_prediction_uses_recorded_model_orientation_not_the_oligo_field(strand, other):
    inputs, result = score()
    inputs[0]["strand"] = other
    result["results"][0]["strand"] = other
    result["splice_eval_backend"] = "splicetransformer"
    entry = dict(intervals((8, 11)), target_strand=strand)
    with capture_predictions("genome.fa") as observations:
        observe_predictions(inputs, result, prediction_strand=strand)
    good = trace_intervals([entry], observations)
    match, = good["ranked"][0]["observations"]
    assert match["input_strand"] == other and match["prediction_strand"] == strand
    report = prediction_report(good)
    signs = {"+": "plus (+)", "-": "minus (-)"}
    assert f"Input row 1 lists the {signs[other]} strand." in report
    assert f"The predictor used the {signs[strand]} strand, matching the ranked target RNA." in report
    assert "submitted strand differs" not in report
    assert "1 of 1" in coverage_report(good)
    wrong = trace_intervals([dict(entry, target_strand=other)], observations)
    assert "prediction records exist only for the opposite strand" in prediction_report(wrong)
    assert "matching the ranked target RNA" not in prediction_report(wrong)
    assert "0 of 1" in coverage_report(wrong)
    with capture_predictions("genome.fa") as unknown:
        observe_predictions(inputs, result)
    assert "0 of 1" in coverage_report(trace_intervals([entry], unknown))


def test_strand_message_is_specific_to_the_input_row_and_call():
    inputs, result = score()
    second = dict(inputs[0], strand="-")
    result["results"].append(dict(result["results"][0], row_index=2, strand="-"))
    with capture_predictions("genome.fa") as observations:
        observe_predictions([*inputs, second], result, prediction_strand="+")
        observe_predictions([*inputs, second], result)
    evidence = trace_intervals([intervals((8, 11))], observations)
    report = prediction_report(evidence)
    line, = [x for x in report.splitlines() if "matching the ranked target RNA" in x]
    assert "Call 1 " in line and "Input row 2 lists the minus (-) strand." in line
    assert "Input row 1" not in line
    assert "Call 2 " in report
    assert "| Rank | Call | Row | Span |" in report
    assert "| 1 | 1 | 2 |" in report and "| 1 | 2 | 2 |" not in report


def test_first_choice_prose_keeps_distinct_windows_and_marks_missing_measurements():
    ref = catalog()
    row = intervals((8, 11))
    inputs, result = score()
    with capture_predictions("genome.fa") as observations:
        observe_predictions(inputs, result)
        other = deepcopy(result)
        other["ref_fasta"] = "unknown.fa"
        other["results"][0]["splice_site_deltas"][0]["donor"]["window_bp"] = 8
        observe_predictions(inputs, other)
    ev = trace_intervals([row], observations, reference=ref)
    before = deepcopy(ev)
    report = lead_junction_report([binding_context(row, ref)], ev)
    assert "Call 1, row 1, supplied genome. Predicted donor changes at 14 ±2" in report
    assert "Call 2, row 1, other genome (unverified). Predicted donor changes at 14 ±8" in report
    assert report.count("— / -0.004") == report.count("0 / —") == 2
    assert "— / —" not in report
    assert "A dash means no recorded value" in report
    assert "No prediction" not in report
    assert ev == before


def test_multiple_input_rows_can_share_a_prediction_strand():
    inputs, result = score()
    inputs.append(deepcopy(inputs[0]))
    result["results"].append(dict(result["results"][0], row_index=2))
    with capture_predictions("genome.fa") as observations:
        observe_predictions(inputs, result, prediction_strand="-")
    entry = dict(intervals((8, 11)), target_strand="-")
    split = dict(intervals((8, 9), (10, 11)), rank=2)
    report = prediction_report(trace_intervals([entry, split], observations))
    assert "Input rows 1, 2 list the plus (+) strand." in report
    assert report.count("The predictor used the minus (-) strand") == 1
    assert "a split binding site has no single genomic footprint" in report
    assert all(line.count("|") == 11 for line in report.splitlines() if line.startswith("|"))


def test_do_not_select_one_example_from_many_first_choice_values():
    ref = catalog()
    row = intervals((8, 11))
    inputs, result = score()
    with capture_predictions("genome.fa") as observations:
        for i in range(6):
            result["results"][0]["splice_site_deltas"][0]["delta_donor_replacement"] = -i
            observe_predictions(inputs, result)
    ev = trace_intervals([row], observations, reference=ref)
    report = lead_junction_report([binding_context(row, ref)], ev)
    assert "All 6 donor records are in the prediction table" in report
    assert "All 6 acceptor records are in the prediction table" in report
    assert "row 1," not in report
    assert "— / -5" in prediction_report(ev)


@pytest.mark.parametrize("field,value", [("strand", "-"), ("chrom", "chrY")])
def test_inconsistent_site_record_never_creates_a_score(field, value):
    inputs, result = score()
    result["results"][0]["splice_site_deltas"][0]["acceptor"][field] = value
    with capture_predictions("genome.fa") as observations:
        observe_predictions(inputs, result, prediction_strand="+")
    check = trace_intervals([intervals((8, 11))], observations)
    assert "site coordinates disagree" in prediction_report(check)
    assert "0 of 1" in coverage_report(check)
