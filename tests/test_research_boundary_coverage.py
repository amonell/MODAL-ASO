"""Compare the headline with the actual site-specific evidence for each transcript."""
from copy import deepcopy
import pytest

from aso_agents.research_context import binding_context, product_context
from aso_agents.research_evidence import boundary_coverage
from test_research_boundary_roles import recorded
from test_research_evidence import catalog, intervals
from test_research_measurements import export


@pytest.mark.parametrize("strand", ["+", "-"])
def test_each_boundary_counts_once_including_a_recorded_zero(strand):
    row, evidence = recorded(strand, correct=True, n=7)
    before = deepcopy(evidence)
    trace, = evidence["ranked"]
    note = boundary_coverage(row, trace)
    assert "2 of 2" in note and "one simulation" in note
    assert "no value" not in note.lower()
    assert before == evidence


def test_adjacent_window_counts_once_and_is_defined_in_the_report():
    from aso_agents.research_evidence import capture_predictions, observe_predictions, trace_intervals
    from test_research_evidence import score

    ref = catalog()
    inputs, result = score()
    row = intervals((8, 11))
    source = result["results"][0]["splice_site_deltas"][0]
    with capture_predictions("genome.fa") as seen:
        source["donor"]["position"] = 15
        observe_predictions(inputs, result)
        source["donor"]["position"] = 14
        observe_predictions(inputs, result)
    audit = trace_intervals([row], seen, reference=ref)
    trace, = audit["ranked"]
    note = boundary_coverage(binding_context(row, ref), trace)
    assert "2 of 2" in note and "one base into the intron" in note
    trace["observations"].pop()
    assert boundary_coverage(binding_context(row, ref), trace) == note


@pytest.mark.parametrize("options", [
    {}, {"opposite": True}, {"transcript": "B.5"}, {"coincident": True, "pair_only": True},
    {"correct": True, "pair_only": True}, {"correct": True, "status": "outside_evaluated_window"},
])
def test_paired_or_unrelated_measurements_do_not_fill_a_gap(options):
    row, evidence = recorded(**options)
    note = boundary_coverage(row, evidence["ranked"][0])
    assert "0 of 2" in note
    assert "A.1 exon 2 donor" in note and "A.1 exon 3 acceptor" in note


def test_coincident_transcript_locations_are_counted_per_transcript():
    row = binding_context(intervals((15, 18)), catalog(), product_context("A.1 and C.4", catalog()))
    _, evidence = recorded(correct=True)
    trace = evidence["ranked"][0]
    site = trace["observations"][0]["sites"][0]
    site["scores"].update(delta_donor_deletion=0, delta_acceptor_replacement=0)
    note = boundary_coverage(row, trace)
    assert "2 of 4" in note and "one simulation" not in note
    assert "C.4 exon 2 donor" in note and "C.4 exon 3 acceptor" in note
    assert "A.1 exon" not in note and "per transcript" in note


def test_unpaired_simulations_cannot_be_combined_across_calls():
    row, evidence = recorded(correct=True, n=2)
    trace = evidence["ranked"][0]
    trace["observations"][1]["sites"][0]["scores"] = {
        "delta_acceptor_replacement": 0.3, "delta_donor_deletion": 0.05}
    note = boundary_coverage(row, trace)
    assert "2 of 2" in note and "same record" in note
    assert "one simulation" not in note


def test_headline_describes_missing_edges_even_if_the_interval_was_scored(tmp_path):
    def only_pair(output):
        site = output["results"][0]["splice_site_deltas"][0]
        site.update(delta_acceptor_deletion=None, delta_donor_replacement=None, delta_inclusion_deletion=0)
    _, _, report, _ = export(tmp_path, only_pair)
    front = report.split("## Preferred site")[0]
    assert "1 of 3 ranked intervals" in front
    assert "0 of 2" in front and "A.1 exon 2" in front
    assert "first choice" in front and "per transcript" in front
    assert report.count("0 of 2 nearby") == 1


def test_do_not_invent_boundaries_or_a_measurement_for_an_absent_prediction(tmp_path):
    row, evidence = recorded()
    row["junction_edges"]["A.1"] = {kind: {"nearest": []} for kind in ("acceptor", "donor")}
    row["flanking_edges"].clear()
    assert not boundary_coverage(row, evidence["ranked"][0])
    _, _, report, _ = export(tmp_path, calls=0)
    assert "No splice predictions" in report and "nearby splice boundaries" not in report


def test_keep_all_tied_edges_and_bound_the_headline():
    row = binding_context(intervals((13, 14), (19, 22), (30, 31)), catalog(),
                          product_context("A.1 and B.5", catalog()))
    trace = {"rank": 1, "observations": []}
    count = sum(len(side["nearest"]) for edges in row["junction_edges"].values() for side in edges.values())
    assert count > 4
    note = boundary_coverage(row, trace)
    assert f"0 of {count}" in note and "A.1 exon" not in note and "below" in note
