"""Check report coverage independently of which facts the reviewer happened to cite."""
import csv
from copy import deepcopy
import json
from pathlib import Path

import pytest

from aso_agents.candidate_assessment import off_target_evidence, write_assessment_artifacts
from aso_agents.report_recommendations import recommendations_html
from aso_agents.shortlist_evidence import citation, evidence_catalog
from aso_agents.splice_recommendations import annotate_route_recommendation, resolve_routing_exon_objectives
from evals.panel_evidence import verified_sources
from test_report_recommendation_browser import recommendation_data
from test_shortlist_screen_scope import row_with_screen
from test_splice_recommendation_evidence import goal, site


def fixture(effect="inclusion", values=(.05, .01), **kwargs):
    row = row_with_screen()
    refs = row["candidate_assessment"]["off_target"]["references_by_species"]
    row["source_annotations"] = source = {
        "off_target_screening_status_by_species": {"organism": "complete"},
        "off_target_search_provenance_by_species": refs,
        "off_target_search_status": "complete", "Off_target_mismatch_budget": 2,
        "off_target_exact_count_unit": "loci", "Off_target_exact_count": 0,
        "Off_target_1mm_count": 1, "Off_target_2mm_count": 12,
        "splice_site_deltas": [site(values)], **kwargs}
    row["candidate_assessment"]["off_target"] = off_target_evidence(row)
    paired = annotate_route_recommendation(dict(splice_site_deltas=source["splice_site_deltas"]), [],
                                           resolve_routing_exon_objectives(goal(effect)))
    row["exon_objective_evidence"] = paired["exon_objective_evidence"]
    return row


def export(tmp_path, selected, *, rows=None, status="completed"):
    rows = rows or [selected]
    entry, = evidence_catalog(rows).values()
    path = "/contexts/0/candidate_assessment/unavailable_evidence"
    item = dict(candidate_id=entry["id"], why_chosen="First.", tradeoff="Uncertain.", panel_role="Example.",
                evidence=[citation(entry, path)], comparison_evidence=[], evidence_paths=[path])
    review = dict(status=status, recommendations={entry["id"]: item})
    original = deepcopy((rows, selected, review))
    paths = write_assessment_artifacts(rows, [selected], {}, tmp_path, review=review)
    assert original == (rows, selected, review)
    saved = json.loads(Path(paths["recommended_shortlist_json"]).read_text())
    assert saved["review"] == review
    recorded = saved["records"][0]["recommendation_review"]
    assert recorded["why_chosen"] == item["why_chosen"] and recorded["evidence"][0] == item["evidence"][0]
    assert len(recorded["evidence_paths"]) == len(set(recorded["evidence_paths"]))
    checked, = verified_sources(Path(paths["candidate_assessments_json"]), saved)
    with Path(paths["recommended_shortlist_csv"]).open(newline="") as fp:
        exported, = csv.DictReader(fp)
    assert json.loads(exported["recommendation_review"]) == recorded
    data = recommendation_data(1)
    data["records"][0]["recommendation"] = recorded
    return (Path(paths["recommended_shortlist_md"]).read_text(), recommendations_html(data), checked["own"])


@pytest.mark.parametrize("effect,values", [("inclusion", (.05, .01)), ("skipping", (-.05, -.01))])
def test_both_reading_views_include_the_scoped_search_and_paired_prediction(tmp_path, effect, values):
    row = fixture(effect, values)
    text, page, facts = export(tmp_path, row)
    for document in (text, page):
        assert "0 loci with an exact match, 1 with one mismatch and 12 with two mismatches" in document
        assert "both strands of build17" in document and "exon junctions were not searched" in document
        assert "TX_NEUTRAL.2" in document and "paired" in document.lower()
        assert f"toward {effect}" in document and "0.0300" in document
        assert "activity in cells" in document
    prefix = "/rows/0/candidate_assessment/off_target/"
    assert facts[prefix + "counts_by_mismatch"] == [0, 1, 12, None]
    assert facts[prefix + "references_by_species/organism/count_unit"] == "genomic_loci"
    assert facts[prefix + "status"] == "complete_within_declared_scope"
    path = "/rows/0/exon_objective_evidence/0/measurements/0/"
    assert facts[path + "values"] == list(values)
    assert facts[path + "prediction/directional_mean"] == pytest.approx(.03)
    assert facts[path + "prediction/direction"] == ("increase" if effect == "inclusion" else "decrease")


def test_one_identity_in_two_contexts_uses_only_the_selected_record(tmp_path):
    first = fixture(values=(.99, .99))
    other = fixture(Off_target_exact_count=1, Off_target_0mm_genes="EXAMPLE")
    first["job_id"], other["job_id"] = "first", "second"
    text, _, facts = export(tmp_path, other, rows=[first, other])
    assert "0.9900" not in text and "0.0300" in text
    assert "1 locus with an exact match" in text and "EXAMPLE" in text
    assert facts["/rows/1/source_annotations/Off_target_0mm_genes"] == "EXAMPLE"
    assert not any(p.startswith("/rows/0/") and "unavailable_evidence" not in p for p in facts)


@pytest.mark.parametrize("change", ["missing", "altered", "mismatched", "invalid", "ambiguous", "partial"])
def test_no_fabricated_exon_mean_or_zero_on_incomplete_evidence(tmp_path, change):
    row = fixture(values=(.01, None) if change == "partial" else (.01, .05))
    pair = row["exon_objective_evidence"][0]
    rows = [row]
    if change == "missing":
        row["source_annotations"].pop("splice_site_deltas")
    if change == "altered":
        pair["measurements"][0]["prediction"]["directional_mean"] = 9.0
    if change == "mismatched":
        row["source_annotations"]["splice_site_deltas"][0]["donor"]["position"] += 1
    if change == "invalid":
        pair["reference_transcript_id"] = "<script>"
    if change == "ambiguous":
        rows.append(fixture(values=(.2, .3)))
    text, page, facts = export(tmp_path, row, rows=rows)
    assert all("paired" in t.lower() and "unavailable" in t.lower() and "0.0300" not in t
               and "0.0000" not in t and "<script>" not in t for t in (text, page))
    assert not any("exon_objective_evidence" in k for k in facts)


@pytest.mark.parametrize("change", ["wrong_unit", "incorrect", "capped", "no_provenance", "not_measured"])
def test_missing_or_conflicting_search_cannot_be_presented_as_no_hits(tmp_path, change):
    row = fixture()
    screen = row["candidate_assessment"]["off_target"]
    if change == "wrong_unit":
        screen["unit"] = "genes"
    if change == "incorrect":
        row["source_annotations"]["Off_target_exact_count"] = 2
    if change == "capped":
        row["source_annotations"]["off_target_mapping_capped"] = True
    if change == "no_provenance":
        screen["references_by_species"] = {}
    if change == "not_measured":
        screen["counts_by_mismatch"][1] = None
    text, page, facts = export(tmp_path, row)
    assert all("Bowtie found" not in t and "0.0300" in t for t in (text, page))
    assert not any("counts_by_mismatch" in k for k in facts)


def test_zero_sign_disagreement_and_multiple_windows_are_kept_separate(tmp_path):
    row = fixture(splice_site_deltas=[site((.0, .0)), site((.03, -.01), window_bp=30)])
    text, page, facts = export(tmp_path, row)
    for document in (text, page):
        assert "0.0000" in document and "0.0100" in document
        assert "opposite directions" in document
        assert "10 bp" in document and "30 bp" in document
    assert len([p for p in facts if p.endswith("/prediction/directional_mean")]) == 2


def test_do_not_relabel_provisional_records_as_reviewed(tmp_path):
    text, _, facts = export(tmp_path, fixture(), status="pending")
    assert "Provisional panel" in text and "Bowtie found" not in text
    assert len(facts) == 1



def test_incomplete_window_does_not_hide_another_complete_result(tmp_path):
    row = fixture(splice_site_deltas=[site((.00002, .00004)), site((.03, None), window_bp=30)])
    text, page, facts = export(tmp_path, row)
    for document in (text, page):
        assert 'toward inclusion was 3e-05.' in document and 'was 0.0000.' not in document
        assert 'unavailable for one or more' in document
    assert len([p for p in facts if p.endswith("/prediction/directional_mean")]) == 1


def test_matching_zero_cannot_hide_a_boolean(tmp_path):
    row = fixture(values=(0.0, 0.0))
    row["exon_objective_evidence"][0]["measurements"][0]["prediction"]["directional_mean"] = False
    text, _, facts = export(tmp_path, row)
    assert "paired exon prediction is unavailable" in text
    assert not any("exon_objective_evidence" in k for k in facts)


def test_inconsistent_source_counts_cannot_support_a_summary(tmp_path):
    row = fixture()
    row["Off_target_exact_count"] = 1
    row["candidate_assessment"]["off_target"] = off_target_evidence(row)
    text, _, facts = export(tmp_path, row)
    assert "Bowtie found" not in text
    assert not any("counts_by_mismatch" in k for k in facts)


def test_escape_report_checks_in_browser():
    data = recommendation_data(1)
    data["records"][0]["recommendation"]["report_checks"] = ["<script>alert(1)</script>"]
    page = recommendations_html(data)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script>" not in page


@pytest.mark.parametrize("first, phrase", [
    ("span_deletion_with_output_zero_padding", "span deletion with zero padding of the prediction"),
    ("length_preserving_N_mask", "N mask with unchanged sequence length"),
])
@pytest.mark.parametrize("effect,values", [("inclusion", (.05, .01)), ("skipping", (-.05, -.01))])
def test_exon_changes_name_their_methods_without_a_site_or_panel_comparison(tmp_path, effect, values, first, phrase):
    method = {"first": first, "second": "same_length_repeat_replacement"}
    row = fixture(effect, values, perturbation_model=method)
    text, page, facts = export(tmp_path, row)
    for document in (text, page):
        assert f"{values[0]:.4f} after {phrase}" in document
        assert f"{values[1]:.4f} after replacement with an equal-length repeat" in document
        assert "0.0300" in document
    for field in ("first", "second"):
        assert facts["/rows/0/source_annotations/perturbation_model/" + field] == method[field]


@pytest.mark.parametrize("change", ["missing", "partial", "unexpected", "reversed", "disagree", "stale", "alternate"])
def test_unverified_methods_keep_both_numbers_without_guessing_the_labels(tmp_path, change):
    method = {"first": "span_deletion_with_output_zero_padding", "second": "same_length_repeat_replacement"}
    row = fixture(perturbation_model=method)
    original = deepcopy(row)
    if change == "missing":
        row["source_annotations"].pop("perturbation_model")
    elif change == "partial":
        method.pop("second")
    elif change == "unexpected":
        method["first"] = "unknown"
    elif change == "reversed":
        method["first"], method["second"] = method["second"], method["first"]
    elif change == "disagree":
        row["perturbation_model"] = {**method, "first": "length_preserving_N_mask"}
    elif change == "stale":
        row["source_annotations"]["perturbation_model"]["first"] = "length_preserving_N_mask"
    elif change == "alternate":
        row["source_annotations"]["splice_eval_summary"] = {
            "perturbation_model": {**method, "first": "length_preserving_N_mask"}}
    text, page, facts = export(tmp_path, row, rows=[original] if change == "stale" else None)
    for document in (text, page):
        assert "0.0500" in document and "0.0100" in document and "0.0300" in document
        assert "simulation methods could not be verified" in document
        assert "0.0500 after" not in document and "0.0100 after" not in document
    assert not any("/perturbation_model/" in k for k in facts)
