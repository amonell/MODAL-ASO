"""Only compare measured fields, using the records actually shown to readers."""
from copy import deepcopy

import pytest

from aso_agents.shortlist_report_sources import pool_comparison_text
from aso_agents.splice_recommendations import prediction_evidence
from evals.panel_evidence import verified_sources
from test_shortlist_panel_comparison import panel
from test_shortlist_pool_context import export


def examples(kind="acceptor", effect="inclusion"):
    rows = panel(effect=effect, scores=(.07, .06, .09, .02), counts=(7, 4, 9, 2))
    for row, weight in zip(rows, (10, 6, 4, 2), strict=True):
        source = row["source_annotations"]
        source["Off_target_weighted_risk_score"] = weight
        source["perturbation_model"].update(first="span_deletion_with_output_zero_padding",
                                            second="same_length_repeat_replacement")
        site, = source["splice_site_deltas"]
        pos = site[kind]["position"]
        label = f"{kind}@{pos}"
        direction = "increase" if effect == "inclusion" else "decrease"
        values = [-.04, .125]
        site.update(site_kind=kind, canonical_label=label, delta_direction=direction)
        site[f"delta_{kind}_deletion"], site[f"delta_{kind}_replacement"] = values
        row.update(selected_site_kind=kind, selected_site_position=pos, route_label=label, site_label=label,
                   selected_effect_evidence=[dict(label=label, prediction=prediction_evidence(values, direction))])
    return rows


def sources(tmp, panel):
    return verified_sources(tmp / "artifacts/candidates/candidate_assessments.json", panel)


@pytest.mark.parametrize("kind,effect", [("donor", "skipping"), ("acceptor", "inclusion")])
def test_report_separates_saved_site_changes_from_paired_and_weighted_values(tmp_path, kind, effect):
    data, md, html = export(tmp_path, examples(kind, effect))
    for text in (md, html):
        assert f"At the selected {kind}" in text
        assert "-0.0400" in text and "0.1250" in text
        assert "paired score" in text and "0.0700" in text and "0.0600" in text
        assert "Weighted match score" in text and "6 (lowest, panel range 6 to 10)" in text
        assert "deletion" in text.lower() and "replacement" in text.lower()
    for i, item in enumerate(sources(tmp_path, data)):
        facts = item["own"]
        assert facts[f"/rows/{i}/selected_effect_evidence/0/prediction/values"] == [-.04, .125]
        assert facts[f"/rows/{i}/source_annotations/splice_site_deltas/0/delta_{kind}_deletion"] == -.04
        assert facts[f"/rows/{i}/source_annotations/Off_target_weighted_risk_score"] == [10, 6][i]


@pytest.mark.parametrize("change", ["missing", "conflict", "partial", "method", "label", "unknown", "boolean",
                                     "duplicate", "unscored", "position", "wrong_kind", "wrong_direction", "reversed"])
def test_inconsistent_site_is_never_reported_as_an_exon_change(tmp_path, change):
    rows = examples()
    for row in rows[:2]:
        source = row["source_annotations"]
        site, = source["splice_site_deltas"]
        if change == "missing":
            row.pop("selected_effect_evidence")
        elif change == "conflict":
            site["delta_acceptor_deletion"] = .04
        elif change == "partial":
            row["selected_effect_evidence"][0]["prediction"]["values"][1] = None
        elif change == "method":
            source["perturbation_model"]["first"] = "unspecified"
        elif change == "reversed":
            method = source["perturbation_model"]
            method["first"], method["second"] = method["second"], method["first"]
        elif change == "label":
            row["route_label"] = "other"
        elif change == "unknown":
            row["selected_effect_evidence"][0]["prediction"]["values"][0] = "unknown"
        elif change == "boolean":
            site["delta_acceptor_deletion"] = False
        elif change == "duplicate":
            source["splice_site_deltas"].append(deepcopy(site))
        elif change == "unscored":
            site["evaluation_status"] = "unavailable"
        elif change == "position":
            row["selected_site_position"] += 1
        elif change == "wrong_kind":
            row["selected_site_kind"] = "donor"
        elif change == "wrong_direction":
            row["selected_effect_evidence"][0]["prediction"]["direction"] = "decrease"
    _, md, html = export(tmp_path, rows)
    for text in (md, html):
        assert "At the selected " not in text


def test_mask_and_small_values_are_displayed_under_the_recorded_method(tmp_path):
    rows = examples("donor")
    for row in rows:
        src = row["source_annotations"]
        src["perturbation_model"]["first"] = "length_preserving_N_mask"
        src["splice_site_deltas"][0]["delta_donor_deletion"] = .000001
        row["selected_effect_evidence"][0]["prediction"] = prediction_evidence([.000001, .125], "increase")
    data, md, html = export(tmp_path, rows)
    for text in (md, html):
        assert "N mask" in text and "1e-06" in text and "0.1250" in text
        assert "span deletion" not in text.lower()


@pytest.mark.parametrize("change", ["missing", "negative", "alias", "boolean", "unavailable", "expression_only"])
def test_weighted_comparison_needs_every_member_and_consistent_names(tmp_path, change):
    rows = examples()
    src = rows[1]["source_annotations"]
    if change == "missing":
        src.pop("Off_target_weighted_risk_score")
    elif change == "negative":
        src["Off_target_weighted_risk_score"] = -1
    elif change == "alias":
        rows[1]["off_target_weighted_risk_score"] = 12
    elif change == "boolean":
        src["Off_target_weighted_risk_score"] = True
    elif change == "unavailable":
        src["Off_target_weighted_risk_score"] = "unknown"
    elif change == "expression_only":
        src["Off_target_expression_weighted_risk"] = src.pop("Off_target_weighted_risk_score")
    _, md, html = export(tmp_path, rows)
    assert "Weighted match score" not in md and "Weighted match score" not in html


def test_unselected_scores_are_traceable_to_all_and_only_eligible_records(tmp_path):
    rows = examples()
    rows[1]["candidate_assessment"]["selection_eligible"] = False
    saved, md, page = export(tmp_path, rows, selected=(3, 0))
    for text in (md, page):
        assert "Scores behind the comparison" in text
        assert "2 = 0.0900" in text
        assert "1 = 0.0600" not in text
        assert "1 of 1 unselected eligible ASO" in text
        assert "1 scored above the highest" in text
    observations = [x for obj in sources(tmp_path, saved) for x in obj["compared_by_member_sha256"].values()]
    values = {k: v for obs in observations for k, v in obs.items()}
    assert values["/rows/2/exon_objective_evidence/0/measurements/0/prediction/directional_mean"] == .09
    assert values["/rows/2/candidate_assessment/selection_eligible"] is True
    assert all(not k.startswith("/rows/1/") for k in values)


def test_changed_counts_must_match_source_records_before_display(tmp_path):
    data, _, _ = export(tmp_path, examples())
    assert pool_comparison_text(data)
    data["pool_comparison"]["above_low"] = 2
    assert pool_comparison_text(data) == ""


def test_larger_than_inline_budget_cannot_leave_a_partial_group(tmp_path, monkeypatch):
    from aso_agents import shortlist_report_sources as report
    monkeypatch.setattr(report, "_MAX_POOL_CITATION_BYTES", 32)
    saved, md, page = export(tmp_path, examples())
    assert "pool_comparison" not in saved
    assert "pool_evidence_start" not in saved["records"][0]["recommendation_review"]
    assert "Scores behind" not in md and "Scores behind" not in page
    assert all("paired score" in text for text in (md, page))


def test_unused_context_cannot_steal_an_eligible_members_citation(tmp_path):
    rows = examples()
    other = deepcopy(rows[-1])
    other.update(job_id="unselected", selection_rank=8)
    other["candidate_assessment"]["selection_eligible"] = False
    saved, md, page = export(tmp_path, [other, *rows], selected=(1, 2))
    facts = sources(tmp_path, saved)[0]["compared_by_member_sha256"]
    assert len(facts) == 2
    assert all("4 = 0.0200" in text for text in (md, page))
    assert any("/rows/4/candidate_assessment/selection_eligible" in f for f in facts.values())


@pytest.mark.parametrize("change", ["eligibility", "missing", "row", "wrong_owner", "different_effect",
                                     "source", "wrong_id", "different_score", "blank_ref", "duplicate", "selected_source"])
def test_edited_shortlist_suppresses_stale_comparison(tmp_path, change):
    from aso_agents.report_recommendations import recommendations_html
    from aso_agents.report_explorer_data import project_run
    from aso_agents.report_assessment import render_shortlist_markdown
    import json

    saved, _, _ = export(tmp_path, examples())
    first = saved["records"][0]["recommendation_review"]
    refs = first["comparison_evidence"]
    if change == "eligibility":
        refs[0]["value"] = 1
    elif change == "missing":
        refs.pop()
    elif change == "row":
        refs[1]["pool_row_index"] += 2
    elif change == "wrong_owner":
        refs[0]["candidate_id"] = first["candidate_id"]
    elif change == "different_effect":
        saved["pool_comparison"]["effect"] = "skipping"
    elif change == "source":
        refs[0]["source_pointer"] = "/rows/1/candidate_assessment/selection_eligible"
    elif change == "wrong_id":
        saved["review"]["ranked_ids"][-1] = "unexpected"
    elif change == "different_score":
        refs[1]["value"] += .1
    elif change == "selected_source":
        score, = (r for r in first["evidence"] if r["path"].endswith("/prediction/directional_mean"))
        score["value"] += 1e-8
    elif change == "blank_ref":
        refs[-1] = {}
    elif change == "duplicate":
        refs.extend(refs[:2])
    assert not pool_comparison_text(saved)
    md = render_shortlist_markdown(saved, 4)
    path = tmp_path / "artifacts/candidates/recommended_shortlist.json"
    path.write_text(json.dumps(saved))
    html = recommendations_html(project_run(tmp_path))
    assert "unselected eligible ASO" not in md and "unselected eligible ASO" not in html


def test_unknown_perturbation_or_other_settings_never_get_a_deletion_label(tmp_path):
    rows = examples()
    for row in rows:
        method = row["source_annotations"]["perturbation_model"]
        method["flanking_size_bp"] = method.pop("context_len")
        method["first"] = "length_preserving_N_mask"
    saved, md, html = export(tmp_path, rows)
    assert all("N mask" in text and "span deletion" not in text.lower() for text in (md, html))
    assert all(any(k.endswith("/flanking_size_bp") for k in item["own"]) for item in sources(tmp_path, saved))


def with_screening_records():
    rows = examples()
    r = rows[0]
    r["binding_intervals_bed0_half_open"] = [["chr8", 200, 218]]
    r["strand"] = "+"
    src = r["source_annotations"]
    src["splice_eval_backend"] = "splicetransformer"
    scan = dict(status="scanned_within_declared_scope",
                scope=dict(chrom="chr8", start_1based=191, end_1based=250, strand="+",
                           annotation_radius_nt=0, excluded_intervals_1based_inclusive=[[201, 218]]),
                sites={"donor": dict(scanned_position_count=32, positive_gain_position_count=9, max_delta=.125,
                                     largest_gain=dict(position_1based=225, reference_score=.25,
                                                       perturbed_score=.375, delta=.125))})
    evidence = dict(model="SpliceTransformer", first_perturbation=src["perturbation_model"]["first"],
                    deletion=scan, replacement=deepcopy(scan))
    src["cryptic_splice_evidence"] = evidence
    r["candidate_assessment"]["cryptic_splice_evidence"] = deepcopy(evidence)
    return rows


def test_saved_flags_keep_their_simulation_and_scope_in_both_views(tmp_path):
    saved, md, page = export(tmp_path, with_screening_records())
    for text in (md, page):
        assert "Outside the binding interval" in text
        assert "225" in text and "0.1250" in text and "review flag" in text
        assert "191" in text and "250" in text and "donor" in text
    first, other = sources(tmp_path, saved)
    assert not any("cryptic_splice_evidence" in k for k in other["own"])
    for method in ("deletion", "replacement"):
        base = f"/rows/0/candidate_assessment/cryptic_splice_evidence/{method}/"
        assert first["own"][base + "sites/donor/largest_gain/position_1based"] == 225
        assert first["own"][base + "sites/donor/largest_gain/delta"] == .125
        assert first["own"][base + "scope/excluded_intervals_1based_inclusive"] == [[201, 218]]


@pytest.mark.parametrize("change", ["span", "chrom", "inside", "strand", "incomplete", "model", "operation",
                                     "delta", "highest", "null", "unmeasured", "empty", "no_source", "conflict",
                                     "too_many", "radius", "annotated"])
def test_an_unverified_flag_does_not_become_a_negative_or_an_observation(tmp_path, change):
    rows = with_screening_records()
    row = rows[0]
    evidence = row["source_annotations"]["cryptic_splice_evidence"]
    if change == "model":
        evidence["model"] = "other"
    if change == "operation":
        evidence["first_perturbation"] = "other"
    for name in ("deletion", "replacement"):
        record = evidence[name]
        site = record["sites"]["donor"]
        if change == "span":
            record["scope"]["excluded_intervals_1based_inclusive"] = [[201, 217]]
        elif change == "chrom":
            record["scope"]["chrom"] = "Other"
        elif change == "inside":
            site["largest_gain"]["position_1based"] = 201
        elif change == "strand":
            record["scope"]["strand"] = "-"
        elif change == "incomplete":
            record["status"] = "incomplete"
        elif change == "delta":
            site["largest_gain"]["perturbed_score"] = .7
        elif change == "highest":
            site["max_delta"] = .8
        elif change == "null":
            site["largest_gain"] = None
        elif change == "unmeasured":
            site["scanned_position_count"] = 0
        elif change == "too_many":
            site["scanned_position_count"] = 43
        elif change == "radius":
            record["scope"]["annotation_radius_nt"] = False
        elif change == "annotated":
            record["scope"]["annotation_radius_nt"] = 2
            site["largest_gain"]["nearest_annotated_distance_nt"] = 2
        elif change == "empty":
            record["sites"] = None
    if change == "no_source":
        del row["source_annotations"]["cryptic_splice_evidence"]
    elif change == "conflict":
        evidence["deletion"]["sites"]["donor"]["max_delta"] = .234
    else:
        row["candidate_assessment"]["cryptic_splice_evidence"] = deepcopy(evidence)
    _, md, page = export(tmp_path, rows)
    for text in (md, page):
        assert "Outside the binding interval" not in text and "no review flags" not in text.lower()


def with_expression(values, tissue="Dataset A (sample)"):
    from aso_agents.candidate_assessment import off_target_evidence
    rows = examples()
    for row, value in zip(rows, values):
        row.update(Off_target_expression_weighted_risk=value, Off_target_expression_tissue=tissue)
        row["candidate_assessment"]["off_target"] = off_target_evidence(row)
    return rows


def test_report_compares_expression_over_the_whole_selected_panel_and_cites_each_value(tmp_path):
    rows = with_expression([0, 2.25, 4, 2.75])
    # The other type of site is still part of the selected panel.
    rows[-1] = examples("donor")[-1]
    rows[-1].update(Off_target_expression_weighted_risk=2.75, Off_target_expression_tissue="Dataset A (sample)")
    from aso_agents.candidate_assessment import off_target_evidence
    rows[-1]["candidate_assessment"]["off_target"] = off_target_evidence(rows[-1])
    result, markdown, html = export(tmp_path, rows, selected=(1, 2, 3, 0))
    for text in (markdown, html):
        assert "Expression-weighted score" in text
        assert "4 (highest, panel range 0 to 4)" in text
        assert "0 (lowest, panel range 0 to 4)" in text
        assert "2.75 (panel range 0 to 4)" in text
        assert "Dataset A (sample)" in text and "Weighted match score" in text
    for i, item in zip((1, 2, 3, 0), sources(tmp_path, result), strict=True):
        assert item["own"][f"/rows/{i}/Off_target_expression_weighted_risk"] == [0, 2.25, 4, 2.75][i]
        assert item["own"][f"/rows/{i}/candidate_assessment/off_target/expression_tissue"] == "Dataset A (sample)"


@pytest.mark.parametrize("change", ["missing", "unknown", "invalid", "different_tissue", "unrecorded_tissue",
                                    "ambiguous_tissue", "conflicting_score", "unavailable", "unsafe_tissue"])
def test_reject_incomplete_or_incompatible_expression_comparison(tmp_path, change):
    from aso_agents.candidate_assessment import off_target_evidence
    rows = with_expression([0, 15])
    if change == "missing":
        rows[1].pop("Off_target_expression_weighted_risk")
    elif change == "unknown":
        rows[1]["Off_target_expression_weighted_risk"] = "unknown"
    elif change == "invalid":
        rows[1]["Off_target_expression_weighted_risk"] = -1
    elif change == "different_tissue":
        rows[1]["Off_target_expression_tissue"] = "Dataset B"
    elif change == "unrecorded_tissue":
        for row in rows:
            row.pop("Off_target_expression_tissue", None)
    elif change == "ambiguous_tissue":
        rows[1]["off_target_expression_tissue"] = "Dataset B"
    elif change == "conflicting_score":
        rows[1]["off_target_expression_weighted_risk"] = 18
    elif change == "unavailable":
        for row in rows:
            row["Off_target_expression_tissue"] = "unavailable"
    else:
        for row in rows:
            row["Off_target_expression_tissue"] = "<a>bad</a>"
    for row in rows:
        row["candidate_assessment"]["off_target"] = off_target_evidence(row)
    data, _, _ = export(tmp_path, rows)
    for member in data["records"]:
        text = member["recommendation_review"]["report_comparison"]
        assert "Expression-weighted score" not in text
        assert "Weighted match score" in text


def test_expression_comparison_retains_ties_and_small_values(tmp_path):
    rows = with_expression([1.0000000000001, 1.0000000000002, .000000002, .000000002])
    data, _, _ = export(tmp_path, rows, selected=(0, 1, 2, 3))
    parts = [r["recommendation_review"]["report_comparison"].split("Expression-weighted score", 1)[1]
             for r in data["records"]]
    assert all("highest" not in t for t in parts[:2])
    assert all("tied for lowest" in t and "2e-09" in t for t in parts[2:])


def test_show_absolute_difference_between_the_two_values_without_changing_order(tmp_path):
    rows = examples()
    for row, vals in zip(rows, [[-.2, .15], [.03, .03], [.100001, .100002]]):
        site, = row["source_annotations"]["splice_site_deltas"]
        site["delta_acceptor_deletion"], site["delta_acceptor_replacement"] = vals
        row["selected_effect_evidence"][0]["prediction"] = prediction_evidence(vals, "increase")
    result, md, html = export(tmp_path, rows, selected=(2, 1, 0))
    for text in (md, html):
        assert "absolute difference between the two predictions was 0.3500" in text
        assert "absolute difference between the two predictions was 0.0000" in text
        assert "absolute difference between the two predictions was 1e-06" in text
    for i, item in zip((2, 1, 0), sources(tmp_path, result), strict=True):
        assert item["own"][f"/rows/{i}/selected_effect_evidence/0/prediction/values"] == rows[i]["selected_effect_evidence"][0]["prediction"]["values"]


@pytest.mark.parametrize("change", ["dataset", "samples", "label", "ambiguous", "missing", "multiple",
                                    "no_id", "different_hits"])
def test_comparison_checks_expression_dataset_when_supplied(tmp_path, change):
    rows = with_expression([1, 3])
    for index, row in enumerate(rows[:2]):
        row["Off_target_expression_details"] = [dict(
            dataset_id="d1", tissue_label="Dataset A (sample)", cells_sampled=50, matched_genes=index)]
    details = rows[0]["Off_target_expression_details"]
    if change == "dataset":
        details[0]["dataset_id"] = "d2"
    elif change == "samples":
        details[0]["cells_sampled"] = 10
    elif change == "label":
        details[0]["tissue_label"] = "another tissue"
    elif change == "ambiguous":
        rows[0]["off_target_expression_details"] = [dict(details[0], dataset_id="d2")]
    elif change == "missing":
        del rows[0]["Off_target_expression_details"]
    elif change == "multiple":
        details.append(dict(details[0]))
    elif change == "no_id":
        for row in rows[:2]:
            row["Off_target_expression_details"][0].pop("dataset_id")
    data, _, _ = export(tmp_path, rows)
    for index, item in enumerate(data["records"]):
        text = item["recommendation_review"]["report_comparison"]
        assert ("Expression-weighted score" in text) == (change == "different_hits")
        assert "Weighted match score" in text
        if change == "different_hits":
            facts = sources(tmp_path, data)[index]["own"]
            assert facts[f"/rows/{index}/Off_target_expression_details/0/dataset_id"] == "d1"
