"""A correct number in the audit still needs its comparison group in the export."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from aso_agents import shortlist_review as review
from aso_agents.candidate_assessment import write_assessment_artifacts
from aso_agents.report_recommendations import recommendations_html
from aso_agents.shortlist_evidence import evidence_catalog, molecule_id
from evals.panel_evidence import verified_sources
from test_report_recommendation_browser import recommendation_data
from test_shortlist_review import model, pool, run

METRIC = "/contexts/0/recorded_quantity"
SITE = "/contexts/0/selected_effect_evidence/0/prediction/directional_mean"


def test_all_cited_values_and_exact_scope_reach_the_report(tmp_path, monkeypatch):
    rows = pool(7)
    for r, n in zip(rows, [1, 7, 0, 4, 5, 2, 6], strict=True):
        r["recorded_quantity"] = n
    owner, alt = molecule_id(rows[-1]), molecule_id(rows[1])
    ids = [molecule_id(row) for row in rows]
    before = deepcopy(rows)
    roles = []

    def judge(kind, payload, schema):
        roles.append(kind)
        response, meta = model(kind, payload, schema)
        if kind == "explain":
            item = response["recommendations"][0]
            item["why_chosen"] = "It has the second highest recorded quantity in this comparison."
            item["evidence_paths"].append(METRIC)
            item["comparison_evidence"] = [dict(candidate_id=alt, path=METRIC)]
        elif kind == "audit":
            response["quantitative_comparisons"] = [dict(candidate_id=owner, field="why_chosen",
                path=METRIC, order="descending", claimed_rank=2, scope_ids=ids)]
        return response, meta

    monkeypatch.setattr(review, "_model_call", judge)
    chosen, _, receipt = run(rows, tmp_path, {"candidate_limit": 3})
    assert rows == before and roles == ["rank", "explain", "audit"]
    item = receipt["recommendations"][owner]
    assert len(item["comparison_evidence"]) == 6
    assert all(ref["candidate_id"] != owner for ref in item["comparison_evidence"])
    assert item["evidence_paths"].count(METRIC) == 1
    note, = item["rank_checks"]
    assert "ASO 1 ranked 2 of 7" in note and "highest first" in note
    assert "row 2 = 0" in note and "ASO 3 = 5" in note
    assert "zero-based" in note and "row 1 = 7" in note
    saved = deepcopy(receipt)
    paths = write_assessment_artifacts(rows, chosen, {}, tmp_path, review=receipt)
    assert receipt == saved
    payload = json.loads(Path(paths["recommended_shortlist_json"]).read_text())
    evidence = verified_sources(Path(paths["candidate_assessments_json"]), payload)
    assert len(evidence[0]["compared_by_member_sha256"]) == 6
    assert note in Path(paths["recommended_shortlist_md"]).read_text()
    data = recommendation_data(len(chosen))
    data["records"][0]["recommendation"] = payload["records"][0]["recommendation_review"]
    assert note in recommendations_html(data)
    forged = deepcopy(payload)
    forged["records"][0]["recommendation_review"]["comparison_evidence"][-1]["value"] = 5.5
    with pytest.raises(ValueError, match="disagrees"):
        verified_sources(Path(paths["candidate_assessments_json"]), forged)


def comparison(values, *, scope=(0, 1, 2), owner=0, subject=0, pointer=SITE, rank=1, order="descending"):
    rows = pool(len(values))
    for i, row in enumerate(rows):
        row["selected_effect_evidence"] = [{"label": f"donor@{i + 501}", "prediction": {
            "directional_mean": values[i], "values": [0, values[i]], "direction": "increase"}}]
    catalog = evidence_catalog(rows)
    ids = list(catalog)
    panel = {ids[0]: 1, ids[1]: 2}
    item = dict(candidate_id=ids[owner], evidence_paths=["/contexts/0/length"], comparison_evidence=[])
    if owner != subject:
        item["comparison_evidence"].append(dict(candidate_id=ids[subject], path=pointer.rsplit("/", 1)[0]
                                                if pointer.endswith("/1") else pointer))
    claim = dict(candidate_id=ids[owner], source_candidate_id=ids[subject], path=pointer, order=order,
                 claimed_rank=rank, scope_ids=[ids[i] for i in scope], field="tradeoff")
    before = deepcopy((catalog, item, claim))
    output = review.cited_recommendation(item, [claim], catalog, panel)
    assert before == (catalog, item, claim)
    return output, ids


def test_published_values_cover_exactly_the_reviewed_subset_and_include_site_labels():
    item, ids = comparison([3, 200, 1, 250], scope=(0, 2))
    note, = item["rank_checks"]
    assert "ASO 1 ranked 1 of 2" in note and "site" in note.lower()
    assert "donor" in note and "501" in note and "503" in note and "ASO 2" not in note
    assert all(ref["candidate_id"] == ids[2] for ref in item["comparison_evidence"])
    assert {ref["path"].split("/")[-1] for ref in item["comparison_evidence"]} >= {"label", "directional_mean"}
    assert "200" not in note and "250" not in note


def test_other_subject_magnitude_tie_and_array_index_use_signed_values():
    path = SITE.removesuffix("/directional_mean") + "/values/1"
    item, ids = comparison([0, -2, 2], subject=1, order="absolute_descending", pointer=path)
    note, = item["rank_checks"]
    assert "ASO 2 tied for rank 1 of 3" in note and "magnitude" in note and "-2" in note
    assert "ASO 1" in note and "0" in note
    records = item["comparison_evidence"]
    assert sum(r["candidate_id"] == ids[1] and r["path"].endswith("/values") for r in records) == 1
    assert not any(r["candidate_id"] == ids[1] and r["path"] == path for r in records)
    assert any(r["candidate_id"] == ids[2] and r["path"] == path and r["value"] == 2 for r in records)


@pytest.mark.parametrize("values", [[1, 2, 3], [3, 2, None], [3, 2, False]])
def test_export_cannot_confirm_incorrect_or_unmeasured_comparison(values):
    with pytest.raises(ValueError, match="rank|value"):
        comparison(values)


def test_derivations_do_not_create_paths_under_the_source_rows():
    item, _ = comparison([1, 2], scope=(0, 1), pointer="/panel_order", order="ascending")
    assert item["evidence_paths"] == ["/contexts/0/length"]
    assert item["comparison_evidence"] == [] and "rank_checks" not in item


@pytest.mark.parametrize("text", [
    "It has the second-highest mean of the seven evaluated candidates.",
    "The largest value among route-specific candidates was recorded here.",
    "This is the smallest drop among all screened ASOs.",
    "It has the second lowest estimate across all eligible molecules.",
    "It has the highest measurement of the 35 reviewed compounds.",
])
def test_superlatives_over_an_unspecified_subset_or_screen_need_a_scope(text):
    assert "comparison group" in review._prose_issue(text)


@pytest.mark.parametrize("text", [
    "The score is highest among the four selected ASOs.",
    "It has the highest mean among ASOs 1, 3 and 4.",
    "It has the highest mean among the alternatives listed here.",
    "There were seven evaluated candidates and four listed ASOs.",
    "The largest uncertainty is the effect on other transcripts.",
    "The highest value in the panel could not be compared with all screened ASOs.",
])
def test_leave_explicit_panel_scopes_and_non_rank_statements_intact(text):
    assert review._prose_issue(text) is None


def test_an_audit_without_a_claim_cannot_approve_an_explicit_numerical_superlative(tmp_path, monkeypatch):
    rows = pool(3)
    for row, value in zip(rows, [2, 3, 7], strict=True):
        row["recorded_quantity"] = value
    roles = []

    def judge(kind, payload, schema):
        roles.append(kind)
        response, meta = model(kind, payload, schema)
        if kind == "explain":
            item = response["recommendations"][0]
            item["why_chosen"] = "It has the highest score (7) among the three selected ASOs."
            item["evidence_paths"].append(METRIC)
        if kind == "audit" and roles.count("audit") == 2:
            response["quantitative_comparisons"] = [dict(candidate_id=payload["selected_ids"][0], field="why_chosen",
                path=METRIC, order="descending", claimed_rank=1, scope_ids=payload["selected_ids"])]
        return response, meta

    monkeypatch.setattr(review, "_model_call", judge)
    chosen, _, receipt = run(rows, tmp_path, {"candidate_limit": 3})
    assert roles == ["rank", "explain", "audit", "audit"] and len(chosen) == 3
    assert "ranked 1 of 3" in receipt["recommendations"][molecule_id(rows[-1])]["rank_checks"][0]


def test_rank_claim_cannot_use_a_subset_for_an_explicit_whole_panel_comparison(tmp_path, monkeypatch):
    rows = pool(4)
    for row, value in zip(rows, [2, 4, 5, 8], strict=True):
        row["recorded_quantity"] = value
    calls = []

    def judge(kind, payload, schema):
        calls.append(kind)
        result, meta = model(kind, payload, schema)
        if kind == "explain":
            first = result["recommendations"][0]
            first["why_chosen"] = "It has the highest score among all four selected ASOs."
            first["evidence_paths"].append(METRIC)
        if kind == "audit":
            group = payload["selected_ids"]
            result["quantitative_comparisons"] = [dict(candidate_id=group[0], field="why_chosen",
                path=METRIC, order="descending", claimed_rank=1,
                scope_ids=group[:2] if calls.count("audit") == 1 else group)]
        return result, meta

    monkeypatch.setattr(review, "_model_call", judge)
    _, _, receipt = run(rows, tmp_path, {"candidate_limit": 4})
    assert calls == ["rank", "explain", "audit", "audit"]
    assert "ranked 1 of 4" in receipt["recommendations"][molecule_id(rows[-1])]["rank_checks"][0]


def test_close_numbers_are_distinct_and_negative_zero_keeps_its_source():
    item, _ = comparison([0.10000011, 0.1000001, -0.0])
    assert "0.10000011" in item["rank_checks"][0] and "0.1000001," in item["rank_checks"][0]
    assert any(ref["value"] == 0 for ref in item["comparison_evidence"])


def test_nonnumeric_label_is_never_presented_as_verified_source_text():
    rows = pool(2)
    for row in rows:
        row["selected_effect_evidence"] = [{"label": "<script>bad()</script>", "prediction": {
            "directional_mean": 5, "direction": "increase"}}]
    catalog = evidence_catalog(rows)
    ids = list(catalog)
    claim = dict(candidate_id=ids[0], field="panel_role", path=SITE, scope_ids=ids,
                 order="descending", claimed_rank=1)
    item = dict(candidate_id=ids[0], evidence_paths=[], comparison_evidence=[])
    data = review.cited_recommendation(item, [claim], catalog, {ids[0]: 1})
    assert "<script>" not in data["rank_checks"][0]
    assert all(not ref["path"].endswith("/label") for ref in data["comparison_evidence"])
