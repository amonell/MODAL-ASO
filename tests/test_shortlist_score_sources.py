"""A match-weighted number cannot replace missing RNA expression evidence."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_facts as facts, shortlist_paging as pages, shortlist_review as review
from aso_agents.report_values import field_label
from aso_agents.reporting_contracts import report_field_definitions
from test_shortlist_review import model, pool, run

COUNT = "source_annotations/Off_target_weighted_risk_score"
EXPRESSION = "candidate_assessment/off_target/expression_weighted_risk"
RAW = "source_annotations/Off_target_expression_weighted_risk"


def record(*contexts, owner="first"):
    return {
        "id": owner,
        "row_indices": list(range(len(contexts))),
        "facts": {f"/contexts/{i}/{path}": v for i, row in enumerate(contexts) for path, v in row.items()},
    }


def test_match_score_is_separate_from_an_expression_score_in_the_report_and_output_guide():
    assert "reporting_contracts.py" in review._IMPLEMENTATION_FINGERPRINT
    for spelling in ("Off_target_weighted_risk_score", "off_target_weighted_risk_score"):
        assert field_label(spelling) == "Weighted off-target match score"
    assert field_label("Off_target_expression_weighted_risk") == "Expression-weighted off-target score"
    rule = report_field_definitions()["Weighted off-target scores"]
    assert "Off_target_weighted_risk_score" in rule and "Off_target_expression_weighted_risk" in rule
    assert "match counts" in rule and "RNA expression" in rule


def test_only_use_the_saved_row_and_preserve_zero_without_filling_gaps():
    first = record({COUNT: 35, EXPRESSION: None}, {COUNT: 0, RAW: "1.75", EXPRESSION: 1.75})
    second = record({"off_target_weighted_risk_score": "5", EXPRESSION: 0}, owner="second")
    before = deepcopy([first, second])
    guide = facts.weighted_score_context([first, second])
    assert guide == {"weighted_score_context": {
        "first": [
            dict(context=0, weighted_match_score=35, expression_weighted_score=None),
            dict(context=1, weighted_match_score=0, expression_weighted_score=1.75),
        ],
        "second": [dict(context=0, weighted_match_score=5, expression_weighted_score=0)],
    }}
    assert before == [first, second]
    for role in ("explain", "audit", "evidence_audit", "repair"):
        cue = review._request_instructions(role, guide)
        assert report_field_definitions()["Weighted off-target scores"] in cue
        assert "weighted_score_context" in cue
        assert "weighted_score_context" not in review._request_instructions(role, {})
    assert "weighted_score_context" in review._request_instructions("repair", {**guide, "repair_mode": "wording"})
    assert "weighted_score_context" not in review._request_instructions("repair", {**guide, "repair_mode": "citations"})


@pytest.mark.parametrize("val", [False, -2, float("inf"), float("nan"), "unknown", "", {}, [1]])
@pytest.mark.parametrize("key", [COUNT, RAW])
def test_malformed_or_negative_values_never_become_numbers(key, val):
    entry = record({COUNT: 12, EXPRESSION: 0, key: val})
    context = facts.weighted_score_context([entry])["weighted_score_context"]["first"][0]
    assert context["weighted_match_score" if key == COUNT else "expression_weighted_score"] == "unresolved"
    assert context["expression_weighted_score" if key == COUNT else "weighted_match_score"] == (0 if key == COUNT else 12)


def test_conflicting_aliases_are_visible_and_empty_rows_supply_no_scores():
    first = record({COUNT: 10, "off_target_weighted_risk_score": 20, EXPRESSION: 0, RAW: 1})
    assert facts.weighted_score_context([first])["weighted_score_context"]["first"] == [
        dict(context=0, weighted_match_score="unresolved", expression_weighted_score="unresolved")]
    assert not facts.weighted_score_context([record({COUNT: None, EXPRESSION: None}, {})])
    assert not facts.weighted_score_context([record({"off_target_expression_sum": 85})])


def test_page_review_keeps_all_raw_evidence_and_the_scope_of_each_score():
    entry = record({COUNT: 27, EXPRESSION: None})
    draft = dict(summary="Summary.", size_reason="Count.", recommendations=[dict(candidate_id="first")])
    requests = list(pages.source_audit_requests(entry, {}, draft))
    assert requests
    for request in requests:
        assert request["weighted_score_context"] == facts.weighted_score_context([entry])["weighted_score_context"]
        assert request["record_count"] == len(request["records"])
        assert all("weighted_score_context" not in item for item in request["records"])


def test_new_context_only_goes_to_report_writing_and_checking(tmp_path, monkeypatch):
    rows = pool(1)
    rows[0]["source_annotations"] = {"Off_target_weighted_risk_score": 17}
    rows[0]["candidate_assessment"]["off_target"]["expression_weighted_risk"] = None
    before = deepcopy(rows)
    calls = []

    def capture(role, payload, schema):
        calls.append((role, deepcopy(payload)))
        return model(role, payload, schema)

    monkeypatch.setattr(review, "_model_call", capture)
    selected, _, result = run(rows, tmp_path, {"candidate_limit": 1})
    assert rows == before
    assert result["status"] == "completed" and len(selected) == 1
    assert [role for role, p in calls if p.get("weighted_score_context")] == ["explain", "audit"]
    for role, payload in calls:
        if role in ("explain", "audit"):
            assert payload["weighted_score_context"] == {payload["selected_ids"][0]: [
                dict(context=0, weighted_match_score=17, expression_weighted_score=None)]}
