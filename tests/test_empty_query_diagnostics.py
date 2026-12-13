"""Empty results explain the same predicate and binding rules used by the query."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_query
from aso_agents.shortlist_query import CandidateIndex, attribute_id
from test_shortlist_query import index, predicate, query
from test_shortlist_review import pool


def test_multiple_conditions_name_filter_and_sort_fields():
    rows = pool(2)
    for i, row in enumerate(rows):
        row["measurement"] = {"conditions": {"units": str(i)}, "first": 0, "second": 3}
    data = index(rows)
    spec = predicate(data, "/first", 1)
    order = {"field_id": predicate(data, "/second", 1)["field_id"], "scope_ids": [],
             "direction": "ascending", "aggregation": "min"}
    with pytest.raises(ValueError) as failure:
        query(data, [spec], order_by=[order])
    assert all(k in str(failure.value) for k in (spec["field_id"], order["field_id"], "survey_candidates"))
    assert not data.operations


def test_field_errors_identify_a_bad_id_or_category_without_echoing_free_text():
    rows = pool(2)
    rows[0]["category"] = "observed"
    rows[1]["category"] = "pending"
    data = index(rows)
    category = predicate(data, "/category", 1, aggregation="min")
    with pytest.raises(ValueError, match=category["field_id"]):
        query(data, [category])
    missing = attribute_id("/contexts/[]/absent")
    with pytest.raises(ValueError, match=missing):
        data.survey([category["field_id"], missing])
    with pytest.raises(ValueError) as exc:
        data.survey(["untrusted-content"])
    assert "untrusted-content" not in str(exc.value)
    assert not data.operations


def test_presence_does_not_require_a_complete_numeric_minimum():
    rows = pool(3)
    rows[0]["measurements"] = [{"reading": 0}, {"reading": None}]
    rows[1]["measurements"] = [{"reading": None}]
    rows[2]["measurements"] = [{"reading": 0}]
    data = index(rows)
    check = predicate(data, "/reading", True, operator="exists")
    assert query(data, [check])["matched_count"] == 2
    assert query(data, [dict(check, aggregation="all")])["matched_count"] == 1
    assert query(data, [dict(check, aggregation="all", value=False)])["matched_count"] == 1
    minimum = query(data, [predicate(data, "/reading", 0, aggregation="min")])
    assert minimum["matched_count"] == 1 and minimum["unknown_count"] == 2


def test_different_records_and_absent_values_remain_distinct():
    rows = pool(2)
    rows[0]["measurements"] = [{"first": 1, "second": 0}, {"first": 0, "second": 1}]
    rows[1]["measurements"] = [{"first": 0, "second": None}]
    data = index(rows)
    predicates = [predicate(data, "/first", 1), predicate(data, "/second", 1)]
    answer = query(data, predicates)
    assert answer["matched_count"] == 0 and answer["unknown_count"] == 1
    diagnostics = answer["empty_result"]
    assert not diagnostics["input_empty"]
    assert diagnostics["matched_every_predicate_separately"] == 1
    assert [(r["predicate_index"], r["matched_alone"], r["unknown_count"])
            for r in diagnostics["predicate_counts"]] == [(0, 1, 0), (1, 1, 1)]
    assert data.sets[answer["set_id"]] == frozenset()
    again = data.filter([answer["set_id"]], "union", [], "all", "any", "Recheck the same set.")
    assert again["empty_result"] == {"input_empty": True} and again["input_count"] == 0
    assert len(data.sets["all"]) == 2
    assert "empty_result" not in query(data, [predicates[0]], offset=1)


def test_per_predicate_counts_obey_context_policy_without_double_counting():
    samples = {}
    for key, readings in {"first": [0, 1], "second": [None, 1], "third": [1, 1]}.items():
        facts = {}
        for i, value in enumerate(readings):
            facts[f"/contexts/{i}/candidate_assessment/selection_eligible"] = True
            facts[f"/contexts/{i}/reading"] = value
        samples[key] = {"eligible": True, "facts": facts, "overview": [{"context": 0}, {"context": 1}]}
    data = CandidateIndex(samples)
    for policy in ("any", "all"):
        for missing in ("include", "exclude", "only"):
            filters = [predicate(data, "/reading", 1, missing=missing), predicate(data, "/reading", 2)]
            def request(rules):
                return data.filter(["all"], "union", rules, "all", policy, "Check repeated readings.")
            answer = request(filters)
            assert answer["matched_count"] == 0
            checks = answer["empty_result"]["predicate_counts"]
            assert len(checks) == 2
            for i, check in enumerate(checks):
                alone = request([filters[i]])
                assert check["field_id"] == attribute_id("/contexts/[]/reading")
                assert check["matched_alone"] == alone["matched_count"]
                assert check["unknown_count"] == alone["unknown_count"]


def test_optional_diagnostics_cannot_invalidate_a_full_response_page(monkeypatch):
    data = index(pool(3))
    check = predicate(data, "/length", 100000)
    result = query(data, [check])
    baseline = deepcopy(result)
    baseline.pop("empty_result")
    size = len(json.dumps(baseline, ensure_ascii=False, separators=(",", ":")))
    monkeypatch.setattr(shortlist_query, "MAX_RESULT_CHARACTERS", size)
    assert query(data, [check]) == baseline
    assert data.ordered_sets[baseline["set_id"]] == ()
    assert len(data.operations) == 1
