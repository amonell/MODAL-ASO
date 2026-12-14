"""A panel count and a measurement for a single member have different scopes."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_paging as pages, shortlist_review as review
from aso_agents.shortlist_evidence import digest


def sample():
    item = {"id": "second", "facts": {"/contexts/0/log": "long " * 60_000}}
    draft = {"summary": "A two-entry panel.", "size_reason": "Two selected after group limits.",
             "recommendations": [{"candidate_id": "second", "why_chosen": "Example."}]}
    scope = {"panel_numbers": {"first": 1, "second": 2},
             "explanation_scope": {"panel_count": 2, "draft_ids": ["second"],
                                   "batch_count": 2, "batch_number": 2}}
    contract = {
        "selection_scope": "per_site", "eligible_count": 12, "selected_count": 2,
        "unselected_count": 10, "candidate_limit": None, "group_count": 2,
        "groups": [
            {"group_label": "A", "candidate_limit": 3, "eligible_count": 10,
             "selected_count": 2, "shortfall_count": 1},
            {"group_label": "B", "candidate_limit": 2, "eligible_count": 0,
             "selected_count": 0, "shortfall_count": 2}],
        "global_selection": {"selection_scope": "global", "candidate_limit": 2,
                             "eligible_count": 3, "selected_count": 2}}
    return item, draft, scope, contract


@pytest.mark.parametrize("grouped", [False, True])
def test_pages_retain_the_writers_count_scopes_and_original_records(grouped):
    entry, draft, scope, contract = sample()
    if not grouped:
        contract = contract["global_selection"]
    # Unverified data in the goal must not override the supplied totals.
    goal = {"selection_contract_result": {"eligible_count": 999}}
    before = deepcopy((entry, draft, scope, contract, goal))
    original = list(pages.source_audit_requests(entry, goal, draft, **scope))
    updated = list(pages.source_audit_requests(entry, goal, draft, **scope,
                                               selection_contract_result=contract))
    assert len(updated) == len(original) > 1
    for page, previous in zip(updated, original):
        assert page == {**previous, "selection_contract_result": contract}
        assert digest(page) != digest(previous)
        rule = review._request_instructions("evidence_audit", page)
        assert "global_selection" in rule and "selection_contract_result" in rule
        assert "global_selection" not in review._request_instructions("evidence_audit", previous)
    assert (entry, draft, scope, contract, goal) == before
    changed = {**contract, "eligible_count": contract["eligible_count"] + 1}
    next_page = next(pages.source_audit_requests(entry, goal, draft, **scope,
                                                 selection_contract_result=changed))
    assert digest(next_page) != digest(updated[0])


@pytest.mark.parametrize("empty", [None, {}])
def test_missing_selection_never_invents_a_count(empty):
    entry, draft, scope, _ = sample()
    page = next(pages.source_audit_requests(entry, {}, draft, **scope, selection_contract_result=empty))
    assert "selection_contract_result" not in page


def test_worker_checks_all_records_and_requires_real_on_page_citations(monkeypatch, tmp_path):
    entry, draft, scope, contract = sample()
    original = list(pages.source_audit_requests(entry, {}, draft, **scope))
    entry["evidence_review"] = {"source_pages_reviewed": len(original)}
    seen = set()

    def capture(kind, payload, schema, check, *args):
        assert kind == "evidence_audit" and payload["selection_contract_result"] == contract
        page = payload["page"]
        seen.add(page)
        assert payload["records"] == original[page - 1]["records"]
        n = len(payload["records"])
        assert n == payload["record_count"]
        result = {"reviewed_count": n, "issues": []}
        assert not check(result)
        assert check({**result, "reviewed_count": n + 1})
        assert check({**result, "issues": [{"record_ids": ["selection_contract_result"]}]})
        return result

    monkeypatch.setattr(review, "_call", capture)
    fields, sources = review._audit_draft(["fields"], lambda _, part: part, [entry], {}, draft,
                                         tmp_path, {}, **scope, selection_contract_result=contract)
    assert fields == ["fields"] and len(seen) == len(original) > 1
    assert sources[0][2]["source_pages_checked"] == len(original) and not sources[0][1]
