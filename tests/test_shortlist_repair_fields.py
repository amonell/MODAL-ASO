"""A flagged sentence must reach the next audit even if the checklist disagrees."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_review as review
from test_shortlist_review import model, pool, run


def test_scope_keeps_legacy_objections_and_orders_only_editable_fields():
    from aso_agents.shortlist_facts import repair_scope

    issues = [
        {"candidate_id": "c", "problem": "A legacy finding without a field."},
        {"candidate_id": "a", "field": "panel_role"},
        {"candidate_id": "a", "field": "why_chosen"},
        {"candidate_id": "a", "field": "why_chosen"},
        {"candidate_id": "b", "field": "summary"},
        {"candidate_id": "panel", "field": "tradeoff"},
    ]
    fields = [
        {"candidate_id": "a", "field": "tradeoff", "supported": True},
        {"candidate_id": "b", "field": "tradeoff", "supported": False},
        {"candidate_id": "panel", "field": "size_reason", "supported": False},
    ]
    expected = {"a": ["why_chosen", "panel_role"], "b": ["tradeoff"],
                "c": ["why_chosen", "tradeoff", "panel_role"], "panel": ["size_reason"]}
    assert repair_scope(issues, fields) == expected
    assert list(repair_scope(issues[::-1], fields[::-1]).items()) == list(expected.items())


@pytest.mark.parametrize("owner", ["candidate", "panel"])
@pytest.mark.parametrize("checklist_disagrees", [True, False])
def test_route_every_named_objection_and_preserve_unrelated_text(tmp_path, monkeypatch,
                                                               owner, checklist_disagrees):
    calls, drafts, scopes = [], [], []
    is_panel = owner == "panel"
    changed = "size_reason" if is_panel else "tradeoff"
    also = "summary" if is_panel else "why_chosen"

    def edit(kind, payload, schema):
        calls.append(kind)
        result, metadata = model(kind, payload, schema)
        if kind == "audit":
            drafts.append(deepcopy(payload["draft"]))
            if len(drafts) == 1:
                key = "panel" if is_panel else payload["selected_ids"][0]
                row = next(r for r in result["field_reviews"]
                           if r["candidate_id"] == key and r["field"] == changed)
                row.update(supported=False, evidence_statement="Describe the limitation.")
                result["issues"].append({"candidate_id": key, "problem": "Describe the limitation.",
                                         "field": changed})
                if checklist_disagrees:
                    result["issues"].append({"candidate_id": key, "problem": "Name the scope.",
                                             "field": also})
        elif kind == "repair":
            scopes.append(deepcopy(payload["repair_fields"]))
            if is_panel:
                result.update(summary="Two sites remain under review.",
                              size_reason="Available evidence limits the scope.")
            else:
                result["recommendations"][0].update(
                    why_chosen="This location falls within the requested region.",
                    tradeoff="The available evidence has limited scope.",
                    panel_role="An unrequested change to an accepted sentence.")
        return result, metadata

    monkeypatch.setattr(review, "_model_call", edit)
    _, _, receipt = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed"
    key = "panel" if is_panel else receipt["selected_ids"][0]
    assert len(scopes) == 1 and set(scopes[0]) == {key}
    assert set(scopes[0][key]) == ({also, changed} if checklist_disagrees else {changed})
    assert calls[-2:] == ["repair", "audit"]
    before, after = drafts
    if is_panel:
        assert before["recommendations"] == after["recommendations"]
    else:
        assert before["recommendations"][1:] == after["recommendations"][1:]
        before, after = (d["recommendations"][0] for d in drafts)
        assert before["panel_role"] == after["panel_role"]
    assert before[changed] != after[changed]
    assert (before[also] != after[also]) == checklist_disagrees


def test_named_issue_alone_cannot_rewrite_approved_fields(tmp_path, monkeypatch):
    """A finding may come from another part of the independent review."""
    monkeypatch.setattr(review, "AUDIT_BATCH_MOLECULES", 1)
    repairs, scoped = [], []

    def edit(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == "audit":
            key = payload["draft"]["recommendations"][0]["candidate_id"]
            if key not in payload["selected_ids"] and not repairs:
                result["issues"] = [{"candidate_id": key, "field": "tradeoff",
                                     "problem": "Explain the missing evidence."}]
            if key in payload["selected_ids"]:
                scoped.append(deepcopy(payload["draft"]["recommendations"][0]))
        elif kind == "repair":
            repairs.append(payload["repair_fields"])
            result["recommendations"][0].update(
                why_chosen="Unexpected rewrite of the selection rationale.",
                tradeoff="The measurement is unavailable.",
                panel_role="Unexpected rewrite of the panel role.")
        return result, metadata

    monkeypatch.setattr(review, "_model_call", edit)
    _, _, receipt = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed"
    assert repairs == [{receipt["selected_ids"][0]: ["tradeoff"]}]
    assert len(scoped) == 2
    assert scoped[1] == {**scoped[0], "tradeoff": "The measurement is unavailable."}


def test_open_objection_still_blocks_approval(tmp_path, monkeypatch):
    """Applying the proposed change does not make an unresolved objection go away."""
    monkeypatch.setattr(review, "EDITORIAL_ROUNDS", 2)
    audits = []

    def edit(kind, payload, schema):
        result, meta = model(kind, payload, schema)
        if kind == "audit":
            audits.append(deepcopy(payload["draft"]))
            result["issues"] = [{"candidate_id": "panel", "field": "summary",
                                 "problem": "Still missing the limitation."}]
        if kind == "repair":
            result["summary"] = "The revised text is still incomplete."
        return result, meta

    monkeypatch.setattr(review, "_model_call", edit)
    _, _, receipt = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "unavailable"
    assert receipt["failure_code"] == "explanation_evidence_review_incomplete"
    assert len(audits) == 2 and audits[0]["summary"] != audits[1]["summary"]
