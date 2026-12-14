"""A failed object-level citation can be corrected without rewriting accepted text."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review
from aso_agents.shortlist_facts import focus_repair, resolve_citations
from test_shortlist_review import model, pool, run


@pytest.mark.parametrize(
    "reply",
    [
        None,
        "text",
        [],
        {"recommendations": [None]},
        {"recommendations": [{"candidate_id": "left", "evidence_paths": 42}]},
    ],
)
def test_invalid_replies_fall_back_to_the_normal_schema_retry(reply):
    _, payload, check, _ = example()
    assert (
        focus_repair(
            {
                **payload,
                "previous_response": reply,
                "corrections_needed": ["left/evidence_paths/0: unresolved"],
            }
        )
        is None
    )
    assert (
        check.retry({**payload, "previous_response": reply, "corrections_needed": ["schema invalid"]})
        is None
    )
    assert (
        check.retry(
            {
                **payload,
                "previous_response": reply,
                "corrections_needed": ["left/evidence_paths/0: unresolved"],
            }
        )
        is None
    )


GROUP = "/contexts/0/observations"
FIRST = GROUP + "/first"
SECOND = GROUP + "/second"
ELSEWHERE = "/contexts/1/observations/first"


def example():
    catalog = {
        name: {
            "facts": {
                FIRST: 0.0,
                SECOND: score,
                GROUP + "/missing": None,
                ELSEWHERE: 88,
                GROUP + "_alias/second": 1000,
            }
        }
        for name, score in [("left", 9), ("right", 71)]
    }
    proposal = {
        "summary": None,
        "size_reason": None,
        "recommendations": [
            {
                "candidate_id": "left",
                "why_chosen": "The first value was zero.",
                "tradeoff": "The comparison had a second value of 71.",
                "panel_role": "One choice.",
                "evidence_paths": [GROUP],
                "comparison_evidence": [{"candidate_id": "right", "path": GROUP}],
            },
            {
                "candidate_id": "right",
                "why_chosen": "Second choice.",
                "tradeoff": "No observations in cells.",
                "panel_role": "A comparison.",
                "evidence_paths": [SECOND],
                "comparison_evidence": [],
            },
        ],
    }
    payload = {
        "repair_mode": "evidence",
        "repair_candidate_ids": ["left", "right"],
        "repair_fields": {"left": ["tradeoff"], "right": ["tradeoff"]},
        "previous_draft": deepcopy(proposal),
        "evidence": {"ids": ["left", "right"], "facts": [{"large_unrelated_field": "omitted" * 1200}]},
    }

    def validate(value):
        return [
            err
            for row in value["recommendations"]
            for err in resolve_citations(deepcopy(row), catalog, lambda p: p, {})
        ]

    from aso_agents.shortlist_citation_repair import SourceCheck

    return proposal, payload, SourceCheck(validate, catalog, lambda path: path, {}), catalog


def test_only_the_two_bad_references_change_and_all_checks_run(tmp_path, monkeypatch):
    proposal, payload, check, _ = example()
    calls = []

    def model(kind, request, schema):
        calls.append(request)
        if len(calls) == 1:
            return deepcopy(proposal), [{"id": "original"}]
        assert kind == "repair" and request["repair_mode"] == "citations"
        assert "large_unrelated_field" not in json.dumps(request)
        assert "no" in review._request_instructions(kind, request).lower()
        values = {}
        for name, task in request["citations"].items():
            field = task["field"]
            assert field in ("evidence_paths", "comparison_evidence")
            other = field == "comparison_evidence"
            assert task["source_candidate_id"] == ("right" if other else "left")
            assert task["displayed_candidate_id"] == "left"
            options = task["options"]
            assert {v["value"] for v in options.values()} == {0.0, 71 if other else 9}
            (sel,) = [k for k, v in options.items() if v["path"] == (SECOND if other else FIRST)]
            assert sel in schema["properties"][name]["enum"]
            values[name] = sel
        return values, [{"id": "correction"}]

    monkeypatch.setattr(review, "_model_call", model)
    actual = review._call("repair", payload, review.PATCH_SCHEMA, check, tmp_path, {})
    assert len(calls) == 2
    expected = deepcopy(proposal)
    expected["recommendations"][0]["evidence_paths"][0] = FIRST
    expected["recommendations"][0]["comparison_evidence"][0]["path"] = SECOND
    assert expected == actual and check(actual) == []
    (saved,) = (tmp_path / "recommendation_review/components").glob("*.json")
    receipt = json.loads(saved.read_text())
    assert receipt["attempts"][0]["response"] == proposal and receipt["status"] == "accepted"
    assert receipt["attempts"][1]["revision"] == "citations"
    assert receipt["attempts"][1]["citation_request"]["citations"] == calls[1]["citations"]
    assert review._call("repair", payload, review.PATCH_SCHEMA, check, tmp_path, {}) == actual
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["decline", "wrong key", "invalid id", "cross candidate", "extra"])
def test_no_automatic_approval_or_rewrite_when_a_reference_is_uncertain(tmp_path, monkeypatch, fault):
    proposal, payload, check, _ = example()
    calls = []

    def model(kind, request, schema):
        calls.append(request)
        if len(calls) == 1:
            return deepcopy(proposal), []
        if len(calls) == 2:
            slots = request["citations"]
            left, right = slots.keys()
            picked = {key: next(iter(v["options"])) for key, v in slots.items()}
            if fault == "decline":
                picked[left] = "revise_text"
            if fault == "wrong key":
                picked.pop(right)
            if fault == "extra":
                picked["summary"] = "forged"
            if fault == "invalid id":
                picked[left] = GROUP
            if fault == "cross candidate":
                picked[left] = picked[right]
            return picked, []
        assert request["repair_mode"] == "evidence"
        raise review.ProviderInterruption("provider_unavailable", "test only")

    monkeypatch.setattr(review, "_model_call", model)
    with pytest.raises(review.ProviderInterruption):
        review._call("repair", payload, review.PATCH_SCHEMA, check, tmp_path, {})
    (saved,) = (tmp_path / "recommendation_review/components").glob("*.json")
    receipt = json.loads(saved.read_text())
    assert receipt["status"] == "incomplete" and "response" not in receipt
    assert receipt["attempts"][0]["response"] == proposal


@pytest.mark.parametrize(
    "scope", ["missing", "partial", "wording", "different_candidate", "unsupported", "mixed", "weak"]
)
def test_narrow_retry_requires_listed_facts_and_only_group_errors(scope):
    proposal, payload, check, catalog = example()
    row = proposal["recommendations"][0]
    if scope == "missing":
        row["evidence_paths"] = ["/contexts/0/missing"]
    if scope == "partial":
        row["evidence_paths"] = ["/contexts/0/observ"]
    if scope == "wording":
        payload["repair_mode"] = "wording"
    if scope == "different_candidate":
        row["comparison_evidence"][0]["candidate_id"] = "unknown"
    if scope == "unsupported":
        catalog["left"]["facts"] = {GROUP + "/missing": None}
    if scope == "weak":
        row["evidence_paths"] = ["/contexts/0/selected_transcript_context"]
        catalog["left"]["facts"] = {"/contexts/0/selected_transcript_context/product": "not verified"}
    errors = check(proposal)
    if scope == "mixed":
        errors.append("left/tradeoff: check text")
    assert check.retry({**payload, "previous_response": proposal, "corrections_needed": errors}) is None


def test_no_narrow_request_if_offering_every_leaf_costs_more_than_full_retry():
    proposal, payload, check, catalog = example()
    catalog["left"]["facts"].update({GROUP + f"/extra_{i}": i for i in range(300)})
    errors = check(proposal)
    assert (
        errors
        and check.retry({**payload, "previous_response": proposal, "corrections_needed": errors}) is None
    )


def test_failed_citation_reply_leaves_a_receipt_and_no_unearned_approval(tmp_path, monkeypatch):
    proposal, payload, check, _ = example()
    calls = []

    def respond(kind, request, schema):
        calls.append(request)
        if len(calls) == 1:
            return deepcopy(proposal), []
        if len(calls) == 2:
            raise review.ReviewTokenLimit("sensitive text")
        raise review.ProviderInterruption("provider_unavailable", "test only")

    monkeypatch.setattr(review, "_model_call", respond)
    with pytest.raises(review.ProviderInterruption):
        review._call("repair", payload, review.PATCH_SCHEMA, check, tmp_path, {})
    (saved,) = (tmp_path / "recommendation_review/components").glob("*.json")
    receipt = json.loads(saved.read_text())
    assert receipt["status"] == "incomplete" and "response" not in receipt
    assert "sensitive text" not in saved.read_text()
    assert receipt["attempts"][1]["citation_request"] == calls[1]
    assert receipt["attempts"][1]["error_type"] == "ReviewTokenLimit"
    assert calls[2]["previous_response"] == proposal


@pytest.mark.parametrize("accept_source", [True, False])
def test_independent_review_still_checks_the_corrected_statement(tmp_path, monkeypatch, accept_source):
    audits, repairs = [], []
    group = "/contexts/0/candidate_assessment/off_target"
    replacement = "The off-target search covered up to two mismatches."

    def respond(kind, payload, schema):
        if kind == "repair":
            repairs.append(payload["repair_mode"])
            if payload["repair_mode"] == "citations":
                (slot,) = payload["citations"].values()
                reference = group + ("/mismatch_budget" if accept_source else "/unit")
                choice = next(
                    key for key, value in slot["options"].items() if value["path"] == reference
                )
                return {"citation_1": choice}, []
        result, metadata = model(kind, payload, schema)
        if kind == "audit":
            audits.append(deepcopy(payload["draft"]))
            if len(audits) == 1 or (not accept_source and len(audits) == 2):
                key = payload["selected_ids"][0]
                field = next(
                    r
                    for r in result["field_reviews"]
                    if r["candidate_id"] == key and r["field"] == "tradeoff"
                )
                issue = "Cite the declared mismatch budget for this candidate."
                field.update(supported=False, evidence_statement=issue)
                result["issues"] = [{"candidate_id": key, "field": "tradeoff", "problem": issue}]
        if kind == "repair":
            (row,) = result["recommendations"]
            row["tradeoff"] = replacement
            row["evidence_paths"] = [group if len(repairs) == 1 else group + "/mismatch_budget"]
        return result, metadata

    monkeypatch.setattr(review, "_model_call", respond)
    _, _, result = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert result["status"] == "completed"
    assert repairs == ["evidence", "citations"] + ([] if accept_source else ["evidence"])
    assert len(audits) == (2 if accept_source else 3)
    assert audits[-1]["recommendations"][1] == audits[0]["recommendations"][1]
    assert audits[1]["recommendations"][0]["tradeoff"] == replacement
    assert group + "/mismatch_budget" in audits[-1]["recommendations"][0]["evidence_paths"]
