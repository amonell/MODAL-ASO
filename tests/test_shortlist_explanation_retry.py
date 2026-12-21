"""A sparse field should cost one corrected entry, with a full independent audit."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review
from test_shortlist_review import model, pool, run


@pytest.mark.parametrize("field", ["evidence_paths", "comparison_evidence"])
def test_correct_missing_value_only_on_affected_draft_and_audit_every_member(tmp_path, monkeypatch, field):
    rows = pool(4)
    for row in rows:
        row["optional_score"] = None
    rows[0]["optional_score"] = 0
    drafts, audits, proposed = [], [], []

    def answer(kind, payload, schema):
        reply, usage = model(kind, payload, schema)
        if kind == "explain":
            drafts.append(deepcopy(payload))
            if len(drafts) == 1:
                owner = reply["recommendations"][1]
                cell = next(handle for f in payload["evidence"]["facts"]
                            for handle, path in f["paths"].items() if path.endswith("/optional_score"))
                if field == "evidence_paths":
                    owner[field].append(cell)
                else:
                    owner[field].append({"candidate_id": payload["selected_ids"][0], "path": cell})
                proposed.append(deepcopy(reply))
            else:
                assert schema == review.PATCH_SCHEMA
                assert payload["output_schema"] == schema
                assert payload["previous_response"] == proposed[0]
                assert payload["evidence"] == drafts[0]["evidence"]
                assert payload["selected_ids"] == drafts[0]["selected_ids"]
                assert payload["explanation_scope"] == drafts[0]["explanation_scope"]
                assert "repair_candidate_ids" in review._request_instructions(kind, payload)
                assert "Explain each selected molecule in selected_ids" not in review._request_instructions(kind, payload)
                reply["summary"] = reply["size_reason"] = None
                reply["recommendations"] = [dict(reply["recommendations"][1], tradeoff="The score is unavailable.")]
        if kind == "audit":
            audits.append(deepcopy(payload["draft"]))
        return reply, usage

    monkeypatch.setattr(review, "_model_call", answer)
    _, _, result = run(rows, tmp_path, {"candidate_limit": 3})
    assert result["status"] == "completed"
    assert len(drafts) == 2 and len(audits) == 1
    owner = proposed[0]["recommendations"][1]["candidate_id"]
    assert drafts[1]["repair_candidate_ids"] == [owner]
    for i in (0, 2):
        assert audits[0]["recommendations"][i] == proposed[0]["recommendations"][i]
    assert audits[0]["summary"] == proposed[0]["summary"]
    assert audits[0]["recommendations"][1]["tradeoff"] == "The score is unavailable."
    assert len(audits[0]["recommendations"]) == 3
    files = (tmp_path / "recommendation_review/components").glob("*.json")
    entry, = [x for p in files if (x := json.loads(p.read_bytes()))["kind"] == "explain"]
    first, fixed = entry["attempts"]
    assert first["response"] == proposed[0] and "unavailable" in first["validation_errors"][0]
    assert fixed["repair_candidate_ids"] == [owner] and fixed["validation_errors"] == []
    assert len(fixed["candidate_revision"]["recommendations"]) == 1
    assert entry["response"] == fixed["response"] and len(entry["response"]["recommendations"]) == 3
    assert run(rows, tmp_path, {"candidate_limit": 3})[2]["status"] == "completed"
    assert len(drafts) == 2 and len(audits) == 1


@pytest.mark.parametrize("violation", ["wrong_member", "duplicate", "summary", "missing", "invalid_source"])
def test_narrow_edit_never_authorizes_an_invalid_draft(tmp_path, monkeypatch, violation):
    rows = pool(3)
    for row in rows:
        row["optional_score"] = None
    calls, edits = [], []

    def answer(kind, payload, schema):
        reply, usage = model(kind, payload, schema)
        calls.append(kind)
        if kind == "explain":
            owner = reply["recommendations"][0]
            edits.append(payload.get("repair_candidate_ids"))
            if "repair_candidate_ids" not in payload:
                owner["evidence_paths"].append("/contexts/0/optional_score")
            else:
                reply["summary"] = reply["size_reason"] = None
                if violation == "invalid_source":
                    owner["evidence_paths"] = ["/contexts/0/optional_score"]
                if violation == "summary":
                    reply["summary"] = "Unrequested new wording."
                reply["recommendations"] = {"wrong_member": reply["recommendations"][1:2],
                    "duplicate": [owner, owner], "missing": []}.get(violation, [owner])
        return reply, usage

    monkeypatch.setattr(review, "_model_call", answer)
    _, _, result = run(rows, tmp_path, {"candidate_limit": 3})
    assert result["status"] == "unavailable" and "audit" not in calls
    assert calls.count("explain") == review.ATTEMPTS
    assert edits[0] is None and edits[1] and edits[1:] == [edits[1]] * (review.ATTEMPTS - 1)


def test_malformed_partial_edit_stays_scoped_and_can_recover(tmp_path, monkeypatch):
    rows = pool(3)
    for row in rows:
        row["optional_score"] = None
    drafts, audited = [], []

    def answer(kind, payload, schema):
        reply, usage = model(kind, payload, schema)
        if kind == "explain":
            drafts.append(deepcopy(payload))
            owner = reply["recommendations"][1]
            if len(drafts) == 1:
                owner["evidence_paths"].append("/contexts/0/optional_score")
            elif len(drafts) == 2:
                reply = {}
            else:
                reply["summary"] = reply["size_reason"] = None
                reply["recommendations"] = [owner]
        if kind == "audit":
            audited.append(deepcopy(payload["draft"]))
        return reply, usage

    monkeypatch.setattr(review, "_model_call", answer)
    _, _, result = run(rows, tmp_path, {"candidate_limit": 3})
    assert result["status"] == "completed"
    assert len(drafts) == 3 and drafts[2]["repair_candidate_ids"] == drafts[1]["repair_candidate_ids"]
    assert drafts[2]["previous_response"] == drafts[1]["previous_response"]
    assert set(drafts[1]["corrections_needed"]) < set(drafts[2]["corrections_needed"])
    assert len(audited) == 1 and len(audited[0]["recommendations"]) == 3


@pytest.mark.parametrize("fault", ["mixed", "unknown", "panel", "all", "duplicate", "wrong_field",
                                   "invalid_id", "long_index"])
def test_only_unavailable_citations_with_exact_known_membership_qualify(fault):
    from aso_agents.shortlist_citation_repair import focus_explanation
    row = {"candidate_id": "a", "evidence_paths": ["f_1"]}
    entries = [row, dict(row, candidate_id="b")]
    msg = "a/evidence_paths/0: Cell f_1 is unavailable for a. Omit this reference."
    other = "b/evidence_paths/0: Cell f_1 is unavailable for b. Omit this reference."
    errors = [msg]
    if fault == "mixed":
        errors.append("a/why_chosen: Correct the display.")
    elif fault == "unknown":
        errors = ["a/evidence_paths/0: Use an exact supplied path."]
    elif fault == "all":
        errors.append(other)
    elif fault == "panel":
        errors = [msg.replace("a/", "panel/")]
    elif fault == "duplicate":
        entries.append(row)
    elif fault == "wrong_field":
        errors = [msg.replace("paths/0", "paths/1")]
    original = {"selected_ids": ["a", "b"], "previous_response": {"recommendations": entries},
                "corrections_needed": errors}
    if fault == "invalid_id":
        original["selected_ids"][1] = {}
    if fault == "long_index":
        errors[:] = [msg.replace("paths/0", "paths/" + "9" * 5000)]
    assert focus_explanation(original) is None
