"""Editorial corrections leave the citation ledger intact and still require review."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review
from aso_agents.shortlist_facts import wording_draft
from test_shortlist_review import model, pool, run


def test_text_edit_preserves_more_sources_than_one_reply_can_return():
    draft = {
        "summary": "One entry.", "size_reason": "One requested.",
        "recommendations": [{
            "candidate_id": "record", "why_chosen": "Recorded.", "panel_role": "First.",
            "tradeoff": "Unmeasured.", "evidence_paths": [f"/record/{i}" for i in range(17)],
            "comparison_evidence": [{"candidate_id": "second", "path": f"/record/{i}"} for i in range(9)],
        }],
    }
    original = deepcopy(draft)
    request = wording_draft(draft)
    assert draft == original
    source, = request["fixed_citations"]
    row, = request["previous_draft"]["recommendations"]
    assert set(row) == {"candidate_id", "why_chosen", "tradeoff", "panel_role"}
    assert {**row, **source} == original["recommendations"][0]
    assert not review._validate(request["previous_draft"], review.WORDING_PATCH_SCHEMA, lambda _: [])
    assert review._validate(draft, review.WORDING_PATCH_SCHEMA, lambda _: [])
    source["evidence_paths"].clear()
    assert draft == original


@pytest.mark.parametrize("forbidden", [None, "evidence_paths", "comparison_evidence"])
def test_wording_response_cannot_append_or_replace_sources(tmp_path, monkeypatch, forbidden):
    attempts, audits = [], []
    fixed = {}

    def respond(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == "explain":
            result["recommendations"][0]["why_chosen"] = "The ISOFORM_HIT_COUNT is 1."
            for item in result["recommendations"]:
                fixed[item["candidate_id"]] = {k: deepcopy(item[k]) for k in
                                               ("evidence_paths", "comparison_evidence")}
        if kind == "repair":
            assert payload["repair_mode"] == "wording"
            assert schema == review.WORDING_PATCH_SCHEMA
            assert "fixed_citations" in review._request_instructions(kind, payload)
            assert all(not ("evidence_paths" in row or "comparison_evidence" in row)
                       for row in payload["previous_draft"]["recommendations"])
            assert {r["candidate_id"]: {k: r[k] for k in fixed[r["candidate_id"]]}
                    for r in payload["fixed_citations"]} == fixed
            item, = result["recommendations"]
            item["why_chosen"] = "This ASO has complete scoped off-target evidence."
            item["tradeoff"] = "Unrequested rewrite."
            if forbidden and not attempts:
                item[forbidden] = ["/invented/overview"]
            attempts.append(deepcopy(result))
        if kind == "audit":
            audits.append(deepcopy(payload["draft"]))
            for item in payload["draft"]["recommendations"]:
                assert item["tradeoff"] != "Unrequested rewrite."
                assert all(item[k] == v for k, v in fixed[item["candidate_id"]].items())
        return result, metadata

    monkeypatch.setattr(review, "_model_call", respond)
    _, _, result = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert result["status"] == "completed" and len(audits) == 1
    assert len(attempts) == 1 + int(bool(forbidden))
    receipts = [json.loads(f.read_bytes()) for f in
                (tmp_path/"recommendation_review/components").glob("*.json")]
    receipt, = [r for r in receipts if r["kind"] == "repair"]
    assert receipt["instructions_sha256"] == review.digest(review._instructions("wording"))
    assert receipt["instructions_sha256"] != review.digest(review._instructions("repair"))
    if forbidden:
        assert receipt["attempts"][0]["validation_errors"]
    assert not receipt["attempts"][-1]["validation_errors"]


def test_invalid_evidence_points_to_index_in_new_reply_before_combining(tmp_path, monkeypatch):
    attempts, audits = [], []

    def respond(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == "audit":
            audits.append(deepcopy(payload["draft"]))
            if len(audits) == 1:
                key = payload["selected_ids"][0]
                field = next(r for r in result["field_reviews"]
                             if r["candidate_id"] == key and r["field"] == "tradeoff")
                field.update(supported=False, evidence_statement="Describe the unresolved limitation.")
                result["issues"] = [{"candidate_id": key, "field": "tradeoff",
                                     "problem": "Describe the unresolved limitation."}]
        if kind == "repair":
            assert schema == review.PATCH_SCHEMA and payload["repair_mode"] == "evidence"
            row, = result["recommendations"]
            row["tradeoff"] = "Target RNA accessibility remains unmeasured."
            if not attempts:
                row["evidence_paths"] = ["/invented/overview"]
            else:
                assert any("/evidence_paths/0:" in e for e in payload["corrections_needed"])
                assert all("invented" not in e for e in payload["corrections_needed"])
            attempts.append(deepcopy(result))
        return result, metadata

    monkeypatch.setattr(review, "_model_call", respond)
    _, _, result = run(pool(3), tmp_path, {"candidate_limit": 2})
    assert result["status"] == "completed" and len(audits) == len(attempts) == 2
    assert "invented" not in json.dumps(audits[-1])
