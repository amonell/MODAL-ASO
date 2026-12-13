"""A single style issue can be revised immediately. Other edits keep their evidence."""
import json
from copy import deepcopy
import pytest
from aso_agents import shortlist_review as review, shortlist_sentence_edit as edit
from aso_agents.shortlist_facts import wording_draft
from test_shortlist_review import model, pool, run


TEXT = "The analysis covers the first file, not the second."


def sample():
    draft = {
        "summary": "Two entries.",
        "size_reason": "Both were requested.",
        "recommendations": [
            {
                "candidate_id": k,
                "why_chosen": "Measured value.",
                "tradeoff": TEXT if k == "a" else "Pending.",
                "panel_role": "A comparison.",
                "evidence_paths": ["/source"],
                "comparison_evidence": [],
            }
            for k in ("b", "a")
        ],
    }
    return dict(
        **wording_draft(draft),
        repair_candidate_ids=["a"],
        repair_mode="wording",
        repair_panel=False,
        repair_fields={"a": ["tradeoff"]},
        review_corrections=[{"candidate_id": "a", "problem": "tradeoff: " + edit.connector_issue(TEXT)}]
    )


def test_starting_patch_omits_other_entries_and_preserves_local_draft():
    source = sample()
    before = deepcopy(source)
    patch = edit.initial_patch(source)
    assert patch == {
        "summary": None,
        "size_reason": None,
        "recommendations": [source["previous_draft"]["recommendations"][1]],
    }
    assert not review._validate(patch, review.WORDING_PATCH_SCHEMA, lambda _: [])
    patch["recommendations"][0]["tradeoff"] = "Changed."
    assert source == before


@pytest.mark.parametrize(
    "alter",
    [
        lambda p: p.update(repair_mode="evidence"),
        lambda p: p.update(repair_panel=True),
        lambda p: p.update(repair_candidate_ids=["a", "b"]),
        lambda p: p.update(repair_candidate_ids=["a", "a"]),
        lambda p: p.update(repair_candidate_ids=["b"]),
        lambda p: p.update(repair_candidate_ids=[[]]),
        lambda p: p.update(repair_fields={"a": ["tradeoff", "tradeoff"]}),
        lambda p: p.update(repair_fields={"a": ["tradeoff", "panel_role"]}),
        lambda p: p.update(repair_fields={"a": [{}]}),
        lambda p: p.update(repair_fields={"a": ["evidence_paths"]}),
        lambda p: p.update(required_count_handles={"a": ["F1"]}),
        lambda p: p["previous_draft"]["recommendations"].pop(),
        lambda p: p["previous_draft"]["recommendations"][0].update(candidate_id="a"),
        lambda p: p["previous_draft"]["recommendations"][1].update(tradeoff="No discrepancy."),
        lambda p: p["review_corrections"].append({"candidate_id": "panel", "problem": "Revisit count."}),
        lambda p: p["review_corrections"][0].update(candidate_id="b"),
        lambda p: p["review_corrections"][0].update(problem=[]),
        lambda p: p["review_corrections"][0].update(
            problem="tradeoff: Correct the underlying evidence."
        ),
    ],
)
def test_incomplete_mixed_or_mismatched_requests_retain_full_context(alter):
    p = sample()
    alter(p)
    assert edit.initial_patch(p) is None


def test_sentence_retry_after_broader_edit_still_needs_independent_audit(tmp_path, monkeypatch):
    calls = []

    def answer(kind, payload, schema):
        mode = payload.get("repair_mode", kind)
        calls.append(mode)
        if mode == "sentence":
            assert edit.editor_payload(payload)["sentences"][0]["sentence"] == TEXT
            return {
                "edits": [
                    {
                        "edit_id": "s0",
                        "observation": "The analysis covers the first file.",
                        "limitation": "It excludes the second.",
                    }
                ]
            }, []
        response, meta = model(kind, payload, schema)
        if kind == "explain":
            response["recommendations"][0]["tradeoff"] = "The score is null."
        elif mode == "wording":
            assert payload["evidence"]
            response["recommendations"][0]["tradeoff"] = TEXT
        elif kind == "audit":
            assert (
                payload["draft"]["recommendations"][0]["tradeoff"]
                == "The analysis covers the first file. It excludes the second."
            )
        return response, meta

    monkeypatch.setattr(review, "_model_call", answer)
    *_, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed"
    assert calls == ["rank", "explain", "wording", "sentence", "audit"]


def test_invalid_narrow_response_keeps_original_evidence_for_correction(tmp_path, monkeypatch):
    calls = []

    def answer(kind, payload, schema):
        mode = payload.get("repair_mode", kind)
        calls.append(mode)
        if mode == "sentence":
            return {
                "edits": [
                    {
                        "edit_id": "s0",
                        "observation": "There were 3 files.",
                        "limitation": "It excludes the second.",
                    }
                ]
            }, []
        response, meta = model(kind, payload, schema)
        if kind == "explain":
            response["recommendations"][0]["tradeoff"] = TEXT
        elif mode == "wording":
            assert payload["corrections_needed"] and payload["evidence"]
            assert payload["previous_response"]["recommendations"][0]["tradeoff"] == TEXT
            response["recommendations"][0]["tradeoff"] = "The second file remains unexamined."
        elif kind == "audit":
            assert (
                payload["draft"]["recommendations"][0]["tradeoff"]
                == "The second file remains unexamined."
            )
        return response, meta

    monkeypatch.setattr(review, "_model_call", answer)
    *_, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed"
    assert calls == ["rank", "explain", "sentence", "wording", "audit"]
    components = [
        json.loads(p.read_bytes())
        for p in (tmp_path / "recommendation_review/components").glob("*.json")
    ]
    (repair,) = [c for c in components if c["kind"] == "repair"]
    first, second = repair["attempts"]
    assert first["validation_errors"] and "response" not in first
    assert not second["validation_errors"]
