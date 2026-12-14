"""Stylistic feedback must preserve the claim entering the independent evidence audit."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review
from aso_agents.provider_recovery import ProviderInterruption
from test_shortlist_review import model, pool, run, fake_model


SENTENCES = [
    "Coverage describes the first file, not the second.",
    "This was a prediction rather than a measurement.",
    "Measured at baseline; not measured on follow-up.",
    "No second measurement was made, NOT even for the control.",
    "We measured a change of −1.8%, not a change of +1.8%.",
    "The estimate was unavailable, not zero. The comparison used two files.",
    "The counts cover both directions, not only the first.",
    "The two samples represent distinct windows rather than technical repeats.",
    "The estimate concerns the observed range, not exact agreement, not extrapolation.",
]

FIELDS = ["summary", "size_reason", "why_chosen", "tradeoff", "panel_role"]


def cell(draft, field):
    return draft if field in FIELDS[:2] else draft["recommendations"][0]


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("sentence", SENTENCES)
def test_exact_text_and_sources_reach_the_auditor(tmp_path, monkeypatch, field, sentence):
    calls = []
    seen = []

    def answer(kind, payload, schema):
        calls.append(kind)
        if kind == "repair":
            pytest.fail("The only concern was a stylistic preference")
        row, meta = model(kind, payload, schema)
        if kind == "explain":
            cell(row, field)[field] = sentence
        if kind == "audit":
            seen.append(deepcopy(payload["draft"]))
            assert "style_notes" not in payload
            assert payload["evidence"]
        return row, meta

    monkeypatch.setattr(review, "_model_call", answer)
    selected, _, result = run(pool(), tmp_path, {"candidate_limit": 2})
    assert calls == ["rank", "explain", "audit"] and len(selected) == 2
    assert result["status"] == "completed"
    (draft,) = seen
    assert cell(draft, field)[field] == sentence
    key = "panel" if field in FIELDS[:2] else result["selected_ids"][0]
    saved = result if key == "panel" else result["recommendations"][key]
    assert saved[field] == sentence
    assert result["style_notes"] == [
        {"candidate_id": key, "field": field, "kind": "contrastive_phrasing"}
    ]
    assert result["selected_ids"] == [r["candidate_id"] for r in draft["recommendations"]]
    for row in draft["recommendations"]:
        assert result["recommendations"][row["candidate_id"]]["evidence_paths"] == row["evidence_paths"]
    _, _, again = run(pool(), tmp_path, {"candidate_limit": 2})
    assert again["style_notes"] == result["style_notes"]
    assert calls == ["rank", "explain", "audit"]


@pytest.mark.parametrize("field", FIELDS)
def test_interrupted_audit_returns_to_the_original_observation(tmp_path, monkeypatch, field):
    calls = []
    drafts = []

    def answer(kind, payload, schema):
        calls.append(kind)
        if kind == "repair":
            pytest.fail("Do not paraphrase observations to remove a connector")
        row, meta = model(kind, payload, schema)
        if kind == "explain":
            cell(row, field)[field] = SENTENCES[0]
        if kind == "audit":
            drafts.append(deepcopy(payload["draft"]))
            if len(drafts) == 1:
                raise ProviderInterruption("transport", "no response")
        return row, meta

    monkeypatch.setattr(review, "_model_call", answer)
    with pytest.raises(ProviderInterruption):
        run(pool(), tmp_path, {"candidate_limit": 2})
    assert not any(
        json.loads(f.read_bytes()).get("status") == "completed"
        for f in tmp_path.glob("recommendation_review/*.json")
    )
    _, _, result = run(pool(), tmp_path, {"candidate_limit": 2})
    assert result["status"] == "completed"
    assert calls == ["rank", "explain", "audit", "audit"]
    assert drafts[0] == drafts[1] and cell(drafts[0], field)[field] == SENTENCES[0]


@pytest.mark.parametrize(
    "text",
    [
        "This is a prediction, not a guaranteed response.",
        "The sample's status was null, not recorded.",
        "The first sample was sample_group_4, not the previous group.",
        "The 2-mm screen used both files, not one.",
        "This is donor@123, not the first site.",
        "The first set had selection rank 4, not 5.",
        "This is inevitable, not unresolved.",
    ],
)
def test_other_prose_problems_still_require_a_scoped_correction(tmp_path, monkeypatch, text):
    seen = []

    def answer(kind, payload, schema):
        row, meta = model(kind, payload, schema)
        if kind == "explain":
            row["recommendations"][0]["tradeoff"] = text
            row["recommendations"][1]["tradeoff"] = SENTENCES[2]
        if kind == "repair":
            seen.append(payload["repair_mode"])
            assert payload["evidence"] and list(payload["repair_fields"].values()) == [["tradeoff"]]
            row["recommendations"][0]["tradeoff"] = "The measurement is unavailable."
        if kind == "audit":
            seen.append(kind)
            assert [r["tradeoff"] for r in payload["draft"]["recommendations"]] == [
                "The measurement is unavailable.",
                SENTENCES[2],
            ]
        return row, meta

    monkeypatch.setattr(review, "_model_call", answer)
    _, _, result = run(pool(), tmp_path, {"candidate_limit": 2})
    assert result["status"] == "completed"
    assert seen == ["wording", "audit"]
    assert result["style_notes"] == [
        dict(candidate_id=result["selected_ids"][1], field="tradeoff", kind="contrastive_phrasing")
    ]


@pytest.mark.parametrize("text", ["A, not B. One. Two.", "Words " * 60 + "here, not there."])
def test_summary_limits_remain_mandatory(text):
    assert "60 words" in review._prose_issue(text, summary=True)


@pytest.mark.parametrize("same_reply", [True, False])
def test_unsupported_text_cannot_pass_even_if_its_only_style_note_is_advisory(
    tmp_path, monkeypatch, same_reply
):
    calls = []

    def answer(kind, payload, schema):
        calls.append(kind)
        row, meta = model(kind, payload, schema)
        if kind == "explain":
            row["recommendations"][0]["tradeoff"] = SENTENCES[1]
        if kind == "audit":
            field = next(r for r in row["field_reviews"] if r["field"] == "tradeoff")
            field.update(supported=False, evidence_statement="The two measurements are not comparable.")
            row["issues"] = [
                dict(
                    candidate_id=field["candidate_id"],
                    problem="Verify comparability of the observations.",
                )
            ]
        if kind == "repair":
            assert payload["repair_mode"] == "evidence"
            row["recommendations"][0]["tradeoff"] = (
                "The missing observation prevents a comparison."
                if same_reply or calls.count("repair") % 2
                else "The observations could differ in scope."
            )
        return row, meta

    monkeypatch.setattr(review, "_model_call", answer)
    _, _, result = run(pool(), tmp_path, {"candidate_limit": 2})
    assert result["status"] == "unavailable"
    assert result["failure_code"] == (
        "repair_review_incomplete" if same_reply else "explanation_evidence_review_incomplete"
    )
    assert "style_notes" not in result
    assert calls[:3] == ["rank", "explain", "audit"] and "repair" in calls


def test_no_annotation_for_plain_statements(tmp_path, fake_model):
    *_, result = run(pool(), tmp_path, {"candidate_limit": 2})
    assert result["status"] == "completed" and "style_notes" not in result
