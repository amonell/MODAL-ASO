"""Budget the rendered explanation before drafting. Keep source validation independent."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents import Runner
from aso_agents import shortlist_facts as facts, shortlist_review as review
from aso_agents.response_context import decode_response_context

REAL_MODEL_CALL = review._model_call


def phrases():
    return {
        "[[F1]]": {"candidate_id": "a", "text": "x" * 85},
        "[[F2]]": {"candidate_id": "a", "text": "y" * 88},
        "[[F3]]": {"candidate_id": "b", "text": "z" * 55},
    }


def request():
    return {
        "verified_phrases": phrases(),
        "required_count_handles": {"a": {"tradeoff": ["[[F1]]", "[[F2]]"]}},
        "review_corrections": [
            {"candidate_id": "a", "field": "tradeoff", "replacement": "q" * 315 + " [[F1]] [[F2]]."}
        ],
        "evidence": {"ids": ["a", "b"], "paths": ["/exact/missing", "/exact/zero"]},
    }


@pytest.mark.parametrize(
    "kind,mode", [("explain", None), ("repair", "evidence"), ("repair", "wording"), ("audit", None)]
)
@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_space_reaches_writers_and_editors_without_changing_the_receipt(
    kind, mode, provider, monkeypatch
):
    seen = []

    def capture(agent, input, **kwargs):
        sent = json.loads(input)
        seen.append(
            (agent.instructions, decode_response_context(sent) if "context_encoding" in sent else sent)
        )
        return SimpleNamespace(final_output="{}", responses=[])

    monkeypatch.setattr(Runner, "_run_sync", capture)
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    original = request()
    if mode:
        original["repair_mode"] = mode
    payload = deepcopy(original)
    REAL_MODEL_CALL(kind, payload, review.AUDIT_SCHEMA if kind == "audit" else {})
    ((instructions, sent),) = seen
    assert payload == original
    assert "phrase_space" in instructions
    for key in original:
        assert sent[key] == original[key]
    assert sent["phrase_space"] == {
        "field_limit": 450,
        "characters_by_handle": {"[[F1]]": 85, "[[F2]]": 88, "[[F3]]": 55},
        "remaining_after_required": {"a": {"tradeoff": 277}},
        "over_limit": [
            {
                "source": "review_corrections",
                "candidate_id": "a",
                "field": "tradeoff",
                "expanded_characters": 491,
                "shorten_by": 41,
                "remaining_for_other_text": 277,
            }
        ],
    }


def test_exact_room_and_diagnostics_match_the_renderer_with_repeated_markers_and_unicode():
    payload = {"verified_phrases": {"[[F1]]": {"text": "ßé", "candidate_id": "a"}}}
    text = "  [F1] [[F1]]!" + "p" * 442
    payload["previous_response"] = {
        "recommendations": [
            {"candidate_id": "a", "why_chosen": text, "tradeoff": text[:-1], "panel_role": "[F1]"}
        ]
    }
    advice = facts.phrase_space(payload)
    assert advice["over_limit"] == [
        {
            "source": "previous_response",
            "candidate_id": "a",
            "field": "why_chosen",
            "expanded_characters": 451,
            "shorten_by": 1,
            "remaining_for_other_text": 445,
        }
    ]
    row = dict(
        payload["previous_response"]["recommendations"][0], evidence_paths=[], comparison_evidence=[]
    )
    before = deepcopy(row)
    verified = {
        "[[F1]]": {"text": "ßé", "candidate_id": "a", "sources": [{"candidate_id": "a", "path": "/p"}]}
    }
    errors = facts.render_phrases(row, verified)
    assert len(errors) == 1 and "451 characters" in errors[0] and row == before
    row["why_chosen"] = text[:-1]
    assert not facts.render_phrases(row, verified)
    assert len(row["why_chosen"]) == 450 and "/p" in row["evidence_paths"]


@pytest.mark.parametrize("text", ["[[F3]]", "[[F4]]", "[F1", "[[F1]", "F1]]", "[[F1]] [[F3]]", None, []])
def test_unresolved_and_foreign_markers_cannot_be_counted_as_approved(text):
    payload = request()
    payload["review_corrections"][0]["replacement"] = "q" * 500 + text if isinstance(text, str) else text
    payload["required_count_handles"]["a"]["tradeoff"].append("[[F3]]")
    payload["previous_response"] = {
        "recommendations": [{}, None, {"candidate_id": [], "why_chosen": text}]
    }
    assert set(facts.phrase_space(payload)) == {"field_limit", "characters_by_handle"}


def test_auditor_retries_and_required_handles_stay_linear_in_catalog_size():
    payload = request()
    payload["previous_response"] = {"issues": payload.pop("review_corrections")}
    payload["verified_phrases"].update(
        {f"[[F{n}]]": {"candidate_id": "a", "text": "short phrase"} for n in range(4, 204)}
    )
    info = facts.phrase_space(payload)
    assert len(info["characters_by_handle"]) == 203
    assert info["remaining_after_required"] == {"a": {"tradeoff": 277}}
    assert info["over_limit"][0]["source"] == "previous_response"
    assert info["over_limit"][0]["expanded_characters"] == 491
    assert len(json.dumps(info)) < 4000


@pytest.mark.parametrize("prior", [None, "string", {"issues": None}, {"recommendations": 123}])
def test_malformed_previous_output_and_unrelated_requests(prior):
    assert facts.phrase_space({"previous_response": prior}) == {}
    data = request()
    data["previous_response"] = prior
    assert facts.phrase_space(data) == facts.phrase_space(request())
    for mode in ("sentence", "citations"):
        assert "phrase_space" not in review._request_instructions("repair", dict(data, repair_mode=mode))
