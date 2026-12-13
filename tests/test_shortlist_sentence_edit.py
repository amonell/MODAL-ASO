"""Style corrections preserve sources and require the full evidence review."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review, shortlist_sentence_edit as editor
from aso_agents.provider_recovery import ProviderInterruption
from test_shortlist_review import model, pool, run


def request(text, field="tradeoff"):
    response = {
        "summary": None,
        "size_reason": None,
        "recommendations": [
            {"candidate_id": "one", "why_chosen": "First.", "tradeoff": "Other.", "panel_role": "Role."},
            {
                "candidate_id": "two",
                "why_chosen": "Second.",
                "tradeoff": "Other.",
                "panel_role": "Role.",
            },
        ],
    }
    panel = field in ("summary", "size_reason")
    row = response if panel else response["recommendations"][0]
    row[field] = text
    path = field if panel else "one/" + field
    return {
        "repair_mode": "wording",
        "repair_panel": panel,
        "repair_candidate_ids": ["one", "two"],
        "repair_fields": {"panel" if panel else "one": [field]},
        "_generation_token_budget": 4000,
        "previous_response": response,
        "corrections_needed": [path + ": " + editor.connector_issue(text, summary=field == "summary")],
    }


def change(
    index=0, observation="The report covers the interval.", limitation="It leaves activity unresolved."
):
    return {"edit_id": f"s{index}", "observation": observation, "limitation": limitation}


@pytest.mark.parametrize("field", ["size_reason", "why_chosen", "tradeoff", "panel_role"])
def test_span_roundtrip_only_requested_field(field):
    original = "The value is 1.2. The report covers the interval, not activity. Details follow."
    first = request(original, field)
    frozen = deepcopy(first)
    packet = editor.retry(first)
    (edit,) = packet["sentences"]
    assert edit["sentence"] == "The report covers the interval, not activity."
    assert edit["context"] == original
    updated = editor.apply_edits(first["previous_response"], packet, {"edits": [change()]})
    expected = deepcopy(first["previous_response"])
    row = expected if field in ("summary", "size_reason") else expected["recommendations"][0]
    row[
        field
    ] = "The value is 1.2. The report covers the interval. It leaves activity unresolved. Details follow."
    assert updated == expected
    assert first == frozen


def test_only_flagged_sentence_leaves_editor_and_numbers_are_explicit():
    data = request("There are 3 tests. The field covers 8 records, not outcomes. Index 5 follows.")
    packet = editor.retry(data)
    (item,) = editor.editor_payload(packet)["sentences"]
    assert item == dict(
        edit_id="s0",
        sentence="The field covers 8 records, not outcomes.",
        numbers_in_order=["8"],
        maximum_characters=450 - len("There are 3 tests.  Index 5 follows."),
    )
    assert "context" in packet["sentences"][0]
    assert editor.retry(request("The field covers 8 records, not outcomes.", "summary"))
    limited = editor.retry(
        request("There are 3 tests. The field covers 8 records, not outcomes.", "summary")
    )
    assert limited["summary_only"] and limited["sentences"][0]["maximum_sentences"] == 1


def test_reject_expansion_beyond_remaining_space():
    data = request("X" * 360 + ". The field covers tests, not outcomes.")
    packet = editor.retry(data)
    assert packet["sentences"][0]["maximum_characters"] == 88
    with pytest.raises(ValueError, match="space remaining"):
        editor.apply_edits(
            data["previous_response"], packet, {"edits": [change(observation="X" * 100 + ".")]}
        )


def test_offsets_reversed_multiple_sentences_and_unordered_edits():
    data = request(
        "Assessed 4 records, not outcomes. Kept the file. Reviewed these rather than the other 8."
    )
    packet = editor.retry(data)
    assert [d["edit_id"] for d in packet["sentences"]] == ["s0", "s1"]
    edits = [
        change(1, "We reviewed these.", "The other 8 were outside scope."),
        change(0, "We assessed 4 records.", "Outcomes remain unknown."),
    ]
    result = editor.apply_edits(data["previous_response"], packet, {"edits": edits})
    assert result["recommendations"][0]["tradeoff"] == (
        "We assessed 4 records. Outcomes remain unknown. Kept the file. We reviewed these. The other 8 were outside scope."
    )


@pytest.mark.parametrize(
    "edits",
    [
        [],
        [change(), change()],
        [change(3)],
        [change(limitation="  ")],
        [change(observation="Open")],
        [change(limitation="This reports the interval, not binding.")],
        [change(observation="We read 1 report.")],
    ],
)
def test_cannot_silently_expand_scope_or_change_count(edits):
    data = request("The report covers the interval, not activity.")
    before = deepcopy(data)
    with pytest.raises(ValueError):
        editor.apply_edits(data["previous_response"], editor.retry(data), {"edits": edits})
    assert data == before


def test_number_signs_and_anchor():
    data = request("The report covers −0.001, not activity.")
    packet = editor.retry(data)
    with pytest.raises(ValueError):
        editor.apply_edits(
            data["previous_response"], packet, {"edits": [change(observation="Recorded 0.001.")]}
        )
    data["previous_response"]["recommendations"][0]["tradeoff"] += " Changed."
    with pytest.raises(ValueError, match="no longer matches"):
        editor.apply_edits(
            data["previous_response"], packet, {"edits": [change(observation="Recorded −0.001.")]}
        )


@pytest.mark.parametrize(
    "property,value",
    [
        ("repair_mode", "evidence"),
        ("repair_fields", {}),
        ("repair_candidate_ids", ["two"]),
        ("corrections_needed", []),
        ("corrections_needed", [editor.UNCHANGED]),
        ("previous_response", {}),
        ("verified_phrases", {"interval": "value"}),
    ],
)
def test_mixed_errors_or_unsupported_retry_uses_normal_path(property, value):
    data = request("The report covers the interval, not activity.")
    data["corrections_needed"].append(editor.UNCHANGED)
    assert editor.retry(data)
    data["corrections_needed"].append("one/evidence_paths: Invalid citation.")
    assert not editor.retry(data)
    data["corrections_needed"].pop()
    data[property] = value
    assert not editor.retry(data)


def test_repeated_style_error_repairs_sentence_then_reaudits_all_sources(tmp_path, monkeypatch):
    calls = []
    saved = {}

    def respond(kind, payload, schema):
        mode = payload.get("repair_mode", kind)
        calls.append(mode)
        if mode == "sentence":
            assert schema == review.SENTENCE_SCHEMA
            assert review._request_instructions(kind, payload) == editor.INSTRUCTIONS
            assert not set(payload) & {
                "selected_ids",
                "evidence",
                "previous_draft",
                "fixed_citations",
                "previous_response",
            }
            (edit,) = payload["sentences"]
            assert edit["sentence"] == "The report covers the interval, not activity."
            return {"edits": [change()]}, []
        result, metadata = model(kind, payload, schema)
        if kind == "explain":
            row = result["recommendations"][0]
            row["tradeoff"] = "This is a simulation. The report covers the interval, not activity."
            saved.update(deepcopy(row))
        if kind == "audit":
            changed = next(
                r
                for r in payload["draft"]["recommendations"]
                if r["candidate_id"] == saved["candidate_id"]
            )
            assert changed == dict(
                saved,
                tradeoff="This is a simulation. The report covers the interval. It leaves activity unresolved.",
            )
        return result, metadata

    monkeypatch.setattr(review, "_model_call", respond)
    for _ in range(2):
        _, _, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
        assert receipt["status"] == "completed"
    assert calls == ["rank", "explain", "wording", "sentence", "audit"]
    components = [
        json.loads(f.read_bytes())
        for f in (tmp_path / "recommendation_review/components").glob("*.json")
    ]
    (repair,) = [c for c in components if c["kind"] == "repair"]
    attempt = repair["attempts"][-1]
    assert attempt["revision"] == "sentence" and not attempt["validation_errors"]
    assert attempt["instructions_sha256"] == review.digest(editor.INSTRUCTIONS)
    assert attempt["sentence_revision"] == {"edits": [change()]}
    assert repair["input"]["fixed_citations"][0]["evidence_paths"] == saved["evidence_paths"]


def test_interruption_never_becomes_a_style_verdict(tmp_path, monkeypatch):
    seen = []
    modes = []

    def respond(kind, payload, schema):
        modes.append(payload.get("repair_mode", kind))
        if payload.get("repair_mode") == "sentence":
            if seen:
                return {
                    "edits": [change(observation="We used the file.", limitation="We omitted the log.")]
                }, []
            seen.append(kind)
            raise ProviderInterruption("transport", "no answer")
        result, metadata = model(kind, payload, schema)
        if kind == "explain":
            result["recommendations"][0]["tradeoff"] = "We used the file, not the log."
        return result, metadata

    monkeypatch.setattr(review, "_model_call", respond)
    with pytest.raises(ProviderInterruption):
        run(pool(), tmp_path, {"candidate_limit": 2})
    assert seen == ["repair"]
    _, _, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed"
    assert modes == ["rank", "explain", "wording", "sentence", "sentence", "audit"]
