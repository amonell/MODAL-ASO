"""Only a length error may request another bounded edit with measured feedback."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_review as review, shortlist_sentence_edit as editor
from aso_agents.provider_recovery import ProviderInterruption
from test_shortlist_review import model, pool, run
from test_shortlist_sentence_edit import change, request

TEXT = "A" * 362 + ". We used the file, not the log."
SHORT = change(observation="We used the file.", limitation="We omitted the log.")
LONG = change(observation="A" * 81 + ".", limitation="We omitted the log.")


def test_multispan_overruns_include_the_separator_and_use_original_order():
    data = request("The report covers the file, not the log. We read the log, not the file.")
    packet = editor.retry(data)
    limits = [r["maximum_characters"] for r in packet["sentences"]]
    edits = [change(i, "A" * (limit - 2) + ".", "No.") for i, limit in enumerate(limits)]
    with pytest.raises(editor.CharacterOverflow) as raised:
        editor.apply_edits(data["previous_response"], packet, {"edits": list(reversed(edits))})
    assert raised.value.overruns == [
        {"edit_id": "s" + str(i), "used_characters": limit + 3, "excess_characters": 3}
        for i, limit in enumerate(limits)
    ]


@pytest.mark.parametrize(
    "bad",
    [
        change(0, "A new 7.", "Exception."),
        change(0, "A, not B.", "Exception."),
        change(0, "Incomplete", "Exception."),
    ],
)
def test_overflow_does_not_hide_other_errors(bad):
    data = request("We used the file, not the log. We read the log, not the file.")
    packet = editor.retry(data)
    with pytest.raises(ValueError) as failure:
        editor.apply_edits(
            data["previous_response"], packet, {"edits": [bad, change(1, "A" * 250 + ".", "Short.")]}
        )
    assert not isinstance(failure.value, editor.CharacterOverflow)


@pytest.mark.parametrize("pause", [False, True])
@pytest.mark.parametrize("broader_first", [False, True])
def test_only_overrun_is_retried_with_the_same_source_before_a_full_audit(
    tmp_path, monkeypatch, pause, broader_first
):
    calls = []
    sent = []

    def respond(kind, payload, schema):
        mode = payload.get("repair_mode", kind)
        calls.append(mode)
        if mode == "sentence":
            sent.append(deepcopy(payload))
            if len(sent) == 1:
                return {"edits": [LONG]}, []
            wire = editor.editor_payload(payload)
            earlier = editor.editor_payload(sent[0])
            limit = earlier["sentences"][0]["maximum_characters"]
            used = len(LONG["observation"] + " " + LONG["limitation"])
            assert wire.pop("overruns") == [
                dict(edit_id="s0", used_characters=used, excess_characters=used - limit)
            ]
            assert wire == earlier and "A" * 20 not in json.dumps(wire)
            if pause and len(sent) == 2:
                raise ProviderInterruption("transport", "no answer")
            return {"edits": [SHORT]}, []
        result, meta = model(kind, payload, schema)
        if kind == "explain":
            result["recommendations"][0]["tradeoff"] = "The score is null." if broader_first else TEXT
        if mode == "wording":
            result["recommendations"][0]["tradeoff"] = TEXT
        if kind == "audit":
            row = payload["draft"]["recommendations"][0]
            assert row["tradeoff"] == "A" * 362 + ". We used the file. We omitted the log."
        return result, meta

    monkeypatch.setattr(review, "_model_call", respond)
    if pause:
        with pytest.raises(ProviderInterruption):
            run(pool(), tmp_path, {"candidate_limit": 2})
    _, _, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed"
    assert calls == [
        "rank",
        "explain",
        *(["wording"] if broader_first else []),
        *(["sentence"] * (3 if pause else 2)),
        "audit",
    ]
    if pause:
        assert sent[1] == sent[2]
    records = [
        json.loads(f.read_bytes())
        for f in (tmp_path / "recommendation_review/components").glob("*.json")
    ]
    (repair,) = [r for r in records if r["kind"] == "repair"]
    assert len(repair["attempts"]) == 2 + broader_first
    first, second = repair["attempts"][-2:]
    assert first["instructions_sha256"] != second["instructions_sha256"]
    assert "response" not in first and first["sentence_revision"] == {"edits": [LONG]}
    assert second["sentence_request"]["overruns"] and not second["validation_errors"]


@pytest.mark.parametrize("defect", ["too_long_twice", "changed_number", "untrusted"])
def test_unresolved_edit_returns_to_full_evidence(tmp_path, monkeypatch, defect):
    calls = []

    def respond(kind, payload, schema):
        mode = payload.get("repair_mode", kind)
        calls.append(mode)
        if mode == "sentence":
            if defect == "untrusted" and calls.count("sentence") == 2:
                raise ProviderInterruption("transport", "paused")
            value = deepcopy(LONG)
            if defect == "changed_number":
                value["limitation"] = "We omitted 4 logs."
            return {"edits": [value]}, []
        result, meta = model(kind, payload, schema)
        if kind == "explain":
            result["recommendations"][0]["tradeoff"] = TEXT
        if mode == "wording":
            assert payload["evidence"]
            result["recommendations"][0]["tradeoff"] = "We used the file. We omitted the log."
        return result, meta

    monkeypatch.setattr(review, "_model_call", respond)
    if defect == "untrusted":
        with pytest.raises(ProviderInterruption):
            run(pool(), tmp_path, {"candidate_limit": 2})
        for path in (tmp_path / "recommendation_review/components").glob("*.json"):
            entry = json.loads(path.read_bytes())
            if entry["kind"] == "repair":
                entry["attempts"][-1]["sentence_request"]["sentences"][0][
                    "sentence"
                ] = "Unexpected text."
                path.write_text(json.dumps(entry))
    _, _, receipt = run(pool(), tmp_path, {"candidate_limit": 2})
    assert receipt["status"] == "completed"
    assert calls == [
        "rank",
        "explain",
        *(["sentence"] * (1 if defect == "changed_number" else 2)),
        "wording",
        "audit",
    ]
