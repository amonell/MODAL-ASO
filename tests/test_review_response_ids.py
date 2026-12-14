"""Receipts link returned responses even when the review cannot use their output."""
import json
from types import SimpleNamespace

import pytest

from agents import Runner
from aso_agents import shortlist_review as review


REAL_MODEL_CALL = review._model_call
SCHEMA = {
    "type": "object", "properties": {"reason": {"type": "string"}},
    "required": ["reason"], "additionalProperties": False,
}


def run_review(directory, check=lambda _: []):
    return review._call("selection_reconsideration", {}, SCHEMA, check, directory, {})


def attempts(directory):
    [path] = (directory / "recommendation_review" / "components").glob("*.json")
    return json.loads(path.read_text())["attempts"]


def script(monkeypatch, outputs):
    replies = iter(outputs)

    def run(agent, **kwargs):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        output, history = reply
        return SimpleNamespace(final_output=output, responses=history)

    monkeypatch.setattr(Runner, "_run_sync", staticmethod(run))
    monkeypatch.setattr(review, "_model_call", REAL_MODEL_CALL)


@pytest.mark.parametrize("provider", ["openrouter", "openai", "anthropic"])
@pytest.mark.parametrize(("output", "kind"), [
    ('{"reason":"secret"', "JSONDecodeError"),
    ('{"reason":"ok","reason":"ok"}', "ValueError"),
    ('{"reason":"secret","reason":"ok"}', "ValueError"),
    ({"reason": "max_output_tokens", "error": "secret"}, "ReviewTokenLimit"),
    ({"error": "secret"}, "ReviewUnavailable"),
])
def test_unusable_output_keeps_only_returned_ids_and_public_labels(
        tmp_path, monkeypatch, provider, output, kind):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    first = {"id": "first", "model": "model", "status": "completed"}
    script(monkeypatch, [
        (output, [{"response": {**first, "usage": {"private": "secret"}}, "parsed": "secret"},
                  {"id": "second", "status": {"untrusted": "secret"}, "output": "secret"},
                  {"status": "incomplete"}, {"id": None}, "secret"]),
        TimeoutError("secret"),
        ('{"reason":"ok"}', [{"id": "last"}]),
    ])
    assert run_review(tmp_path) == {"reason": "ok"}
    failed, timeout, success = attempts(tmp_path)
    assert failed["error_type"] == kind
    assert failed["model_metadata"] == [first, {"id": "second"}]
    assert timeout["error_type"] == "TimeoutError"
    assert "model_metadata" not in timeout
    assert success["model_metadata"] == [{"id": "last"}]
    assert "secret" not in json.dumps(attempts(tmp_path))
    assert run_review(tmp_path) == {"reason": "ok"}  # Cache reuse does not remove errors.


def test_unexpected_validation_error_keeps_current_response_only(tmp_path, monkeypatch):
    monkeypatch.setenv("ASO_LLM_PROVIDER", "openrouter")
    script(monkeypatch, [
        ('{"reason":"reject"}', [{"response": {"id": "rejected"}}]),
        ('{"reason":"approved"}', [{"response": {"id": "accepted"}}]),
    ])

    def check(value):
        if value["reason"] == "reject":
            raise ValueError("secret")
        return []

    assert run_review(tmp_path, check) == {"reason": "approved"}
    failed, success = attempts(tmp_path)
    assert failed["error_type"] == "ValueError"
    assert failed["model_metadata"] == [{"id": "rejected"}]
    assert success["model_metadata"] == [{"id": "accepted"}]
    assert "secret" not in json.dumps(attempts(tmp_path))
