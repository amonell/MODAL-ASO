"""The length of a private query note must never decide which candidates advance."""
import json

import pytest

from aso_agents import shortlist_exploration as exploration, shortlist_review as review
from test_shortlist_exploration import querying_model
from test_shortlist_review import run
from test_shortlist_scaling import large_pool, nomination_model


@pytest.mark.parametrize("long_phase", ["explore", "challenge", "both"])
def test_long_internal_note_keeps_exact_membership_and_independent_check(tmp_path, monkeypatch, long_phase):
    rows = large_pool(140)
    monkeypatch.setattr(review, "_model_call", nomination_model)
    monkeypatch.setattr(exploration, "_run_model", querying_model)
    goal = {"candidate_limit": 4}
    _, _, baseline = run(rows, tmp_path / "short", goal, review_strategy="auto")
    assert baseline["review_strategy"] == "query_guided"
    calls = []
    notes = {}
    def explain(phase, payload, *args):
        calls.append(phase)
        response, meta = querying_model(phase, payload, *args)
        if long_phase in (phase, "both"):
            response["summary"] += (" Recorded detail." * 100) + " Uncertainty remains."
        if phase == "challenge":
            assert payload["proposal"]["summary"] == notes["explore"]
        notes[phase] = response["summary"]
        return response, meta
    monkeypatch.setattr(exploration, "_run_model", explain)
    directory = tmp_path / "long"
    _, _, result = run(rows, directory, goal, review_strategy="auto")
    assert calls == ["explore", "challenge"]
    assert result["review_strategy"] == "query_guided" and result["status"] == "completed"
    for field in ("ranked_ids", "selected_ids", "review_coverage", "selection_process"):
        assert result[field] == baseline[field]
    path = directory / "recommendation_review"
    assert not (path / "exploration_fallback.json").exists()
    sessions = [json.loads(f.read_text()) for f in (path / "exploration").glob("*.json")]
    assert len(sessions) == 2
    for session in sessions:
        assert session["status"] == "accepted"
        assert session["response"]["summary"] == notes[session["phase"]]
    _, _, resumed = run(rows, directory, goal, review_strategy="auto")
    assert resumed["selected_ids"] == result["selected_ids"]
    assert calls == ["explore", "challenge"]


@pytest.mark.parametrize("mistake", ["unknown", "blank", "empty", "additional"])
def test_long_note_cannot_bypass_validation_or_hide_the_error(tmp_path, monkeypatch, mistake):
    attempts = []
    def invalid(phase, payload, *args):
        response, meta = querying_model(phase, payload, *args)
        assert phase == "explore"
        attempts.append(payload)
        response["summary"] = "Recorded choice. " * 100
        if mistake == "unknown":
            response["candidate_ids"] = ["absent-entry", *response["candidate_ids"][1:]]
        if mistake == "blank":
            response["summary"] = " " * 1000
        if mistake == "empty":
            response["summary"] = ""
        if mistake == "additional":
            response["candidate_ids"] = ["untrusted-content"] * 200
        return response, meta
    monkeypatch.setattr(exploration, "_run_model", invalid)
    monkeypatch.setattr(review, "_model_call", nomination_model)
    _, _, outcome = run(large_pool(140), tmp_path, {"candidate_limit": 4}, review_strategy="auto")
    assert len(attempts) == 2 and outcome["status"] == "completed"
    assert outcome["reviewed_molecule_count"] == 140 and "review_strategy" not in outcome
    path = tmp_path / "recommendation_review"
    assert (path / "exploration_fallback.json").is_file()
    session, = [json.loads(f.read_text()) for f in (path / "exploration").glob("*.json")]
    assert session["status"] == "incomplete"
    errors = session["attempts"][-1]["validation_errors"]
    assert errors and "untrusted-content" not in str(errors)
    if mistake == "additional":
        assert any("/candidate_ids" in e and "maxItems" in e for e in errors)
