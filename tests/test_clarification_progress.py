"""Repeated resolver input must leave a resumable choice instead of generating more turns."""
import json

import pytest

from aso_agents import agentic_runner, pipeline_tools
import run_goal_intake as runtime

from aso_agents.pipeline import planning as pipeline_planning
from aso_agents.pipeline import stage as pipeline_stage


def run(monkeypatch, tmp_path, rounds, *, interactive=False):
    path = tmp_path / "run_state.json"
    path.write_text("{}")
    received, receipts = [], []

    def controller(**kwargs):
        i = len(received)
        received.append(kwargs.get("clarification_answers"))
        if i >= len(rounds):
            return {"status": "run_complete", "state_path": str(path)}
        question, kind, choices, _, context = rounds[i]
        request = {"kind": kind, "restart_stage": "resolution", "questions": [question],
                   "context": context, "transcript_choices": choices}
        return {"status": "needs_user_input", "state_path": str(path), "pending_questions": [question],
                "planning": {"clarification_request": request}}

    def resolve(questions, context):
        return [{"question": questions[0], "answer": rounds[len(received)-1][3]}]

    monkeypatch.setattr(agentic_runner, "run_agentic_pipeline", controller)
    monkeypatch.setattr("builtins.input", lambda _: rounds[len(received)-1][3])
    runtime.main(argv=["--raw-cli", "Explain a saved result"],
                 clarification_resolver=None if interactive else resolve, result_callback=receipts.append)
    return received, receipts[-1]


@pytest.mark.parametrize("interactive", [True, False])
def test_a_reworded_question_on_the_same_reference_pauses_after_one_answer(monkeypatch, tmp_path, interactive):
    kind = "isoform_transcript_confirmation"
    choices = [{"isoform_label": "form", "transcript_id": "ref.5"}]
    rounds = [("Which transcript?", kind, choices, "I have no other information.", "first"),
              ("Can you specify a reference?", kind, choices, "I have no other information.", "second")]
    seen, result = run(monkeypatch, tmp_path, rounds, interactive=interactive)
    assert len(seen) == 2
    assert result["status"] == "needs_user_input"
    assert result["stop_reason"] == "repeated_clarification_answer"
    assert result["pending_questions"] == ["Can you specify a reference?"]
    assert result["state_path"] == str(tmp_path / "run_state.json")


def test_new_answers_or_new_choices_are_applied(monkeypatch, tmp_path):
    rounds = [("Use this reference?", "isoform_transcript_confirmation",
               [{"isoform_label": label, "transcript_id": ref}], answer, "same")
              for label, ref, answer in (("a", "ref.1", "yes"), ("b", "ref.1", "yes"),
                                         ("b", "ref.2", "yes"), ("b", "ref.2", "no"))]
    seen, result = run(monkeypatch, tmp_path, rounds)
    assert len(seen) == 5 and result["status"] == "run_complete"


def test_file_questions_have_separate_scope_and_may_recur_with_new_context(monkeypatch, tmp_path):
    rounds = [("Which file?", "artifact", [], "this file", ctx) for ctx in ("read", "compare", "compare")]
    seen, result = run(monkeypatch, tmp_path, rounds)
    assert len(seen) == 3 and result["status"] == "needs_user_input"


def test_choices_survive_a_saved_request_and_are_cleared_for_other_questions(monkeypatch, tmp_path):
    state_path = tmp_path / "run_state.json"
    state = {"run_dir": str(tmp_path)}
    state_path.write_text(json.dumps(state))
    proposed = [{"isoform_label": "form", "suggested_transcript_id": "ENST00000123456.1"}]
    monkeypatch.setattr(pipeline_stage, "_goal_payload_context", lambda _: {
        "final_payload": {},
        "structured_goal": {"pending_isoform_transcript_confirmations": proposed},
    })
    request = pipeline_tools._clarification_request_from_state(state)
    monkeypatch.setattr(pipeline_planning, "_derive_next_actions", lambda _: {"clarification_request": request})

    def persisted():
        result = pipeline_tools.request_clarification(state_path=str(state_path))
        assert result["status"] == "ok"
        saved = json.loads(state_path.read_text())
        return pipeline_tools._pending_clarification_request_from_state(saved, saved["pending_questions"])

    assert persisted()["transcript_choices"] == [
        {"isoform_label": "form", "transcript_id": "ENST00000123456.1"}
    ]
    request = {"kind": "artifact", "questions": ["Which file?"]}
    assert "transcript_choices" not in persisted()
