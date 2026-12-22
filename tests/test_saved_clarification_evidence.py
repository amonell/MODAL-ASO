"""Recover who actually answered when old saved analyses contain overlapping histories."""
from copy import deepcopy

import pytest

from aso_agents import pipeline_tools as pipeline

from aso_agents.pipeline import goal_audit as pipeline_goal_audit


REQUEST = "Summarize the file."
PAIR = {"question": "Download the reference asset?", "answer": "Use the cached version."}


def make_state(source="controller"):
    return {
        "request": REQUEST,
        "clarification_qa_history": [dict(PAIR, request_effect="replace", evidence_refs=["draft"])],
        "clarification_history": [{"answers": [dict(PAIR)], "answer_source": source}],
        "clarification": {"answer_source": source, "last_answers": [dict(PAIR)]},
    }


def text(state):
    return pipeline._request_text_with_clarification_history(state, user_authored_only=True, include_questions=False)


@pytest.mark.parametrize("shape", ["cached", "round", "latest", "all", "nested", "padded", "flat"])
def test_old_controller_replies_never_establish_user_intent(shape):
    state = make_state()
    if shape in {"cached", "round", "nested", "padded", "flat"}:
        del state["clarification"]
    if shape == "round":
        del state["clarification_qa_history"]
    if shape == "latest":
        del state["clarification_history"]
    if shape == "nested":
        state["clarification_history"][0]["answers"][0]["answer_source"] = "external_user"
    if shape == "padded":
        state["clarification_qa_history"][0]["answer"] = "  " + PAIR["answer"] + "\n"
    if shape == "flat":
        state["clarification_history"] = [dict(PAIR, answer_source="controller")]
    original = deepcopy(state)
    assert pipeline._clarification_qa_history(state) == []
    assert text(state) == REQUEST
    assert pipeline._request_text_with_clarification_history(state) == REQUEST
    assert pipeline._reference_clarification_answer_text(state) == ""
    assert state == original


def test_a_real_reply_can_match_a_suggestion_without_adopting_its_instructions():
    state = make_state()
    genuine = dict(PAIR, evidence_refs=["receipt"])
    state["clarification_history"].append({"answers": [genuine], "answer_source": "external_user"})
    assert pipeline._clarification_qa_history(state) == [dict(genuine, answer_source="external_user")]
    assert text(state) == f"{REQUEST} {PAIR['answer']}"
    assert pipeline._reference_clarification_answer_text(state) == PAIR["answer"]


def test_separate_questions_with_same_answer_and_unmarked_legacy_replies_are_preserved():
    state = make_state()
    second = dict(PAIR, question="Which file?")
    third = dict(PAIR, answer="Please use the copy I uploaded.", answer_source="external_user")
    state["clarification_qa_history"].extend([second, third])
    assert pipeline._clarification_qa_history(state) == [second, third]
    assert text(state) == f"{REQUEST} {second['answer']} {third['answer']}"


def test_latest_verified_source_is_inherited_even_if_the_round_is_missing():
    state = make_state("external_user")
    del state["clarification_history"], state["clarification_qa_history"]
    assert pipeline._clarification_qa_history(state) == [dict(PAIR, answer_source="external_user")]
    assert text(state) == f"{REQUEST} {PAIR['answer']}"


def test_audit_rejects_explicit_controller_replies_even_when_called_with_raw_records():
    evidence = pipeline._goal_audit_evidence_sources(REQUEST, [
        dict(PAIR, answer_source="controller"),
        {"question": "Report format?", "answer": "CSV", "answer_source": "external_user"},
    ])
    assert [item["evidence_id"] for item in evidence] == ["request", "clarification.1.question", "clarification.1.answer"]


def test_consistency_review_does_not_label_the_controllers_reply_as_evidence():
    data = pipeline._resolved_target_consistency_review_payload(state=make_state(), structured_goal={})
    assert data["request_evidence"]["clarification_history"] == []


def test_compacting_long_history_keeps_the_origin_of_an_older_cache_entry(tmp_path):
    import json

    path = tmp_path / "run_state.json"
    state = make_state()
    del state["clarification"]
    state["clarification_history"] += [{"answers": []} for _ in range(99)]
    state.update(
        run_dir=str(tmp_path), status="needs_user_input", phase="task_waiting_for_clarification",
        flags={}, events=[], stage_attempts={}, pending_questions=["Choose a column."],
    )
    path.write_text(json.dumps(state))
    result = pipeline.submit_clarification_answers(str(path), ["revenue"], from_caller=True)
    assert result["status"] == "ok"
    saved = json.loads(path.read_text())
    assert len(saved["clarification_history"]) == 100
    assert saved["clarification_qa_history"][0]["answer_source"] == "controller"
    assert text(saved) == REQUEST + " revenue"


def test_direct_api_reply_is_kept_separate_from_model_generated_text(tmp_path):
    import json

    path = tmp_path / "run_state.json"
    state = dict(request=REQUEST, run_dir=str(tmp_path), phase="awaiting_clarification",
                 status="needs_user_input", pending_questions=[PAIR["question"]], events=[])
    path.write_text(json.dumps(state))
    assert pipeline.submit_clarification_answers(str(path), [PAIR["answer"]])["status"] == "ok"
    saved = json.loads(path.read_bytes())
    assert saved["clarification"]["answer_source"] == "api"
    assert saved["clarification_history"][-1]["answer_source"] == "api"
    assert pipeline._clarification_qa_history(saved) == [dict(PAIR, answer_source="api")]


def test_direct_api_rejects_a_label_for_a_different_question(tmp_path):
    import json

    path = tmp_path / "run_state.json"
    state = dict(request=REQUEST, run_dir=str(tmp_path), phase="awaiting_clarification",
                 status="needs_user_input", pending_questions=["Which file?"], events=[])
    path.write_text(json.dumps(state))
    result = pipeline.submit_clarification_answers(str(path), [PAIR])
    assert result["status"] == "needs_user_input"
    assert json.loads(path.read_bytes()) == state


@pytest.mark.parametrize("how", ["direct", "resume"])
def test_pending_controller_answer_is_reopened_without_a_model_call(tmp_path, monkeypatch, how):
    import json

    from aso_agents import agentic_runner as runtime

    state = make_state()
    state.update(run_dir=str(tmp_path), status="clarification_answers_ready",
                 phase="clarification_answers_ready", pending_questions=[], flags={}, events=[], stage_attempts={})
    state["clarification_qa_history"] = []
    state["clarification"].update(pending_apply=True, restart_stage="intake", kind="general")
    path = tmp_path / "run_state.json"
    path.write_text(json.dumps(state))
    monkeypatch.setattr(pipeline_goal_audit, "_run_clarification_request_scope_sync",
                        lambda *_: pytest.fail("A controller answer cannot change the user's request."))
    monkeypatch.setattr(runtime.Runner, "_run_sync", lambda *_a, **_k: pytest.fail("No provider calls expected."))
    if how == "direct":
        result = pipeline.apply_clarification_to_goal(str(path))
    else:
        result = runtime.run_agentic_pipeline(user_request=REQUEST, existing_state_path=str(path))
    assert result["status"] == "needs_user_input"
    assert result["pending_questions"] == [PAIR["question"]]
    saved = json.loads(path.read_bytes())
    assert saved["request"] == REQUEST
    assert saved["pending_questions"] == result["pending_questions"]
    assert not saved["clarification"]["pending_apply"]
    assert saved["clarification_history"] == state["clarification_history"]
    assert text(saved) == REQUEST
    assert pipeline.submit_clarification_answers(str(path), ["Use the file on disk."], from_caller=True)["status"] == "ok"
    assert text(json.loads(path.read_bytes())) == REQUEST + " Use the file on disk."
