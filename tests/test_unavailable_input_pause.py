"""A reviewed request for inaccessible input cannot carry an executable plan."""
import asyncio
from copy import deepcopy
import json

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.pipeline import model_calls, planning_agents
from test_initial_clarification_envelope import ready, review
from test_required_candidate_files import envelope


def file_plan(path):
    draft = ready()
    draft.update(status="need_clarification", reason="The input is missing.",
                 questions=[f"Please upload {path.name} or give me a readable path."])
    draft["request_envelope"]["tasks"][0]["context"] = {
        "provided_aso_files": [{"path": str(path), "required": True, "file_format": "csv", "label": "input"}],
    }
    return draft


def simulate(monkeypatch, draft, *, keep=True):
    events = []

    async def propose(prompt):
        events.append("plan")
        return deepcopy(draft)

    async def clarify(**kwargs):
        assert kwargs["error_prefix"] == "request_clarification_review_agent"
        events.append("check question")
        return review(keep)

    async def graph(prompt):
        events.append("check graph")
        return {"status": "valid", "issues": []}

    monkeypatch.setattr(model_calls, "_run_request_workbench_agent_once", propose)
    monkeypatch.setattr(model_calls, "_run_schema_validated_agent_once", clarify)
    monkeypatch.setattr(planning_agents, "_run_request_graph_review_agent_once", graph)
    monkeypatch.setattr(planning_agents, "_request_graph_review_evidence_errors", lambda *_: [])
    return events


def test_ask_for_inaccessible_file_before_planning_executable_work(monkeypatch, tmp_path):
    path = tmp_path / "one sample.csv"
    draft = file_plan(path)
    before = deepcopy(draft)
    assert not model_calls._request_workbench_contract_errors(draft)
    events = simulate(monkeypatch, draft)
    result = asyncio.run(planning_agents._run_verified_request_workbench_agent_once(f'Read "{path}".'))
    assert events == ["plan", "check question"]
    assert result["status"] == "need_clarification"
    assert result["request_envelope"] is None
    assert result["questions"] == before["questions"]
    assert not model_calls._request_workbench_contract_errors(result)
    assert draft == before


@pytest.mark.parametrize("case", ["present", "optional", "undeclared", "partial_name", "second_question",
                                  "followup", "review_declines"])
def test_a_partial_match_cannot_discard_a_proposed_plan(monkeypatch, tmp_path, case):
    path = tmp_path / "inputs.csv"
    draft = file_plan(path)
    prompt = f'Read "{path}".'
    if case == "present":
        path.write_text("a,b\n1,2\n")
    if case == "optional":
        draft["request_envelope"]["tasks"][0]["context"]["provided_aso_files"][0]["required"] = False
    if case == "undeclared":
        prompt = "Read the data."
    if case == "partial_name":
        prompt = f'Read "{path}.old".'
    events = simulate(monkeypatch, draft, keep=case != "review_declines")
    if case == "second_question":
        draft["questions"].append("Which rows should be included?")

        async def retain_both(**kwargs):
            events.append("check question")
            return {**review(), "blocking_question_indexes": [0, 1]}

        monkeypatch.setattr(model_calls, "_run_schema_validated_agent_once", retain_both)

    async def finish(evidence, current, *, attachment_snapshot=None):
        events.append("finalize")
        return current

    monkeypatch.setattr(planning_agents, "_finalize_verified_request_plan", finish)
    evidence = prompt
    if case == "followup":
        prompt = "Reply with corrections. " + prompt
    result = asyncio.run(planning_agents._run_verified_request_workbench_agent_once(prompt, evidence))
    assert events[:4] == ["plan", "check question", "check graph", "check graph"]
    assert result["request_envelope"] == draft["request_envelope"]
    if case == "review_declines":
        assert result["status"] == "ready" and events[-1] == "finalize"


def test_all_blocked_tasks_must_point_to_unavailable_user_inputs(tmp_path):
    from aso_agents.file_clarification import blocking_input_paths
    path = tmp_path / "input.csv"
    draft = envelope(path, dual=True)
    draft["tasks"].append(dict(task_id="summary", task_type="build_composite_report",
                               depends_on=["work", "read"], context={}))
    source = draft["request_text"]
    ask = [f"Upload {path.name}."]
    validation = pipeline._compact_request_execution_validation(draft)
    assert blocking_input_paths(validation, source, ask) == {str(path)}
    assert not blocking_input_paths(validation, source, ["Which sample?"])
    draft["tasks"][-1].pop("depends_on")
    assert not blocking_input_paths(pipeline._compact_request_execution_validation(draft), source, ask)


def test_reply_starts_new_intake_and_both_graph_reviews_run(monkeypatch, tmp_path):
    source = tmp_path / "table.csv"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state_path = str(tmp_path / "state.json")
    request = f'Evaluate the rows in "{source}".'
    with open(state_path, "w") as handle:
        json.dump({"version": "2", "status": "initialized", "phase": "initialized",
                   "request": request, "run_dir": str(run_dir), "flags": {}, "last_error": None,
                   "pending_questions": [], "clarification": {"isoform_scope_confirmed": False},
                   "clarification_qa_history": [], "force_rerun_stages": [], "events": [], "artifacts": {}}, handle)

    draft = file_plan(source)
    events = simulate(monkeypatch, draft)
    first = pipeline.tool_parse_goal_request(state_path)
    assert first["status"] == "ok" and first["intake_partial"]
    state = pipeline._load_state(state_path)
    assert state["pending_questions"] == draft["questions"]
    assert not state["request_envelope"] and not state["task_graph"]["tasks"]
    assert pipeline.tool_parse_goal_request(state_path)["intake_partial"]
    assert events == ["plan", "check question"]
    source.write_text("row,value\nexample,1\n")
    reply = "The table is available at the same path now."
    submitted = pipeline.submit_clarification_answers(state_path, [reply], from_caller=True)
    assert submitted["restart_stage"] == "intake"
    applied = pipeline.apply_clarification_to_goal(state_path)
    assert applied["status"] == "ok" and applied["restart_stage"] == "intake"
    assert "intake" in pipeline._load_state(state_path)["force_rerun_stages"]

    async def next_plan(prompt):
        assert reply in prompt and "example,1" in prompt
        events.append("plan again")
        return {**draft, "questions": ["What should I compare the rows with?"]}

    monkeypatch.setattr(model_calls, "_run_request_workbench_agent_once", next_plan)
    second = pipeline.tool_parse_goal_request(state_path)
    assert second["status"] == "ok" and second["intake_partial"]
    assert events[2:] == ["plan again", "check question", "check graph", "check graph"]
    state = pipeline._load_state(state_path)
    assert state["request_envelope"]["tasks"]
    assert "What should I compare" in state["pending_questions"][0]


def test_attachment_available_beside_missing_file_keeps_original_review(monkeypatch, tmp_path):
    present = tmp_path / "present.csv"
    present.write_text("name,value\na,12\n")
    missing = tmp_path / "to upload.csv"
    draft = file_plan(missing)
    events = simulate(monkeypatch, draft)
    prompt = f'Read "{present}" and "{missing}".'
    result = asyncio.run(planning_agents._run_verified_request_workbench_agent_once(prompt))
    assert events == ["plan", "check question", "check graph", "check graph"]
    assert result["request_envelope"] == draft["request_envelope"]


def test_reviewed_context_question_cannot_become_a_file_only_pause(tmp_path, monkeypatch):
    path = tmp_path / "source.csv"
    draft = file_plan(path)
    events = simulate(monkeypatch, draft)

    async def other(**kwargs):
        events.append("check question")
        return {"blocking_question_indexes": [], "additional_blocking_questions": [
            {"missing_field": "output_format", "question": f"Which output format for {path.name}?",
             "reason": "Clarify delivery."}], "reason": "Clarify delivery."}

    monkeypatch.setattr(model_calls, "_run_schema_validated_agent_once", other)
    result = asyncio.run(planning_agents._run_verified_request_workbench_agent_once(f'Use "{path}".'))
    assert events == ["plan", "check question", "check graph", "check graph"]
    assert result["clarification_requirements"][0]["missing_field"] == "output_format"
    assert result["request_envelope"] == draft["request_envelope"]


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("same_envelope", [True, False])
def test_confirmed_missing_file_after_a_revision_can_pause_without_execution(
        monkeypatch, tmp_path, provider, same_envelope):
    """A revised question can resolve a review even when its plan has not changed."""
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ASO_REQUEST_GRAPH_MAX_REVISIONS", "1")
    missing = tmp_path / "rows.tsv"
    draft = file_plan(missing)
    first = deepcopy(draft) if same_envelope else ready()
    first.update(status="ready", questions=[], reason=None)
    plans = iter([first, draft])
    events = simulate(monkeypatch, draft)

    async def propose(prompt):
        events.append("plan")
        return deepcopy(next(plans))

    async def clarification(**kwargs):
        events.append("check question")
        return review(bool(json.loads(kwargs["prompt"])["proposed_questions"]))

    async def request_revision(prompt):
        events.append("review proposal")
        return {"status": "revise", "issues": [{"issue": "Use the original input file."}]}

    monkeypatch.setattr(model_calls, "_run_request_workbench_agent_once", propose)
    monkeypatch.setattr(model_calls, "_run_schema_validated_agent_once", clarification)
    monkeypatch.setattr(planning_agents, "_run_request_graph_review_agent_once", request_revision)
    monkeypatch.setattr(planning_agents, "_run_request_graph_review_adjudicator_once", request_revision)
    result = asyncio.run(planning_agents._run_verified_request_workbench_agent_once(f'Read "{missing}".'))
    assert result.get("status") == "need_clarification"
    assert not result["request_envelope"] and result["questions"] == draft["questions"]
    assert not model_calls._request_workbench_contract_errors(result)
    assert events == ["plan", "check question", "review proposal", "review proposal", "plan", "check question"]
