"""The same built-in question must reach the caller through either dispatch path."""

import json
from types import SimpleNamespace

import pytest

from agents import Runner, _build_function_schema
from aso_agents import agentic_runner, llm_provider, pipeline_tools as pipeline

from aso_agents.pipeline import checkpoints as pipeline_checkpoints
from aso_agents.pipeline import planning as pipeline_planning
from aso_agents.pipeline import references as pipeline_references
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling


RESOLVE = "tool_resolve_isoforms_and_sites"


@pytest.fixture
def unresolved(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    record = {
        "request": "Check the supplied reference.",
        "run_dir": str(tmp_path), "status": "goal_schema_ready", "phase": "goal_schema_ready",
        "flags": {}, "events": [], "stage_attempts": {}, "pending_questions": [],
    }
    path.write_text(json.dumps(record))
    monkeypatch.setattr(pipeline_references, "_preflight_species_keys", lambda goal: [])
    monkeypatch.setattr(pipeline_checkpoints, "_save_goal_payload", lambda *args: None)
    monkeypatch.setattr(pipeline_stage, "_prepare_execution_stage", lambda **kw: {
        "status": "ok", "run_dir": str(tmp_path), "state": json.loads(path.read_text())})
    goal = {"species": "human", "gene_symbol": "UNRESOLVED"}
    monkeypatch.setattr(pipeline_tiling, "_load_goal_context_from_run_dir", lambda _: {
        "payload": {}, "final_payload": {"structured_goal": goal}, "structured_goal": goal})
    runtime = SimpleNamespace(
        _resolve_gene_id=lambda *args, **kwargs: None,
        _resolve_patient_variant_context=lambda *args: {
            "status": "unresolved", "reason": "ambiguous_input"})
    monkeypatch.setattr(pipeline_runtime, "_goal_runtime_module", lambda: runtime)
    plan = {"next_actions": [{"tool": RESOLVE}], "allowed_next_tools": [RESOLVE],
            "terminal_status": "in_progress"}
    original = pipeline._derive_next_actions

    def planning(state, *args, **kwargs):
        return original(state, *args, **kwargs) if state.get("pending_questions") else plan.copy()

    for module in (agentic_runner, pipeline):
        monkeypatch.setattr(module, "_derive_next_actions", planning)
    return path, goal


def dispatch_once(path, provider, monkeypatch, tool):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    calls = []

    def reply(payload, config=None):
        calls.append(payload)
        if len(calls) == 1:
            item = {"type": "function_call", "name": tool, "call_id": "c1", "arguments": "{}"}
        else:
            item = {"type": "message", "content": [{"type": "output_text", "text": "continued"}]}
        return {"id": "r1", "status": "completed", "output": [item]}

    monkeypatch.setattr(llm_provider, "create_response", reply)
    result = Runner._run_sync(agentic_runner._RunController(str(path)).agent, "Check the request.")
    assert len(calls) == 1
    body, info = llm_provider.prepare_responses_payload(calls[0], llm_provider.get_provider_config())
    assert info["provider"] == provider
    specs = {spec["name"]: spec for spec in body["tools"]}
    key = "input_schema" if provider == "anthropic" else "parameters"
    assert specs["request_clarification"][key]["properties"] == {}
    assert "submit_clarification_answers" not in specs
    assert "state_path" not in specs[tool][key]["properties"]
    return json.loads(result.final_output)


@pytest.mark.parametrize("dispatch", ["automatic", "openrouter", "anthropic"])
@pytest.mark.parametrize("field", ["gene", "variant"])
def test_tool_question_reaches_caller_without_another_model_turn(unresolved, monkeypatch, dispatch, field):
    path, goal = unresolved
    if field == "variant":
        goal["patient_variant"] = {"notation": "unspecified"}
    if dispatch == "automatic":
        final = agentic_runner._run_planned_next_action_once(path)
    else:
        final = dispatch_once(path, dispatch, monkeypatch, RESOLVE)
    saved = json.loads(path.read_text())
    assert final["status"] == saved["status"] == "needs_user_input"
    assert final["pending_questions"] == saved["pending_questions"]
    question, = saved["pending_questions"]
    assert ("HGVS" if field == "variant" else "UNRESOLVED") in question
    assert saved["clarification"]["kind"] == "goal_intake"
    if field == "variant":
        assert saved["clarification"]["reason"] == "ambiguous_input"
    assert not saved.get("clarification_history") and not saved.get("active_runner")


def test_controller_cannot_create_an_unplanned_question(unresolved):
    path, _ = unresolved
    tools = {tool.__name__: tool for tool in agentic_runner._RunController(str(path)).agent.tools}
    direct = tools["request_clarification"]
    assert not any(name.startswith("_") for name in tools)
    assert "from_execution" not in _build_function_schema(direct)["parameters"]["properties"]
    with pytest.raises(TypeError):
        direct(questions=["Invented question?"], from_execution=True)
    assert direct(questions=["Invented question?"])["error"] == "ad_hoc_request_clarification_not_allowed"
    assert not json.loads(path.read_text())["pending_questions"]


def test_stale_runner_record_cannot_authorize_model_questions(unresolved):
    path, _ = unresolved
    record = json.loads(path.read_text())
    record["active_runner"] = {"tool": RESOLVE, "status": "running", "pid": 12345}
    path.write_text(json.dumps(record))
    tools = {tool.__name__: tool for tool in agentic_runner._RunController(str(path)).agent.tools}
    result = tools["request_clarification"](questions=["Invented question?"], reason="Not from the plan")
    assert result["error"] == "ad_hoc_request_clarification_not_allowed"
    assert json.loads(path.read_text()) == record


def test_model_requests_the_question_without_copying_saved_content(unresolved, monkeypatch):
    path, _ = unresolved
    plan = {"allowed_next_tools": ["request_clarification"], "terminal_status": "in_progress",
            "clarification_request": {"questions": ["Which source?"], "reason": "Two sources.",
                                      "kind": "goal_intake", "restart_stage": "intake"}}
    previous = pipeline._derive_next_actions
    monkeypatch.setattr(pipeline_planning, "_derive_next_actions",
                        lambda state: previous(state) if state.get("pending_questions") else plan)
    controller = agentic_runner._RunController(str(path))
    ask = next(t for t in controller.agent.tools if t.__name__ == "request_clarification")
    assert _build_function_schema(ask)["parameters"]["properties"] == {}
    result = ask()
    assert result["questions"] == ["Which source?"] and result["reason"] == "Two sources."
    assert json.loads(controller._verified_terminal("request_clarification", result))["status"] == "needs_user_input"


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_unsupported_request_asks_user_once_in_controller_mode(unresolved, monkeypatch, provider):
    from aso_agents.chemistry_contracts import UnsupportedChemistryError
    path, _ = unresolved

    def unsupported(**kwargs):
        raise UnsupportedChemistryError("The requested combination is unavailable.")

    monkeypatch.setattr(pipeline_stage, "_prepare_execution_stage", unsupported)
    final = dispatch_once(path, provider, monkeypatch, "tool_build_gapmer_regions")
    stored = json.loads(path.read_text())
    assert final["status"] == stored["status"] == "needs_user_input"
    assert stored["clarification"]["restart_stage"] == "intake"
    assert stored["pending_questions"][0].startswith("The requested combination is unavailable.")


def test_other_tool_errors_do_not_become_questions(unresolved, monkeypatch):
    path, _ = unresolved

    def unexpected(**kw):
        raise RuntimeError("Backend unavailable")

    monkeypatch.setattr(pipeline_stage, "_prepare_execution_stage", unexpected)
    tools = {tool.__name__: tool for tool in agentic_runner._RunController(str(path)).agent.tools}
    with pytest.raises(RuntimeError, match="Backend unavailable"):
        tools[RESOLVE]()
    assert not json.loads(path.read_text())["pending_questions"]
