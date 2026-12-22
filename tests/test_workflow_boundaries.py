"""Guard the entry points and startup dependency order used by saved workflows."""

import ast
from graphlib import TopologicalSorter
from pathlib import Path

import pytest

from aso_agents import agentic_runner, pipeline_tools
from aso_agents.pipeline import request_intake
from aso_agents.pipeline_controller_agent import pipeline_controller_agent


def test_controller_dispatch_and_saved_transitions_use_the_same_tools():
    tools = {tool.__name__: tool for tool in pipeline_controller_agent.tools}
    assert len(tools) == len(pipeline_controller_agent.tools)
    for name, tool in tools.items():
        assert getattr(pipeline_tools, name) is tool
    automatic = set(agentic_runner._DETERMINISTIC_CONTROLLER_TOOL_NAMES)
    assert automatic == set(pipeline_tools._DEFAULT_ALLOWED_NEXT_TOOLS)
    assert set(tools) == automatic | {"read_run_state"}
    transitions = pipeline_tools._TOOL_TRANSITIONS
    assert set(transitions) == automatic | {"initialize_run_state", "submit_clarification_answers"}
    for name, following in transitions.items():
        assert callable(getattr(pipeline_tools, name))
        assert set(following) <= tools.keys()


def test_workflow_modules_can_be_imported_in_dependency_order():
    """Follow module-level imports, excluding imports deferred to a function call."""
    package = Path(__file__).resolve().parents[1] / "aso_agents"
    paths = [path for folder in ("pipeline", "intake") for path in (package / folder).rglob("*.py")]
    modules = {path.relative_to(package.parent).with_suffix("").parts: path for path in paths}
    order = TopologicalSorter()
    for module, path in modules.items():
        imports = set()
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Import):
                imports.update(tuple(item.name.split(".")) for item in node.names)
            if isinstance(node, ast.ImportFrom):
                base = module[:-node.level] if node.level else ()
                if node.module:
                    base += tuple(node.module.split("."))
                imports.add(base)
                imports.update(base + (item.name,) for item in node.names)
        order.add(module, *(imports & modules.keys()))
    assert set(order.static_order()) == modules.keys()


@pytest.mark.parametrize("status", ["ready", "need_clarification", "model_failure"])
def test_request_review_preserves_clarification_and_failure_details(monkeypatch, status):
    original = {"tasks": [{"task_id": "initial"}]}
    updated = {"tasks": [{"task_id": "reviewed"}]}
    payload = {}
    response = {"status": status, "reason": " Review the input. ", "questions": ["Which file?"],
                "request_envelope": updated}
    monkeypatch.setattr(request_intake.goal_repair, "_repair_request_envelope_if_needed", lambda **kw: response)
    monkeypatch.setattr(request_intake.checkpoint_store, "_tool_failure", lambda **kw: kw)
    reviewed, failure = request_intake._review_intake_envelope(
        request_text="Compare the files.", run_dir=None, structured_goal={}, request_envelope=original,
        qa_history=[], state={}, state_path="state.json", final_payload=payload,
    )
    if status == "model_failure":
        assert reviewed is None and payload == {}
        assert failure["error_kind"] == "goal_contract_audit_failed"
        assert failure["error_message"] == "Review the input."
        assert failure["details"] == {"candidate_request_envelope": original,
                                     "questions": ["Which file?"], "request_envelope": updated}
    elif status == "need_clarification":
        assert reviewed is None and failure is None
        assert payload == {"status": status, "questions": ["Which file?"], "reason": "Review the input."}
    else:
        assert reviewed is updated and failure is None and payload == {}
