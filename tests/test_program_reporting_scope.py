"""Planning, routing and report admission share a single definition of requested work."""
from copy import deepcopy
import json

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.design_delivery import unexecuted_design_branches

from aso_agents.pipeline import clarifications as pipeline_clarifications
from aso_agents.pipeline import controller as pipeline_controller
from aso_agents.pipeline import state as pipeline_state

PRIMARY = {"program_id": "first", "modality": "steric", "intent": "knockdown"}
OPTION = {"program_id": "second", "modality": "gapmer", "execution_policy": {
    "role": "fallback", "activation_condition": "no_viable_primary_routes"}}


def plan(tmp_path, programs, summary=None):
    goal = {"intent": "knockdown", "design_programs": deepcopy(programs)}
    final = {"structured_goal": goal, "tiling_results": {"row_count": 2}}
    if summary is not None:
        final["strategy_routing"] = summary
        (tmp_path / "strategy_router_summary.json").write_text(json.dumps(summary))
    (tmp_path / "goal_intake.json").write_text(json.dumps({"final_payload": final}))
    return goal, final


@pytest.mark.parametrize("programs,required", [
    ([PRIMARY], False),
    ([dict(PRIMARY, chemistry=None, platform="unspecified")], False),
    ([PRIMARY, {"modality": "gapmer"}], True),
    ([PRIMARY, {"modality": "gapmer", "priority": 2}], True),
    ([{"modality": "gapmer"}], True),
    ([PRIMARY, {"modality": "gapmer", "priority": 2,
                "execution_policy": {"role": "primary", "activation_condition": "always"}}], True),
    ([], True),
])
def test_modality_overrides_intent_and_keeps_unconditional_work(tmp_path, programs, required):
    goal, final = plan(tmp_path, programs)
    before = deepcopy(final)
    assert pipeline._resolve_intent_knockdown(str(tmp_path)) is required
    branches = pipeline._build_branch_outcomes_for_report(goal, final)
    assert ("gapmer" in unexecuted_design_branches(goal, branches)) is required
    assert final == before


@pytest.mark.parametrize("tool", ["tool_build_report_payload", "tool_write_markdown_report"])
def test_report_opens_when_only_explicit_work_is_complete(monkeypatch, tmp_path, tool):
    plan(tmp_path, [PRIMARY])
    monkeypatch.setattr(pipeline_state, "_load_state", lambda _: {"run_dir": str(tmp_path)})
    monkeypatch.setattr(pipeline_clarifications, "_reject_disallowed_tool_call", lambda **_: None)
    monkeypatch.setattr(pipeline_state, "_mark_last_tool", lambda *_: None)
    monkeypatch.setattr(pipeline_controller, "_relocate_agentic_state_into_run_dir", lambda state, path, run: path)
    result = pipeline._prepare_execution_stage(
        state_path=str(tmp_path / "state.json"), tool_name=tool, stage_name="report", force_rerun=False,
        issue_summary="", invalidation_stage="report", invalidation_default_summary="",
    )
    assert result["status"] == "ok"


@pytest.mark.parametrize("summary,viability", [
    (None, None), ({}, None), ({"goals": []}, None),
    ({"goals": [{"count": 0}]}, False),
    ({"goals": [{"count": 0}], "status": " Completed ", "success": True, "errors": []}, False),
    ({"goals": [{"count": 0, "status": "ok"}], "jobs": [{"selected_tile_count": "0", "goal_count": 1}],
      "steps": [{"result": {"count": 0, "ok": True}}]}, False),
    ({"goals": [{"count": "0"}, {"count": 0}]}, False),
    ({"goals": [{"count": 0}, {"count": 1}]}, True),
    ({"goals": [{"count": 0}], "jobs": [{"selected_tile_count": 3}]}, True),
    ({"goals": [{"count": 0}, {}]}, None),
    ({"goals": [{"count": -1}]}, None),
    ({"goals": [{"count": False}]}, None),
    ({"goals": [{"count": "unknown"}]}, None),
    ({"goals": [{"count": 0}], "steps": [{"result": {"error": "unavailable"}}]}, None),
    ({"goals": [{"count": 0}], "executor_errors": ["did not run"]}, None),
    ({"goals": [{"count": 0}], "status": "failed"}, None),
    ({"goals": [{"count": 0}], "status": " Failed "}, None),
    ({"goals": [{"count": 0}], "status": "fatal"}, None),
    ({"goals": [{"count": 0}], "status": None}, None),
    ({"goals": [{"count": 0}], "status": "processing"}, None),
    ({"goals": [{"count": 0, "status": "canceled"}]}, None),
    ({"goals": [{"count": 0}], "errors": ["aborted"]}, None),
    ({"goals": [{"count": 0}], "ok": "false"}, None),
    ({"goals": [{"count": 0}], "success": None}, None),
    ({"goals": [{"count": 0}], "jobs": [{"selected_tile_count": 0, "status": "timed_out"}]}, None),
    ({"goals": [{"count": 0}], "jobs": [{"selected_tile_count": -1}]}, None),
    ({"goals": [{"count": 0}], "jobs": [{}]}, None),
    ({"goals": [{"count": 0}], "jobs": [{"selected_tile_count": 0, "goal_count": 2}]}, None),
    ({"goals": [{"count": 0}], "steps": [{"result": {"status": "partial", "count": 0}}]}, None),
    ({"goals": [{"count": 0}], "steps": [{"result": {"count": "unknown"}}]}, None),
    ({"goals": [{"count": 0}], "steps": [{}]}, None),
    ({"goals": [{"count": 0}], "steps": [{"result": {}}]}, None),
    ({"goals": [{"count": 0}], "routing_policy": {"conditional_fallback": "bad"}}, None),
    ({"goals": [{"count": 0}], "routing_policy": []}, None),
    ({"goals": [{"count": 0}], "routing_policy": {"conditional_fallback": {"activated": False}}}, None),
    ({"goals": [{"count": 0}], "error": "execution failed",
      "routing_policy": {"conditional_fallback": {"activated": True}}}, None),
])
def test_fallback_requires_confirmed_absence_of_viable_primary_routes(tmp_path, summary, viability):
    goal, final = plan(tmp_path, [PRIMARY, OPTION], summary)
    policy = pipeline._routing_policy_from_goal(goal, summary)["conditional_fallback"]
    assert policy["activated"] is (viability is False)
    if viability is None:
        assert policy["activation_reason"] == "primary_viability_unresolved"
    assert pipeline._resolve_intent_knockdown(str(tmp_path)) is (viability is False)
    branches = pipeline._build_branch_outcomes_for_report(goal, final)
    assert ("gapmer" in branches) is (viability is False)
    assert ("gapmer" in unexecuted_design_branches(goal, branches)) is (viability is False)
    if viability is False:
        assert branches["steric"]["status"] == "no_candidates_found"
    elif viability is None:
        assert branches["steric"]["status"] == "unknown"
        assert unexecuted_design_branches(goal, branches) == ["steric"]


def test_corrupt_file_or_empty_csv_cannot_trigger_second_program(tmp_path):
    plan(tmp_path, [PRIMARY, OPTION])
    (tmp_path / "strategy_router_summary.json").write_text("{")
    (tmp_path / "strategy_routes").mkdir()
    (tmp_path / "strategy_routes" / "first.route.csv").write_text("id\n")
    assert not pipeline._resolve_intent_knockdown(str(tmp_path))


def test_executed_work_must_remain_visible(tmp_path):
    goal, final = plan(tmp_path, [PRIMARY])
    final["gapmer_design_jobs"] = [{"job_id": "recorded", "status": "skipped", "empty_reason_code": "planning_missing",
                                    "reason": "Missing plan.", "region_rows": []}]
    assert "gapmer" in pipeline._build_branch_outcomes_for_report(goal, final)
