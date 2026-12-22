"""Recording progress must keep the saved metadata without rescoring a stage."""
import json
import os
from pathlib import Path

import pytest

from aso_agents import agentic_runner as runner, pipeline_tools as tools
from aso_agents.artifact_io import controller_json

from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tasks as pipeline_tasks


def task_state(run):
    return {"run_dir": str(run), "status": "in_progress", "current_task_id": "first",
            "task_graph": {"tasks": [{"task_id": "first", "task_type": "design_new_asos"}]},
            "task_artifacts": {"first": {"kept": True}}}


def test_status_refresh_discovers_files_without_parsing_the_goal_again(tmp_path, monkeypatch):
    state = task_state(tmp_path)
    full = tools._discover_core_artifacts(str(tmp_path))
    called = []
    monkeypatch.setattr(pipeline_stage, "_goal_payload_context", lambda *args: called.append(args) or {})
    tools._sync_task_runtime_from_state(state)
    entry = state["task_artifacts"]["first"]
    assert entry["paths"] == full["paths"] and entry["exists"] == full["exists"]
    assert entry["kept"] and not called
    report = Path(entry["paths"]["report_md"])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("Saved.")
    tools._sync_task_runtime_from_state(state)
    assert entry["exists"]["report_md"] and not called
    assert tools._discover_core_artifacts(str(tmp_path))["markers"]["has_report_markdown"]
    assert len(called) == 1


def test_routing_decisions_still_read_updated_goal_metadata(tmp_path, monkeypatch):
    observations = iter(({}, {"final_payload": {"report_payload": {"example": True}}}))
    monkeypatch.setattr(pipeline_stage, "_goal_payload_context", lambda _: next(observations))
    first = tools._discover_core_artifacts(str(tmp_path))
    second = tools._discover_core_artifacts(str(tmp_path))
    assert first["paths"] == second["paths"] and first["exists"] == second["exists"]
    assert not first["markers"]["has_report_payload"]
    assert second["markers"]["has_report_payload"]


def test_export_resolves_the_producers_files_without_loading_its_goal(tmp_path, monkeypatch):
    state = {"request_envelope": {"tasks": [{"task_id": "first", "task_type": "design_new_asos"}]}}
    report = tools._write_run_path(tmp_path, "report.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("Completed.")
    calls = []
    monkeypatch.setattr(pipeline_stage, "_goal_payload_context", lambda *args: calls.append(args) or {})
    catalog = tools._native_export_catalog(state, str(tmp_path), "first")
    assert Path(catalog["report_md"]).samefile(report)
    assert not calls


@pytest.mark.parametrize("size", [3, 1_048_700])
def test_progress_write_keeps_the_controller_format_and_metadata(tmp_path, monkeypatch, size):
    path = tmp_path / "run_state.json"
    data = {"saved": "α" * size, "number": -0.0, "raw": {"status": None}}
    path.write_text(json.dumps(data))
    updates = []
    def refresh(value):
        updates.append(1)
        value["refreshed"] = True

    monkeypatch.setattr(pipeline_tasks, "_ensure_v2_request_metadata", refresh)
    runner._mark_deterministic_tool_started(path, "first")
    before = json.loads(path.read_bytes())
    assert before["active_runner"]["tool"] == "first"
    runner._mark_deterministic_tool_finished(path, "first", "ok")
    raw = path.read_text()
    after = json.loads(raw)
    assert after["refreshed"] and len(updates) == 2
    assert after["active_runner"] is None and after["last_runner"]["status"] == "ok"
    assert [x["event"] for x in after["runner_history"]] == ["started", "finished"]
    assert {k: after[k] for k in data} == data
    assert raw == controller_json(after)
    assert list(tmp_path.iterdir()) == [path]


def test_failed_progress_replacement_keeps_previous_bytes_and_cleans_temporary(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    path.write_bytes(b'{"initial":true}')
    def fail(*args):
        raise OSError("replacement failed")

    monkeypatch.setattr(pipeline_tasks, "_ensure_v2_request_metadata", lambda _: None)
    monkeypatch.setattr(os, "replace", fail)
    runner._mark_deterministic_tool_started(path, "first")
    assert path.read_bytes() == b'{"initial":true}'
    assert list(tmp_path.iterdir()) == [path]
