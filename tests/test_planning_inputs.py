"""Checkpointing must agree with a fresh read while avoiding repeated JSON parsing."""
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from aso_agents import pipeline_tools as tools

from aso_agents.pipeline import controller_policy as pipeline_controller_policy
from aso_agents.pipeline import state as pipeline_state
from aso_agents.pipeline import tasks as pipeline_tasks


def make_goal(run, label):
    source = tools._write_run_path(run, "goal_intake.json")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"final_payload": {"status": "ready", "structured_goal": {"source": label}}}))
    return source


def count_input(monkeypatch, goal):
    old = tools._read_json
    seen = []
    def observe(path):
        if path == goal:
            seen.append(path)
        return old(path)
    monkeypatch.setattr(pipeline_state, "_read_json", observe)
    return seen


@pytest.mark.parametrize("operation", ["save", "plan"])
def test_same_intake_read_once_for_each_decision(tmp_path, monkeypatch, operation):
    run = tmp_path / "job"
    path = tmp_path / "run_state.json"
    goal = make_goal(run, "one")
    reads = count_input(monkeypatch, goal)
    refreshed = []
    original = tools._ensure_v2_request_metadata
    def refresh(data, *args, **kwargs):
        refreshed.append(data.get("status"))
        return original(data, *args, **kwargs)
    monkeypatch.setattr(pipeline_tasks, "_ensure_v2_request_metadata", refresh)
    state = {"run_dir": str(run), "request": "Record a result", "status": "initialized"}
    for label in ("one", "two"):
        make_goal(run, label)
        reads.clear()
        refreshed.clear()
        if operation == "save":
            tools._save_state(str(path), state)
            full = json.loads(path.read_bytes())
            assert full == state and full["planning"]
            assert Path(state["last_snapshot_path"]).read_bytes() == path.read_bytes()
        else:
            assert tools._derive_next_actions(state)
        assert reads == [goal] and len(refreshed) == 1


def test_replacement_with_same_length_and_modification_time_is_visible(tmp_path):
    from aso_agents.planning_inputs import planning_inputs
    path = make_goal(tmp_path, "one")
    def label():
        return tools._goal_payload_context(str(tmp_path))["structured_goal"]["source"]
    with planning_inputs():
        assert label() == "one"
        replacement = path.with_suffix(".new")
        replacement.write_text(path.read_text().replace("one", "two"))
        before = path.stat()
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(replacement, path)
        assert label() == "two"
        path.unlink()
        assert not tools._goal_payload_context(str(tmp_path))["structured_goal"]


def test_rebuild_and_repair_are_never_cached(tmp_path):
    from aso_agents.planning_inputs import planning_inputs
    path = make_goal(tmp_path, "one")
    other = tools._write_run_path(tmp_path, "structured_goal.json")
    path.write_text("{")
    with planning_inputs():
        for label in ["fallback A", "fallback B"]:
            other.write_text(json.dumps({"source": label}))
            assert tools._goal_payload_context(str(tmp_path))["structured_goal"] == {"source": label}
        make_goal(tmp_path, "fixed")
        assert tools._goal_payload_context(str(tmp_path))["structured_goal"] == {"source": "fixed"}


def test_aborted_read_and_separate_passes_cannot_leak_objects(tmp_path, monkeypatch):
    from aso_agents.planning_inputs import planning_inputs
    goal = make_goal(tmp_path, "ok")
    reads = count_input(monkeypatch, goal)
    def context():
        return tools._goal_payload_context(str(tmp_path))["structured_goal"]
    prior = context()
    with pytest.raises(InterruptedError), planning_inputs():
        same = context()
        assert same == prior and same is not prior
        assert same is context()
        raise InterruptedError()
    current = context()
    assert current == prior and current is not same
    assert current is not context()
    assert len(reads) == 4


def test_each_run_has_its_own_inputs_and_a_thread_cannot_share_them(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from aso_agents.planning_inputs import planning_inputs
    for name in ("first", "second"):
        make_goal(tmp_path / name, name)
    def read(name):
        return tools._goal_payload_context(str(tmp_path / name))["structured_goal"]
    with planning_inputs(), ThreadPoolExecutor(max_workers=1) as pool:
        x = read("first")
        assert x["source"] == "first"
        assert x is not pool.submit(read, "first").result()
        assert read("second") == {"source": "second"}
        assert read("first")["source"] == "first"


def test_failed_metadata_does_not_replace_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    path.write_text('{"original":true}')
    def broken(state):
        raise ValueError("incomplete request")
    monkeypatch.setattr(pipeline_tasks, "_ensure_v2_request_metadata", broken)
    with pytest.raises(ValueError, match="incomplete request"):
        tools._save_state(str(path), {})
    assert path.read_text() == '{"original":true}'
    assert not list(tmp_path.glob("state_snapshots/*.json"))


def test_failed_action_proposal_preserves_the_last_saved_plan(tmp_path, monkeypatch):
    path = tmp_path / "run_state.json"
    state = {"planning": {"prior": True}}
    def broken(state):
        raise ValueError("proposal failed")
    monkeypatch.setattr(pipeline_controller_policy, "_allowed_tools_after_last_tool", broken)
    original = deepcopy(state)
    tools._save_state(str(path), state)
    assert json.loads(path.read_bytes())["planning"] == original["planning"]
    with pytest.raises(ValueError, match="proposal failed"):
        tools._derive_next_actions(state)


@pytest.mark.parametrize("raw", [
    {},
    {"gene_id": "explicit", "species": "explicit source"},
    {"default_context": {"gene_id": "from defaults", "candidate_limit": 3}},
    {"target_context": "kept", "gene_id": "", "shared_inputs": {"gene_id": "shared"}},
])
def test_request_fields_keep_their_positions_when_reopened(raw):
    goal = {"gene_id": "original", "species": "sample", "target_context": "entry",
            "candidate_limit": 2, "gene_symbol": "example"}
    options = dict(request_id="check", request_text="Record a result", structured_goal=goal,
                   apply_runtime_projections=False)
    before = deepcopy(raw)
    first = tools._build_request_envelope(raw_envelope=raw, **options)
    reopened = tools._build_request_envelope(raw_envelope=first, **options)
    expected = raw.get("gene_id") or raw.get("shared_inputs", {}).get("gene_id") or (
        raw.get("default_context", {}).get("gene_id") or goal["gene_id"])
    assert first["gene_id"] == expected
    assert first["target_context"] == (raw.get("target_context") or goal["target_context"])
    assert first["species"] == (raw.get("species") or goal["species"])
    assert before == raw
    assert first == reopened
    assert list(first) == list(reopened)
