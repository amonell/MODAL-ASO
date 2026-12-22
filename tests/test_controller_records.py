"""Saved control records must still round-trip and recover without any provider."""
import errno
import json
from pathlib import Path

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.artifact_io import controller_json, write_intake_records

from aso_agents.pipeline import planning as pipeline_planning
from aso_agents.pipeline import state as pipeline_state
from aso_agents.pipeline import tasks as pipeline_tasks


def record():
    return {"data": [{"name": "αβ " + str(i), "rating": -0.0, "empty": None,
                      "nested": {"quote": 'a"b', "line": "x\ny", "checked": False}}
                     for i in range(6500)]}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def isolate(monkeypatch):
    monkeypatch.setattr(pipeline_tasks, "_ensure_v2_request_metadata", lambda state: state)
    monkeypatch.setattr(pipeline_planning, "_actions_for_current_request", lambda state: {"step": 4})
    monkeypatch.setattr(pipeline_state, "_timestamp", lambda: "time recorded")


def test_small_save_serializes_once_after_the_timestamp(tmp_path, monkeypatch):
    isolate(monkeypatch)
    iterations = []

    class Observed(dict):
        def items(self):
            iterations.append(self.get("updated_at"))
            return super().items()

    state = Observed(note="Use the user’s words", tasks=[None, False, 0.123])
    path = tmp_path / "run_state.json"
    pipeline._save_state(str(path), state)
    assert iterations == ["time recorded"]
    assert path.read_text() == json.dumps(dict(state), ensure_ascii=False, indent=2)
    assert Path(state["last_snapshot_path"]).read_bytes() == path.read_bytes()


def test_large_state_and_recovery_retain_all_fields_in_order(tmp_path, monkeypatch):
    isolate(monkeypatch)
    path = tmp_path / "run_state.json"
    state = record()
    pipeline._save_state(str(path), state, "After review")
    previous = path.read_bytes()
    snapshot = Path(state["last_snapshot_path"])
    assert previous == snapshot.read_bytes()
    assert path.read_text() == compact(state)
    assert compact(pipeline._load_state(str(path))) == compact(state)
    state["extra"] = 93
    pipeline._save_state(str(path), state)
    assert snapshot.read_bytes() == previous
    path.write_text("{")
    recovered = pipeline._load_state(str(path))
    assert recovered.pop("_state_recovered_from_snapshot") == state["last_snapshot_path"]
    assert compact(recovered) == compact(state)


def test_large_intake_and_envelope_keep_their_own_records(tmp_path):
    body = record()
    envelope = {"structured_goal": {}, "saved_details": body}
    payload = {"request": "Review the saved table.", "request_envelope": envelope}
    pipeline._save_goal_payload(str(tmp_path), payload, {"history": body}, {"status": "ready"})
    for name in ("goal_intake.json", "request_envelope.json", "structured_goal.json"):
        file = pipeline._run_path(tmp_path, name)
        text = file.read_text()
        restored = json.loads(text)
        assert compact(restored) == text
        if name == "goal_intake.json":
            assert restored["final_payload"]["structured_goal"]["history"] == body
            assert restored["request_envelope"]["saved_details"] == body
        elif name == "request_envelope.json":
            assert restored["saved_details"] == body
        else:
            assert restored["history"] == body


def test_failed_snapshot_write_does_not_truncate_last_valid_copy(tmp_path, monkeypatch):
    isolate(monkeypatch)
    path = tmp_path / "run_state.json"
    pipeline._save_state(str(path), {"ordinal": 1})
    prior = path.read_bytes()
    bad = {"rows": [object()]}
    with pytest.raises(TypeError):
        pipeline._save_state(str(path), bad)
    assert path.read_bytes() == prior
    assert len(list((tmp_path / "state_snapshots").iterdir())) == 1
    large = record()
    rolling = {"snapshot_seq": 1}
    for step in range(2, 7):
        rolling["ordinal"] = step
        pipeline._save_state(str(path), rolling)
    large["snapshot_seq"] = rolling["snapshot_seq"]
    write = pipeline._atomic_write_text
    attempts = []

    def transient(destination, body):
        attempts.append((destination, body))
        if len(attempts) == 1:
            raise OSError(errno.ENOSPC, "no space")
        write(destination, body)

    monkeypatch.setattr(pipeline_state, "_atomic_write_text", transient)
    pipeline._save_state(str(path), large)
    assert len(attempts) == 3
    assert attempts[0][0] == attempts[1][0] == path
    assert attempts[0][1] is attempts[1][1] is attempts[2][1]
    assert path.read_text() == compact(large)
    assert Path(large["last_snapshot_path"]).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_size_boundary_uses_formatted_character_count(offset):
    overhead = len(json.dumps({"text": ""}, indent=2))
    payload = {"text": "Ω" * (1024 * 1024 + offset - overhead)}
    expected = compact(payload) if offset > 0 else json.dumps(payload, ensure_ascii=False, indent=2)
    assert controller_json(payload) == expected


@pytest.mark.parametrize("invalid", ["encoding", "cycle", "utf8", "incomplete"])
def test_failed_intake_stage_leaves_all_files_unchanged(tmp_path, invalid):
    targets = [tmp_path / f"file{i}.json" for i in range(3)]
    for path in targets:
        path.write_bytes(b"previous")
    cycle = []
    cycle.append(cycle)
    bad = {"encoding": {1, 2}, "cycle": cycle, "utf8": "\ud801",
           "incomplete": ["x" * (1024 * 1024 + 1), object()]}
    records = [(targets[0], {"number": 1}), (targets[1], {"number": 2}), (targets[2], bad[invalid])]
    with pytest.raises((ValueError, TypeError, UnicodeEncodeError)):
        write_intake_records(records)
    assert set(tmp_path.iterdir()) == set(targets)
    assert all(f.read_bytes() == b"previous" for f in targets)


def test_omitted_envelope_keeps_an_existing_file(tmp_path):
    path = pipeline._write_run_path(tmp_path, "request_envelope.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"original":true}')
    pipeline._save_goal_payload(str(tmp_path), {"request": "Check the saved report."}, {}, {})
    assert path.read_bytes() == b'{"original":true}'
    assert json.loads(pipeline._run_path(tmp_path, "structured_goal.json").read_text()) == {}
