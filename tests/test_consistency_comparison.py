import json
from pathlib import Path
import subprocess
import sys

import pytest

from consistency_sandbox.compare_runs import compare


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def batch(root, name, repeats, model):
    path = root / name
    write(path / "batch.json", {"batch_id": name, "plan": [["mef2c", n] for n in range(1, repeats + 1)],
                                "controller_model": {"provider": "example", "model": model}})
    return path


def capture(path, repeat, *, members=("first", "second"), tools=("intake", "export"),
            status="run_complete", review="completed", code=0, modality="steric"):
    run = path / "mef2c" / f"repeat_{repeat:02d}"
    write(run / "capture.json", {"status": status, "case": "mef2c", "repeat": repeat, "exit_code": code})
    for filename, content in (("prompt.txt", "saved request"), ("reply.txt", "saved response")):
        (run / filename).write_text(content, encoding="utf-8")
    # Native results contain absolute paths even if the batch is subsequently moved.
    write(run / "result.json", {"status": status, "run_dir": "/former/location/output/goal",
        "state_path": "/former/location/output/goal/artifacts/controller/agentic_1/run_state.json"})
    native = run / "output" / "goal" / "artifacts"
    write(native / "intake" / "structured_goal.json",
          {"design_programs": [{"program_id": path.name, "modality": modality, "intent": "binding"}]})
    write(native / "controller" / "agentic_1" / "run_state.json",
          {"tool_history": [{"tool": tool, "status": "ok", "ts": path.name} for tool in tools]})
    write(native / "candidates" / "recommended_shortlist.json",
          {"review": {"status": review}, "records": [{"molecule_identity": [key, "chem"]} for key in members]})
    return run


def test_compare_repeats_and_models_from_moved_captures(tmp_path):
    a, b = batch(tmp_path, "A", 3, "model-A"), batch(tmp_path, "B", 2, "model-B")
    capture(a, 1)
    capture(a, 2, members=("second", "first"))
    capture(b, 1, tools=("intake", "check", "export"), modality="gapmer")
    later = capture(b, 2, status="needs_user_input")
    (later / "clarifications.jsonl").write_text('{"questions":["context?"],"reply":null}\n')
    program = Path(__file__).resolve().parents[1] / "consistency_sandbox" / "compare_runs.py"
    output = subprocess.check_output([sys.executable, str(program), str(a), str(b), "--json"], cwd=tmp_path)
    report = json.loads(output)
    assert [row["controller_model"]["model"] for row in report["batches"]] == ["model-A", "model-B"]
    assert report["batches"][0]["cases"]["mef2c"] == {
        "planned": 3, "completed": 2, "outcomes": {"completed": 2, "unobserved": 1}}
    within, across, _ = report["comparisons"]
    assert within["planned_pairs"] == 3 and within["missing_input_pairs"] == 2
    assert within["agreement"]["panel_membership"]["fraction"] == 1
    assert within["agreement"]["panel_order"]["fraction"] == 0
    assert across["planned_pairs"] == 6
    assert across["agreement"]["outcome"] == {"agree": 2, "pairs": 4, "fraction": 0.5, "unavailable_pairs": 0}
    assert across["agreement"]["program_choices"]["fraction"] == 0.5
    assert across["agreement"]["tool_history"]["fraction"] == 0.5
    assert across["agreement"]["panel_order"] == {"agree": 1, "pairs": 2, "fraction": 0.5, "unavailable_pairs": 2}
    assert across["agreement"]["clarifications"]["fraction"] == 0.5
    assert report["batches"][0]["attempts"][0]["sources"]["run_state.json"].startswith("output/goal/")


def test_failed_provisional_empty_and_different_inputs(tmp_path):
    a = batch(tmp_path, "A", 6, "model")
    capture(a, 1, members=())
    capture(a, 2, members=(), review="no_eligible_candidates")
    capture(a, 3, members=(), review="unavailable")
    capture(a, 4, status="completed", code=1)
    changed = capture(a, 5)
    (changed / "reply.txt").write_text("different reply")
    broken = capture(a, 6)
    (broken / "output/goal/artifacts/candidates/recommended_shortlist.json").write_text("{")
    report = compare([a])
    rows = report["batches"][0]["attempts"]
    assert [r["panel"] for r in rows[:4]] == [[], [], None, None]
    assert rows[3]["outcome"] == "process_error"
    assert rows[5]["panel"] is None and rows[5]["warnings"]
    result = report["comparisons"][0]
    assert result["different_input_pairs"] == 5
    assert result["agreement"]["panel_membership"] == {"agree": 1, "pairs": 1, "fraction": 1.0, "unavailable_pairs": 9}
    with pytest.raises(ValueError, match="only once"):
        compare([a, a])
