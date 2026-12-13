"""Only a deliberate review may call the model. Saving must be reproducible."""
from copy import deepcopy

from aso_agents import pipeline_tools as pipeline
from aso_agents.run_layout import resolve_run_path


def goal(name="REGION_A"):
    return {"gene_symbol": name, "species": "human", "intent": "binding",
            "target_context": "sample", "design_programs": [
                {"intent": "binding", "modality": "steric", "program_id": "test",
                 "objective": "review the supplied record"}]}


def task(label, name):
    return {"task_type": "design_new_asos", "task_id": label,
            "context": {"structured_goal": goal(name)}}


def capture(monkeypatch):
    calls = []

    def review(prompt, payload):
        target = payload["structured_goal"]
        calls.append((prompt, target["gene_symbol"]))
        result = deepcopy(payload)
        result["structured_goal"]["review_record"] = {"id": len(calls)}
        return result

    monkeypatch.setattr(pipeline._goal_runtime_module(), "_repair_binding_site_constraints_sync", review)
    return calls


def test_saving_goal_never_repairs_reviewed_fields(tmp_path, monkeypatch):
    calls = capture(monkeypatch)
    envelope = {"structured_goal": goal(), "tasks": [task("first", "REGION_A")]}
    originals = deepcopy(envelope)
    for _ in range(2):
        pipeline._save_goal_payload(str(tmp_path),
            {"request": "Use only the supplied design facts.", "request_envelope": envelope},
            goal(), {"request_envelope": envelope})
        assert calls == []
        assert envelope == originals
        assert "review_record" not in resolve_run_path(tmp_path, "goal_intake.json").read_text()


def test_repairs_identical_goals_once_per_request_and_keeps_task_values_independent(monkeypatch):
    calls = capture(monkeypatch)

    def review(prompt):
        envelope = {"structured_goal": goal(), "default_context": {"structured_goal": goal()},
                    "tasks": [task("first", "REGION_A"), task("second", "REGION_B")]}
        pipeline._normalize_request_envelope_embedded_parameter_constraints(envelope, prompt)
        return envelope

    first = review("Requested properties")
    assert calls == [("Requested properties", "REGION_A"), ("Requested properties", "REGION_B")]
    top = first["structured_goal"]
    same, other = [t["context"]["structured_goal"] for t in first["tasks"]]
    assert top == same == first["default_context"]["structured_goal"]
    assert top["review_record"] == {"id": 1}
    assert other["review_record"] == {"id": 2}
    top["review_record"]["id"] = 0
    assert same["review_record"]["id"] == first["default_context"]["structured_goal"]["review_record"]["id"] == 1
    assert review("Requested properties")["structured_goal"]["review_record"]["id"] == 3
    assert review("Updated properties")["structured_goal"]["review_record"]["id"] == 5
    assert len(calls) == 6
