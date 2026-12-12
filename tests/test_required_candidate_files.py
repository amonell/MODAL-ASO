"""Request the source that is missing before asking about its contents."""
import pytest

from aso_agents import pipeline_tools as pipeline


def envelope(path, *, kind="evaluate_existing_aso_set", extra=None, required=True, dual=False):
    context = {"provided_aso_files": [{"path": str(path), "required": required}], **(extra or {})}
    tasks = [{"task_id": "work", "task_type": kind, "context": context}]
    if dual:
        tasks.append({"task_id": "read", "task_type": "analyze_artifact",
                      "context": {"artifact_refs": [{"path": str(path)}]}})
    return {"schema_version": "v3", "tasks": tasks,
            "request_text": f"Use all the rows from {path} and summarize them."}


def test_task_pair_needs_one_copy_of_the_table(tmp_path):
    source = tmp_path / "submitted.csv"
    request = envelope(source, dual=True)
    validation = pipeline._request_validation_summary(request)
    assert set(validation["blocked_task_ids"]) == {"work", "read"}
    questions = pipeline._clarification_questions_for_request_issues([], request)
    assert len(questions) == 1
    assert str(source) in questions[0]
    assert "sequence" not in questions[0].lower()
    request_file = ["Please upload submitted.csv or give me a readable path."]
    assert pipeline._merge_validation_questions_into_intake(request_file, validation) == request_file
    source.write_text("name,sequence\na,CCGGAATT\n")
    current = pipeline._request_validation_summary(request)
    assert current["tasks"]["work"]["issues"] == ["evaluation_context_missing"]
    assert "read" in current["runnable_task_ids"]


@pytest.mark.parametrize("kind", ["evaluate_existing_aso_set", "trace_filter_decisions", "compare_aso_sets"])
def test_partial_preview_cannot_substitute_for_a_required_source(kind, tmp_path):
    missing = tmp_path / "new.csv"
    context = {"provided_asos": ["AACCGGTT"], "species": "human"}
    request = envelope(missing, kind=kind, extra=context)
    summary = pipeline._request_validation_summary(request)
    assert summary["tasks"]["work"]["issues"] == ["artifact_refs_unavailable"]
    assert str(missing) in str(summary["clarification_queue"])
    previous = pipeline._request_validation_summary(request, completed_task_ids={"work"})
    assert "artifact_refs_unavailable" not in previous["tasks"]["work"]["issues"]


@pytest.mark.parametrize("ref", ["remote", "optional", "directory", "present"])
def test_only_required_local_files_gate_submitted_observations(ref, tmp_path):
    path = tmp_path / "source.csv"
    if ref == "directory":
        path.mkdir()
    if ref == "present":
        path.write_text("name,sequence\na,CCGGAATT\n")
    request = envelope("https://example.org/data.csv" if ref == "remote" else path,
                       required=ref != "optional", extra={"provided_asos": ["AACCGGTT"], "species": "human"})
    v = pipeline._request_validation_summary(request)["tasks"]["work"]
    assert ("artifact_refs_unavailable" in v["issues"]) is (ref == "directory")


def test_files_and_independent_questions_keep_their_own_scope(tmp_path):
    request = envelope(tmp_path / "first.csv")
    request["tasks"].append({"task_id": "second", "task_type": "evaluate_existing_aso_set",
                             "context": {"provided_aso_files": [str(tmp_path / "second.csv")]}})
    request["tasks"].append({"task_id": "third", "task_type": "evaluate_existing_aso_set",
                             "context": {"provided_asos": ["AATTCCGG"]}})
    validation = pipeline._request_validation_summary(request)
    questions = pipeline._merge_validation_questions_into_intake(["Please attach first.csv."], validation)
    assert any("second.csv" in q for q in questions)
    assert any("target gene" in q for q in questions)
    assert not any("sequences you want me" in q for q in questions)
