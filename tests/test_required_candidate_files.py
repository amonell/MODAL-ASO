"""Request the source that is missing before asking about its contents."""
import asyncio
from copy import deepcopy
import json

import pytest

from aso_agents import pipeline_tools as pipeline

from aso_agents.pipeline import model_calls as pipeline_model_calls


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


def review_questions(monkeypatch, request, proposals, extras):
    plan = {"request_envelope": request, "status": "need_clarification", "questions": proposals}
    before = deepcopy(plan)

    async def review(**kwargs):
        body = json.loads(kwargs["prompt"])
        assert body["request_evidence"] == request["request_text"]
        return {"blocking_question_indexes": list(range(len(proposals))),
                "additional_blocking_questions": [
                    {"missing_field": key, "question": question, "reason": "Missing from request"}
                    for key, question in extras.items()],
                "reason": "Awaiting user input"}

    monkeypatch.setattr(pipeline_model_calls, "_run_schema_validated_agent_once", review)
    result = asyncio.run(pipeline._review_request_clarifications_if_needed(
        request["request_text"], plan, source_artifacts=[]))
    assert plan == before
    assert result["status"] == "need_clarification"
    return result


@pytest.mark.parametrize("field", ["context.structured_goal.species_targets",
                                    "context.structured_goal.species", "evaluation_context_missing"])
def test_missing_source_precedes_its_metadata_and_rechecks_on_arrival(tmp_path, monkeypatch, field):
    path = tmp_path / "measurements.tsv"
    request = envelope(path, dual=True)
    request["tasks"].append({"task_id": "report", "task_type": "build_composite_report",
                             "depends_on": ["work", "read"], "context": {}})
    attach = "Please supply measurements.tsv."
    extra = {field: "Which reference should I use?"}
    first = review_questions(monkeypatch, request, [attach], extra)
    assert first["questions"] == [attach]
    assert not first.get("clarification_requirements")
    path.write_text("row\tvalue\nexample\t1\n")
    next_step = review_questions(monkeypatch, request, [], extra)
    assert next_step["questions"] == list(extra.values())
    assert [x["missing_field"] for x in next_step["clarification_requirements"]] == [field]


@pytest.mark.parametrize("reason", ["optional", "other_task", "report_without_dependency",
                                     "file_question_absent", "other_field"])
def test_unrelated_or_unsupported_questions_are_not_hidden(tmp_path, monkeypatch, reason):
    request = envelope(tmp_path / "readings.tsv", required=reason != "optional")
    if reason == "other_task":
        request["tasks"].append({"task_id": "separate", "task_type": "evaluate_existing_aso_set",
                                 "context": {"provided_asos": ["AATTCCGG"]}})
    elif reason == "report_without_dependency":
        request["tasks"].append({"task_id": "other", "task_type": "build_composite_report",
                                 "context": {}})
    proposals = ["What output format?"] if reason == "file_question_absent" else ["Upload readings.tsv."]
    key = "output_format" if reason == "other_field" else "context.structured_goal.species"
    result = review_questions(monkeypatch, request, proposals, {key: "Another required choice?"})
    assert result["questions"] == [*proposals, "Another required choice?"]


@pytest.mark.parametrize("variant", ["partial", "same_basename", "different_path", "undeclared",
                                     "orphan", "all_requested"])
def test_only_unambiguous_requests_for_all_declared_sources_allow_deferral(tmp_path, variant):
    from aso_agents.file_clarification import deferred_source_questions
    paths = [tmp_path / "batch-1" / "input.tsv", tmp_path / "batch-2" / "input.tsv"]
    request = envelope(paths[0], extra={"provided_aso_files": list(map(str, paths))})
    summary = pipeline._compact_request_execution_validation(request)
    assert set(summary["tasks"]["work"]["unavailable_input_paths"]) == set(map(str, paths))
    original = "Read " + " and ".join(map(str, paths))
    ask = "Please attach " + ", ".join(map(str, paths)) + "."
    if variant == "partial":
        ask = f"Supply {paths[0]}."
    if variant == "same_basename":
        ask = "Please upload input.tsv."
    if variant == "different_path":
        ask = ask.replace("input.tsv", "input.tsv.old")
    if variant == "undeclared":
        original += ".old"
    if variant == "orphan":
        summary["orphan_blocked_task_ids"] = ["unresolved"]
    added = [{"missing_field": "evaluation_context_missing"}, {"missing_field": "output_format"}]
    assert deferred_source_questions(summary, original, [ask], added) == (
        {0} if variant == "all_requested" else set())
