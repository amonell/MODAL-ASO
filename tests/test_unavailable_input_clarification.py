"""Distinguish a failed input check here from the existence of a user's files elsewhere."""
import pytest
from aso_agents import pipeline_tools as pipeline
from test_required_candidate_files import review_questions


def inputs(*paths):
    return {
        "schema_version": "v3",
        "request_text": "Summarize " + " and ".join(f'"{path}"' for path in paths) + ".",
        "tasks": [
            {
                "task_id": "analysis",
                "task_type": "sandbox_analysis",
                "context": {"artifact_refs": [{"path": str(path)} for path in paths]},
            }
        ],
    }


def test_clarification_reports_access_and_preserves_the_request(tmp_path, monkeypatch):
    path = tmp_path / "observations one.tsv"
    request = inputs(path)
    response = review_questions(
        monkeypatch,
        request,
        [],
        {"artifact_refs_unavailable": f"File {path.name} does not exist. What is the correct filename?"},
    )
    (item,) = response["clarification_requirements"]
    assert item["question"] == response["questions"][0]
    assert "does not exist" not in str(response) and "access" in item["question"]
    assert "path" in item["question"] and "upload" in item["question"].lower()
    assert path.name in item["question"] and "available" in item["reason"]
    assert item["missing_field"] == "artifact_refs_unavailable"
    assert response["request_envelope"] == request
    assert "available" in response["reason"]


@pytest.mark.parametrize("kind", ["unused", "unbound", "independent", "present"])
def test_avoid_rewriting_unbound_questions_or_unrelated_decisions(tmp_path, monkeypatch, kind):
    file = tmp_path / "needed.tsv"
    request = inputs(file)
    if kind == "present":
        file.write_text("measurement\n1\n")
    if kind == "unbound":
        request["request_text"] = "Summarize my results."
    key = "output_path" if kind == "independent" else "artifact_refs_unavailable"
    text = (
        "Do you have another file instead of "
        + ("unrelated.tsv" if kind == "unused" else file.name)
        + "?"
    )
    assert review_questions(monkeypatch, request, [], {key: text})["questions"] == [text]


def test_access_issue_leaves_unrelated_instructions_alone(tmp_path, monkeypatch):
    file = tmp_path / "values.csv"
    request = inputs(file)
    other = "Which column contains the control?"
    result = review_questions(
        monkeypatch, request, [other], {"artifact_refs_unavailable": "Missing values.csv"}
    )
    assert result["questions"][0] == other and "access" in result["questions"][1]
    assert result["reason"] == "Awaiting user input"


def test_shared_basename_uses_identifying_paths_and_covers_each_required_source(tmp_path, monkeypatch):
    first, second = (tmp_path / part / "shared.csv" for part in ("one", "two"))
    request = inputs(first, second)
    result = review_questions(
        monkeypatch, request, [], {"artifact_refs_unavailable": "Please provide shared.csv."}
    )
    questions = result["questions"]
    assert len(questions) == 1
    assert all(str(path) in questions[0] for path in (first, second))
    assert (
        pipeline._merge_validation_questions_into_intake(
            questions, pipeline._request_validation_summary(request)
        )
        == questions
    )


def test_existing_namesake_is_not_requested_again(tmp_path, monkeypatch):
    missing, present = (tmp_path / part / "shared.csv" for part in ("one", "two"))
    present.parent.mkdir()
    present.write_text("value\n3\n")
    request = inputs(missing, present)
    result = review_questions(
        monkeypatch, request, [], {"artifact_refs_unavailable": "Please provide shared.csv."}
    )
    assert str(missing) in result["questions"][0] and str(present) not in result["questions"][0]


def test_validation_and_execution_wording_concerns_access_only(tmp_path):
    files = [tmp_path / f"reference_{i}.csv" for i in range(5)]
    for refs in ([], files):
        question = pipeline._missing_artifact_refs_question(refs)
        assert "access" in question and "does not exist" not in question
        assert "path" in question and all(str(path) in question for path in refs)
    files[0].write_text("now available")
    assert pipeline._missing_artifact_refs_question(files) == question
