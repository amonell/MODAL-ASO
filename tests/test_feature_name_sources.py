"""Keep the sources of draft labels distinct from the user's instructions."""
from copy import deepcopy

import pytest

from aso_agents import pipeline_tools as pipeline

from aso_agents.pipeline import references as pipeline_references


def audit(goal, sources, scope=None):
    envelope = {"tasks": [{"task_id": "one", "task_type": "design_new_asos",
                           "context": {"structured_goal": goal}}]}
    expected = deepcopy((envelope, sources))
    prompt = pipeline._goal_audit_prompt(
        request_envelope=envelope, validation_issues=[], issue_records=[],
        evidence_sources=sources, semantic_audit=True, semantic_scope_pointers=scope,
    )
    result = pipeline._goal_audit_protocol_payload(prompt)
    assert (envelope, sources) == expected
    assert result["current_request_envelope"] == envelope
    return result


ROOT = "/tasks/0/context/structured_goal"
FIELD = ROOT + "/design_programs/0/region_constraints/0/splice_relative_window/feature_name"


def proposed(name):
    return {"design_programs": [{"program_id": "one", "notes": name,
                                "region_constraints": [{"source_type": "splice_relative_window",
                                                        "splice_relative_window": {"feature_name": name}}]}]}


def test_audit_points_out_a_label_introduced_by_the_plan_without_changing_the_plan():
    evidence = pipeline._goal_audit_evidence_sources("Please choose the location yourself.", [])
    result = audit(proposed("Example A"), evidence)
    assert result["feature_name_mentions"] == {FIELD: []}
    source, = result["evidence_sources"]
    assert {key: source[key] for key in evidence[0]} == evidence[0]


def test_match_source_by_words_and_keep_questions_and_references_separate():
    evidence = pipeline._goal_audit_evidence_sources("Do not assume Sample 12.", [
        {"question": "Did you mean Sample 1?", "answer": "Use SAMPLE   1."},
        {"question": "What else?", "answer": "Sample 1", "answer_source": "controller"},
    ])
    evidence.append({"kind": "declared_task_artifact", "evidence_id": "artifact.2", "text": "Sample 1"})
    result = audit(proposed("Sample 1"), evidence)
    assert result["feature_name_mentions"] == {FIELD: ["clarification.0.answer"]}
    changed = audit(proposed("Sample 12"), evidence)
    assert changed["feature_name_mentions"] == {FIELD: ["request"]}


def test_does_not_add_evidence_fields_to_an_unrelated_review():
    sources = pipeline._goal_audit_evidence_sources("A question.", [])
    assert "feature_name_mentions" not in audit({}, sources)
    assert "feature_name_mentions" not in audit(proposed("Sample 1"), sources, [ROOT + "/delivery"])
    scoped = audit(proposed("Sample 1"), sources, [ROOT + "/design_programs/0/region_constraints"])
    assert scoped["feature_name_mentions"] == {FIELD: []}


def test_review_records_use_only_the_callers_words(monkeypatch):
    records = [{"record_index": 0, "requested_target": {"feature_name": "Label A"}},
               {"record_index": 1, "requested_target": {"feature_name": "Label B"}},
               {"record_index": 2, "requested_target": {"feature_name": "Label C"}},
               {"record_index": 3, "requested_target": {}}]
    monkeypatch.setattr(pipeline_references, "_compact_resolved_target_materialization_records", lambda g: records)
    state = {"request": "Keep Label A.", "clarification_qa_history": [
        {"question": "Which label?", "answer": "Label B", "answer_source": "external_user"},
        {"question": "Use Label C?", "answer": "Label C", "answer_source": "controller"}]}
    result = pipeline._resolved_target_consistency_review_payload(state=state, structured_goal={})
    assert result["feature_name_mentions"] == {
        "/materialization_records/0/requested_target/feature_name": ["request"],
        "/materialization_records/1/requested_target/feature_name": ["clarification.0.answer"],
        "/materialization_records/2/requested_target/feature_name": [],
    }
    assert result["materialization_records"] == records
    assert not result["authoritative_resolution_evidence"]["transcript_features"]


@pytest.mark.parametrize("agent", [pipeline.resolved_target_consistency_agent,
                                    pipeline.resolved_target_consistency_verification_agent,
                                    pipeline.resolved_target_consistency_adjudication_agent])
def test_reviewers_check_the_proposal_without_attributing_it_to_the_user(agent):
    assert "feature_name_mentions" in agent.instructions
    assert "as typed request evidence" not in agent.instructions
    assert "exon_nomenclature_resolutions" in agent.instructions


def test_no_source_hint_does_not_change_a_verdict_or_expand_an_unrelated_scope():
    from aso_agents.feature_name_sources import feature_question_context

    payload = {
        "materialization_records": [{}, {}],
        "feature_name_mentions": {"/materialization_records/1/requested_target/feature_name": []},
    }
    posted = {"contradiction_record_indexes": [1], "status": "needs_clarification"}
    original = deepcopy((payload, posted))
    assert "did not find the exact name" in feature_question_context(payload, posted)
    assert (payload, posted) == original
    assert "exact name" not in feature_question_context(payload, {"contradiction_record_indexes": [0]})
    payload["feature_name_mentions"]["/materialization_records/1/requested_target/feature_name"] = ["request"]
    assert "exact name" not in feature_question_context(payload, posted)


@pytest.mark.parametrize("task", [{}, {"context": {}}, {"context": None}, {"context": {"structured_goal": None}}])
def test_incomplete_task_does_not_require_a_name(task):
    from aso_agents.feature_name_sources import draft_mentions

    obj = {"current_request_envelope": {"tasks": [task]}, "evidence_sources": [],
           "design_goal_locations": [{"task_index": 0, "json_pointer": ROOT}]}
    assert draft_mentions(obj) == {}


def test_focus_on_target_names_and_ignore_unrelated_metadata_or_embedded_files():
    evidence = pipeline._goal_audit_evidence_sources("Use the first example.", [])
    goal = proposed("Alpha")
    goal["evaluation_targets"] = [{"splice_relative_window": {"feature_name": "Beta"}}]
    goal["region_constraints"] = [{"source_type": "transcript_feature", "feature_name": "cds"}]
    goal["attachments"] = [{"feature_name": "A column in a different file"}]
    goal["design_programs"][0]["region_constraints"][0]["rows"] = [{"feature_name": "Old annotation"}]
    assert audit(goal, evidence)["feature_name_mentions"] == {
        FIELD: [], ROOT + "/evaluation_targets/0/splice_relative_window/feature_name": [],
        ROOT + "/region_constraints/0/feature_name": [],
    }


def test_scoped_audit_marks_only_the_requested_field_across_repeated_programs():
    goal = proposed("Name A")
    goal["design_programs"].append({**goal["design_programs"][0], "program_id": "other"})
    second = FIELD.replace("/design_programs/0", "/design_programs/1")
    result = audit(goal, pipeline._goal_audit_evidence_sources("Name A", []), [second])
    assert result["feature_name_mentions"] == {second: ["request"]}
