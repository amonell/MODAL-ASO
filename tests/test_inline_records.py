"""Preserve real sources while distinguishing citations from input files."""
from copy import deepcopy
import json

import pytest

from aso_agents import pipeline_tools as pt

from aso_agents.pipeline import clarifications as pipeline_clarifications
from aso_agents.pipeline import goal_audit as pipeline_goal_audit
from aso_agents.pipeline import model_calls as pipeline_model_calls
from aso_agents.pipeline import request_tools as pipeline_request_tools
from aso_agents.pipeline import runtime as pipeline_runtime

QUESTION = "What does Note-27 say about Wednesday? Use only the pasted records."
ROWS = "Note-27 | log:station/v3 | The station was closed.\nNote-3 | other | It rained on Thursday."
TEXT = QUESTION + "\n\n" + ROWS
REF = {"artifact_type": "reference_record", "path": "Note-27", "label": "Daily log", "required": True}


def plan(text=TEXT, refs=(REF,), operation="read_records"):
    context = {"artifact_operation": operation}
    if refs is not None:
        context["artifact_refs"] = deepcopy(list(refs))
    raw = {
        "schema_version": "v3",
        "request_mode": "single_task",
        "request_summary": "Read Wednesday's note",
        "workflow_name": "analyze_artifact",
        "request_classifications": ["weather", "analyze_artifact"],
        "tasks": [
            {
                "task_id": "interpret",
                "task_type": "analyze_artifact",
                "label": "Read the note",
                "native": True,
                "can_run_in_parallel": False,
                "context": context,
            }
        ],
        "final_outputs": [{"kind": "answer", "label": "One sentence", "task_id": "interpret"}],
        "response_mode": "answer",
        "requires_execution": True,
        "assumptions": ["Dates are local."],
    }
    return pt._build_request_envelope(
        request_text=text,
        request_id="question",
        structured_goal=None,
        raw_envelope=raw,
        finalize_design_contract=False,
    )


def repair(env, **kwargs):
    original = deepcopy(env)
    result = pt._repair_request_envelope_if_needed(
        request_text=env["request_text"],
        run_dir="",
        structured_goal=None,
        request_envelope=env,
        qa_history=kwargs.pop("qa_history", []),
        **kwargs
    )
    assert env == original
    return result


@pytest.mark.parametrize(
    "refs,operation",
    [
        ((REF,), "read_records"),
        (None, "read_records"),
        ((), "read_records"),
        ((dict(REF, path="Note-27 | log:station/v3"),), "read_records"),
        ((dict(REF, artifact_type="reference_packet_record"),), "rank_candidates"),
    ],
)
def test_question_keeps_audit_original_text_output_and_task_id(monkeypatch, refs, operation):
    env = plan(refs=refs, operation=operation)
    assert pt._request_envelope_validation_issues(env) == [
        "artifact_refs_unavailable" if refs else "artifact_refs_missing"
    ]
    seen = []

    def audit(prompt):
        seen.append(pt._goal_audit_protocol_payload(prompt)["current_request_envelope"])
        return {"status": "valid", "patches": []}

    monkeypatch.setattr(pipeline_goal_audit, "_run_goal_audit_sync", audit)
    monkeypatch.setattr(pipeline_goal_audit, "_run_goal_validation_issue_localization_sync", unexpected)
    result = repair(env, semantic_audit=True)
    assert result["status"] == "ready"
    revised = result["request_envelope"]
    assert len(seen) == 1 and seen[0]["workflow_name"] == "answer_question"
    assert revised["request_text"] == TEXT == seen[0]["request_text"]
    assert revised["tasks"][0]["task_id"] == "interpret"
    assert revised["tasks"][0]["task_type"] == "answer_question"
    assert revised["requires_execution"] is False
    assert revised["final_outputs"] == env["final_outputs"]
    assert revised["request_classifications"] == ["weather", "answer_question"]
    assert revised["assumptions"][0] == "Dates are local."
    assert "Note-27" in revised["assumptions"][-1]
    assert not pt._request_envelope_validation_issues(revised)
    assert not pt._analysis_local_inputs(revised["tasks"][0]["context"])
    assert repair(revised)["request_envelope"] == revised


def unexpected(*args, **kw):
    pytest.fail(
        "A self-contained reading question should not request local files, external tools or the web"
    )


@pytest.mark.parametrize(
    "text",
    [
        TEXT,
        TEXT.replace(" | ", "\t"),
        TEXT.replace(
            QUESTION,
            "Using only these records, what happened in Note-27? No imports or tools are needed.",
        ),
        TEXT.replace(
            QUESTION,
            "From only the following reference packet, explain Note-27. No export is requested.",
        ),
    ],
)
def test_full_pasted_text_reaches_answer_tool_without_a_lookup(tmp_path, monkeypatch, text):
    result = repair(plan(text))
    assert result["status"] == "ready"
    state = {
        "request": text,
        "run_dir": str(tmp_path),
        "status": "request_parsed_ready",
        "phase": "request_parsed_ready",
        "request_envelope": result["request_envelope"],
        "clarification": {},
        "pending_questions": [],
        "clarification_qa_history": [],
    }
    pt._ensure_v2_request_metadata(state)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(state))
    seen = []

    def answer(payload):
        seen.append(payload["request_text"])
        assert not payload["task_context"].get("artifact_refs")
        return {"answer_summary": "Closed (Note-27).", "markdown": "Closed (Note-27)."}

    monkeypatch.setattr(pipeline_request_tools, "_run_workbench_response_sync", answer)
    monkeypatch.setattr(pipeline_model_calls, '_run_answer_web_retrieval', unexpected)
    monkeypatch.setattr(pipeline_request_tools, '_execute_sandbox_analysis', unexpected)
    monkeypatch.setattr(pipeline_request_tools, 'tool_analyze_artifact', unexpected)
    assert pt.tool_answer_question(str(path))["status"] == "ok"
    # The response builder appends the task label to a single-task request.
    assert seen == [text + "\nRead the note"]


@pytest.mark.parametrize(
    "text",
    [
        QUESTION,
        TEXT.replace("only ", ""),
        TEXT.replace("Note-27", "Note-277", 1),
        TEXT + "\nNote-27 | duplicate",
        TEXT + "\nnote-27 | case collision",
        TEXT.replace(ROWS, "Note-27 | "),
        TEXT + "\nAlso check the saved report.",
        TEXT.replace("What", "Read ./x too. What"),
        TEXT.replace("What", "Check x.pdf. What"),
        TEXT.replace("What", "Open the attached file Note-27. What"),
        TEXT.replace("What", "Rank the days. What"),
        TEXT.replace("What", "Run code too. What"),
        TEXT.replace("What", "Calculate the mean. What"),
        TEXT.replace("What", "Save a copy. What"),
        TEXT.replace("What", "No export is requested. Consult the file too. What"),
    ],
)
def test_no_source_substitution_for_ambiguous_or_additional_work(text):
    result = repair(plan(text))
    assert result["status"] == "need_clarification"


@pytest.mark.parametrize(
    "ref",
    [
        dict(REF, artifact_type="file"),
        dict(REF, path="Note-2"),
        dict(REF, path="Note-27 | different"),
        dict(REF, path="note-27"),
        dict(REF, path="./Note-27"),
        dict(REF, run_dir="/other"),
        dict(REF, ref="Note-27.csv"),
        dict(REF, path="Note-27 | log:station/v3 | extra"),
        {"path": "Note-27"},
        "Note-27",
    ],
)
def test_preserve_ambiguous_and_real_reference_types(ref):
    assert repair(plan(refs=(ref,)))["status"] == "need_clarification"


def test_explicit_file_composite_outputs_and_clarifications_take_priority(tmp_path, monkeypatch):
    missing = tmp_path / "missing.csv"
    mixed = plan(refs=(REF, {"path": str(missing), "required": True}))
    result = repair(mixed)
    assert result["status"] == "need_clarification" and str(missing) in str(result["questions"])
    assert (
        repair(plan(), qa_history=[{"question": "Which attachment?", "answer": "Note-27"}])["status"]
        == "need_clarification"
    )
    for change in ("context", "output", "dependency", "other_task", "default", "top_level", "blocked"):
        env = plan()
        if change == "context":
            env["tasks"][0]["context"]["web_retrieval"] = {"needed": True}
        elif change == "output":
            env["final_outputs"][0]["path"] = str(tmp_path / "output.csv")
        elif change == "dependency":
            env["tasks"][0]["depends_on"] = ["previous"]
        elif change == "other_task":
            env["tasks"].append(dict(env["tasks"][0], task_id="other"))
        elif change == "default":
            env["default_context"] = {"artifact_refs": [{"path": str(missing)}]}
        elif change == "top_level":
            env["artifact_refs"] = [{"path": str(missing)}]
        else:
            env["blocked_tasks"] = [{"task_id": "interpret", "reason": "Missing source"}]
        assert repair(env)["status"] == "need_clarification", change

    monkeypatch.setattr(pipeline_runtime, "_repo_root", lambda: tmp_path)
    (tmp_path / "Note-27").write_text("real source")
    result = repair(plan())
    assert result["status"] == "ready"
    assert result["request_envelope"]["tasks"][0]["task_type"] == "analyze_artifact"


def test_semantic_audit_can_still_stop_or_correct_the_proposal(monkeypatch):
    monkeypatch.setattr(
        pipeline_goal_audit,
        "_run_goal_audit_sync",
        lambda prompt: {"status": "model_failure", "reason": "audit interrupted"},
    )
    assert repair(plan(), semantic_audit=True) == {
        "status": "model_failure",
        "reason": "audit interrupted",
    }


@pytest.mark.parametrize(
    "text",
    [
        "Use only these records. Which one is missing?\nrecords | label | detail",
        "What did Note-27 say? Do not use only the pasted records.\n" + ROWS,
        "What did Note-27 say? Use only the pasted records. Please also open Note-27.\n" + ROWS,
        "What did Note-27 say? Use only the pasted records. See attached record.\n" + ROWS,
    ],
)
def test_absent_reference_needs_a_positive_match_to_an_explicit_record(text):
    assert repair(plan(text, None))["status"] == "need_clarification"


def test_two_named_records_must_both_match():
    question = "Use only the supplied notes. Compare Note-27 with Note-3.\n" + ROWS
    refs = (REF, dict(REF, path="Note-3"))
    assert repair(plan(question, refs))["status"] == "ready"
    assert (
        repair(plan(question.replace("Note-3 | other", "Other | log"), refs))["status"]
        == "need_clarification"
    )


def test_instructions_cover_planning_review_and_audit():
    from aso_agents.request_workbench_agent import (
        request_workbench_agent,
        request_graph_review_agent,
        goal_contract_audit_agent,
    )

    for agent in [request_workbench_agent, request_graph_review_agent, goal_contract_audit_agent]:
        assert "records pasted into the request" in agent.instructions
        assert "Preserve separately requested files" in agent.instructions


def test_repaired_route_survives_controller_save_and_reload(tmp_path, monkeypatch):
    original = plan()

    def parsed(*args, **kwargs):
        return {"status": "ready", "questions": [], "request_envelope": deepcopy(original)}

    monkeypatch.setattr(pipeline_clarifications, "_request_parse_output_from_envelope_preseed", parsed)
    monkeypatch.setattr(pipeline_goal_audit, "_run_goal_validation_issue_localization_sync", unexpected)
    monkeypatch.setattr(pipeline_goal_audit, "_run_goal_audit_sync", lambda prompt: {"status": "valid", "patches": []})
    directory = tmp_path / "run"
    directory.mkdir()
    path = tmp_path / "controller.json"
    path.write_text(
        json.dumps(
            {
                "version": "2",
                "status": "initialized",
                "phase": "initialized",
                "request": TEXT,
                "run_dir": str(directory),
                "flags": {"skip_ensembl_check": True},
                "last_error": None,
                "pending_questions": [],
                "clarification": {"isoform_scope_confirmed": False},
                "clarification_qa_history": [],
                "force_rerun_stages": [],
                "events": [],
                "artifacts": {},
            }
        )
    )
    result = pt.tool_parse_goal_request(str(path))
    assert result["status"] == "ok", result
    state = pt._load_state(result["state_path"])
    assert state["status"] == "request_parsed_ready" and not state["pending_questions"]
    for key in ("request_envelope", "canonical_request_envelope"):
        saved = state[key]
        assert saved["workflow_name"] == "answer_question"
        assert saved["request_text"] == TEXT
        assert saved["tasks"][0]["task_type"] == "answer_question"
        assert not pt._analysis_local_inputs(saved["tasks"][0]["context"])
    assert original["tasks"][0]["context"]["artifact_refs"] == [REF]
