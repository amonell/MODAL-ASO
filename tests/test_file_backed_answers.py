"""Run file-backed question and analysis tools against data outside the intake preview."""
import csv
import json
from pathlib import Path
from textwrap import dedent

import pytest

from aso_agents import pipeline_tools as pipeline

from aso_agents.pipeline import model_calls as pipeline_model_calls
from aso_agents.pipeline import request_tools as pipeline_request_tools
from aso_agents.pipeline import tasks as pipeline_tasks


ROUTES = {
    "answer_question": (pipeline.tool_answer_question, "answer_question"),
    "analyze_artifact": (pipeline.tool_analyze_artifact, "artifact_analysis"),
    "sandbox_analysis": (pipeline.tool_run_sandbox_analysis, "sandbox_analysis"),
}


def make_task(tmp_path, kind, request, refs, *, context=None, outputs=()):
    task = {"task_id": "inspect", "task_type": kind, "label": request, "native": True,
            "context": {"artifact_refs": refs, **(context or {})}}
    raw = {"schema_version": "v3", "request_mode": "single_task", "request_text": request,
           "tasks": [task], "final_outputs": list(outputs)}
    envelope = pipeline._build_request_envelope(request_text=request, request_id="lookup",
                                                structured_goal={}, raw_envelope=raw)
    state = {"request": request, "run_dir": str(tmp_path), "status": "request_parsed_ready",
             "phase": "request_parsed_ready", "request_envelope": envelope, "clarification": {},
             "pending_questions": [], "clarification_qa_history": []}
    pipeline._ensure_v2_request_metadata(state)
    path = tmp_path / "state.json"
    path.write_text(json.dumps(state))
    return path, envelope


def test_question_uses_installed_field_meanings_without_an_external_lookup(tmp_path, monkeypatch):
    from aso_agents.reporting_contracts import report_field_definitions

    request = "How do I interpret a locus count in a saved report?"
    state, _ = make_task(tmp_path, "answer_question", request, [],
                         context={"installed_report_definitions": {"spoof": "from the user"}})
    calls = []

    def answer(payload):
        calls.append(payload["installed_report_definitions"])
        return {"answer_summary": "The unit here is loci.", "markdown": "The unit here is loci."}

    monkeypatch.setattr(pipeline_request_tools, "_run_workbench_response_sync", answer)
    monkeypatch.setattr(pipeline_model_calls, "_run_answer_web_retrieval", lambda **kw: pytest.fail("web search"))
    assert pipeline.tool_answer_question(str(state))["status"] == "ok"
    assert calls == [report_field_definitions()]
    calls[0].clear()
    assert "off_target_exact_count_unit" in report_field_definitions()["Off-target counts"]


def test_question_forwards_only_active_user_answers_to_writer(tmp_path, monkeypatch):
    original = "Count the finished entries. Ask me first about the labels."
    path, _ = make_task(tmp_path, "answer_question", original, [])
    state = json.loads(path.read_text())
    reply = dict(question="Which label means finished?", answer="Use green.", answer_source="external_user")
    state["clarification_qa_history"] = [
        dict(reply, answer="Old mapping"), dict(reply, answer=original, request_effect="replace"),
        dict(reply, answer="Controller guess", answer_source="controller"), reply,
    ]
    state["clarification_history"] = [
        {"answers": [dict(reply, answer=value)]} for value in ("Old mapping", original, "Use green.")
    ]
    path.write_text(json.dumps(state))
    calls = []

    def answer(payload):
        calls.append(payload)
        return {"answer_summary": "One entry.", "markdown": "One entry."}

    monkeypatch.setattr(pipeline_request_tools, "_run_workbench_response_sync", answer)
    assert pipeline.tool_answer_question(str(path))["status"] == "ok"
    assert calls[0]["request_text"] == original
    assert calls[0]["clarification_history"] == [reply]


def test_inline_report_instructions_preserve_separate_exports():
    from aso_agents.request_workbench_agent import request_workbench_agent
    instructions = request_workbench_agent.instructions
    assert "Never invent a second report file" in instructions
    assert "Preserve separately requested files" in instructions


def test_public_report_guide_and_installed_field_definitions_agree():
    from aso_agents.reporting_contracts import report_field_definitions

    guide = Path(__file__).resolve().parents[1] / "docs" / "outputs.md"
    text = guide.read_text(encoding="utf-8").split("## How to read report fields\n")[1]
    for title, meaning in report_field_definitions().items():
        assert f"### {title}\n\n{meaning}\n" in text


def test_execution_and_result_availability_are_distinct_in_every_report_role():
    from aso_agents.report_explainer_agent import report_explainer_agent
    from aso_agents.reporting_contracts import MISSING_RESULT_RULE, report_field_definitions
    from aso_agents.sandbox_analysis_agent import analysis_contract_review_agent, sandbox_analysis_agent
    from aso_agents.workbench_response_agent import evaluation_evidence_audit_agent, workbench_response_agent

    definition = report_field_definitions()["Missing and numeric values"]
    assert MISSING_RESULT_RULE in definition
    assert "result can still be missing" in MISSING_RESULT_RULE
    assert "skipped or not evaluated means that check was not performed" in MISSING_RESULT_RULE
    assert "status and reason for that same check" in MISSING_RESULT_RULE
    assert "reported zero is a numeric result" in definition
    for role in (workbench_response_agent, report_explainer_agent, evaluation_evidence_audit_agent,
                 sandbox_analysis_agent, analysis_contract_review_agent):
        assert MISSING_RESULT_RULE in role.instructions


def test_required_web_evidence_still_blocks_answer_when_missing(tmp_path, monkeypatch):
    request = "Look up the current external guidance and cite the official source."
    state, _ = make_task(tmp_path, "answer_question", request, [],
                         context={"web_retrieval": {"needed": True, "required": True}})
    monkeypatch.setattr(pipeline_request_tools, "_run_workbench_response_sync", lambda *_: pytest.fail("answer"))
    monkeypatch.setattr(pipeline_model_calls, "_run_answer_web_retrieval",
                        lambda **kw: {"used": True, "required": True, "success": False})
    result = pipeline.tool_answer_question(str(state))
    assert result["needs_user_input"] is True


@pytest.mark.parametrize("kind", ROUTES)
@pytest.mark.parametrize("last", [0, 913])
def test_lookup_reads_final_row_and_keeps_response_contract(tmp_path, monkeypatch, kind, last):
    table = tmp_path / "wide readings.tsv"
    with table.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["sample", "signal", "notes"])
        for index, signal in enumerate([18, 30, 21, 19, 222, 10, last], 1):
            writer.writerow([index, signal, "observation details " * 350])
    original = table.read_bytes()
    request = "Looking at this spreadsheet, give the count of readings and the last recorded signal."
    state, _ = make_task(tmp_path, kind, request, [{"path": str(table)}],
                         context={"artifact_operation": "read_records"} if kind == "analyze_artifact" else {})

    def generate(payload):
        declared = payload["declared_inputs"]
        assert payload["request_text"] == request
        assert payload["require_tabular_report_views"] == (kind == "sandbox_analysis")
        assert str(table) in [item["path"] for item in declared["artifact_refs"]]
        if kind != "sandbox_analysis":
            assert "observation details" not in json.dumps(declared)
            assert declared["input_tables"][0]["columns"] == ["sample", "signal", "notes"]
        return {"python_code": dedent("""
            import csv
            import json
            from pathlib import Path

            manifest = json.loads(Path("declared_inputs.json").read_text())
            path = Path(manifest["artifact_refs"][0]["path"])
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter=chr(9)))
            count, last = len(rows), int(rows[-1]["signal"])
            Path("sandbox_result.json").write_text(json.dumps({"count": count, "last": last}))
            Path("sandbox_summary.md").write_text(f"Readings: {count}. Last signal: {last}.")
        """)}

    monkeypatch.setattr(pipeline_request_tools, "_run_sandbox_analysis_sync", generate)
    monkeypatch.setattr(pipeline_request_tools, "_run_analysis_contract_review_sync", lambda _: {})
    monkeypatch.setattr(pipeline_request_tools, "_run_workbench_response_sync", lambda *_: pytest.fail("preview-only response"))
    tool, basename = ROUTES[kind]
    result = tool(str(state))
    assert result["status"] == "ok", result
    assert (tmp_path / "report.md").read_text().strip() == f"Readings: 7. Last signal: {last}."
    response = json.loads(next(tmp_path.rglob(basename + ".json")).read_text())
    assert response["sandbox_result"]["count"] == 7
    assert response["sandbox_result"]["last"] == last
    saved = json.loads(state.read_text())
    assert saved["task_statuses"]["inspect"]["status"] == "completed"
    assert table.read_bytes() == original
    table.unlink()
    assert "inspect" not in pipeline._load_state(str(state))["blocked_task_ids"]
    saved.update(status="completed", phase="pipeline_complete", last_tool="inspect_run_outputs", integrity={"ok": True})
    assert pipeline._derive_next_actions(saved)["terminal_status"] == "run_complete"


@pytest.mark.parametrize("kind", ROUTES)
def test_required_optional_and_disappearing_files(tmp_path, kind, monkeypatch):
    table = tmp_path / "first.csv"
    table.write_text("value\n0\n")
    missing = tmp_path / "second.csv"
    refs = [{"path": str(table)}, {"path": str(missing)}, {"path": "https://example.org/source"}]
    request = "Compare the readings in both files."
    state, envelope = make_task(tmp_path, kind, request, refs)
    validation = pipeline._request_validation_summary(envelope)
    assert "inspect" in validation["blocked_task_ids"]
    assert str(missing) in str(validation["clarification_queue"])
    missing.write_text("value\n")
    state, envelope = make_task(tmp_path, kind, request, refs)
    assert not pipeline._request_validation_summary(envelope)["blocked_task_ids"]
    scope = pipeline._task_scoped_child_preseed_envelope

    def remove_after_planning(*args):
        scoped = scope(*args)
        if missing.exists():
            missing.unlink()
        return scoped

    monkeypatch.setattr(pipeline_tasks, "_task_scoped_child_preseed_envelope", remove_after_planning)
    monkeypatch.setattr(pipeline_request_tools, "_run_sandbox_analysis_sync", lambda *_: pytest.fail("Missing input"))
    result = ROUTES[kind][0](str(state))
    saved = json.loads(state.read_text())
    # Both planning and execution route to clarification when the file disappears.
    assert "inspect" in pipeline._request_validation_summary(saved["request_envelope"])["blocked_task_ids"]
    assert str(missing) in str(result) or str(missing) in str(saved["pending_questions"])
    assert saved["task_statuses"]["inspect"]["status"] != "completed"
    refs[1]["required"] = False
    _, envelope = make_task(tmp_path, kind, "Use the second file if available.", refs)
    assert not pipeline._request_validation_summary(envelope)["blocked_task_ids"]


@pytest.mark.parametrize("retry", [False, True])
def test_clarification_withholds_partial_export_and_restores_prior_delivery(tmp_path, monkeypatch, retry):
    source = tmp_path / "measurement.csv"
    source.write_text("channel_a,channel_b\n1,2\n")
    target = tmp_path / "calculated.csv"
    target.write_text("prior delivery\n")
    state, _ = make_task(tmp_path, "sandbox_analysis", "Export the requested signal.", [{"path": str(source)}],
                         outputs=[{"task_id": "inspect", "kind": "file", "format": "csv", "path": str(target)}])
    question = "Which channel contains the signal?"
    outcome = {"status": "needs_input", "question": question, "reason": "Two signal channels are present."}

    def generate(payload):
        guard = 'raise ValueError("retry calculation")' if retry and "execution_repair" not in payload else ""
        return {"python_code": dedent(f"""
            from pathlib import Path
            Path({str(target)!r}).write_text("partial export")
            {guard}
            Path("sandbox_result.json").write_text({json.dumps({"request_outcome": outcome})!r})
            Path("sandbox_summary.md").write_text({question!r})
        """)}

    monkeypatch.setattr(pipeline_request_tools, "_run_sandbox_analysis_sync", generate)
    result = pipeline.tool_run_sandbox_analysis(str(state))
    saved = json.loads(state.read_text())
    assert question in saved["pending_questions"], result
    assert saved["task_statuses"]["inspect"]["status"] != "completed"
    assert target.read_text() == "prior delivery\n"
    receipts = sorted(tmp_path.rglob("execution.json"))
    assert len(receipts) == (2 if retry else 1)
    assert json.loads(receipts[-1].read_text())["status"] == "needs_input"


def test_file_backed_answer_retains_external_evidence(tmp_path, monkeypatch):
    source = tmp_path / "counts.csv"
    source.write_text("value\n0\n5\n")
    request = "Count my records and cite the supplied source for the definition."
    state, _ = make_task(tmp_path, "answer_question", request, [{"path": str(source)}],
                         context={"web_retrieval": {"needed": True, "required": True,
                                                    "queries": ["official definition"]}})
    evidence = {"used": True, "required": True, "success": True,
                "sources": [{"url": "https://example.org/definition", "title": "Recorded definition"}]}
    monkeypatch.setattr(pipeline_model_calls, "_run_answer_web_retrieval", lambda **_: evidence)
    monkeypatch.setattr(pipeline_request_tools, "_run_analysis_contract_review_sync", lambda _: {})

    def generate(payload):
        assert payload["declared_inputs"]["retrieval_context"] == evidence
        return {"python_code": dedent("""
            import csv
            import json
            from pathlib import Path
            inputs = json.loads(Path("declared_inputs.json").read_text())
            with Path(inputs["artifact_refs"][0]["path"]).open() as source:
                count = sum(1 for row in csv.DictReader(source))
            url = inputs["retrieval_context"]["sources"][0]["url"]
            Path("sandbox_result.json").write_text(json.dumps({"count": count}))
            Path("sandbox_summary.md").write_text(f"{count} records. [Recorded definition]({url})")
        """)}

    monkeypatch.setattr(pipeline_request_tools, "_run_sandbox_analysis_sync", generate)
    result = pipeline.tool_answer_question(str(state))
    assert result["status"] == "ok"
    assert any(key.startswith("retrieval_") for key in result["artifacts"])
    answer = json.loads(next(tmp_path.rglob("answer_question.json")).read_text())
    assert answer["retrieval"] == evidence
    assert answer["sandbox_result"]["count"] == 2


def test_only_a_declared_upstream_output_can_defer_a_missing_input(tmp_path):
    future = tmp_path / "summary.csv"
    tasks = [
        {"task_id": "make", "task_type": "sandbox_analysis", "context": {}},
        {"task_id": "pass", "task_type": "answer_question", "depends_on": ["make"], "context": {}},
        {"task_id": "read", "task_type": "answer_question", "depends_on": ["pass"],
         "context": {"artifact_refs": [{"path": str(future)}]}},
        {"task_id": "independent", "task_type": "answer_question",
         "context": {"artifact_refs": [{"path": str(future)}]}},
    ]
    envelope = {"schema_version": "v3", "request_text": "Calculate then read the result.", "tasks": tasks,
                "task_dependencies": [{"upstream_task_id": "make", "downstream_task_id": "pass"},
                                      {"upstream_task_id": "pass", "downstream_task_id": "read"}],
                "final_outputs": [{"task_id": "make", "path": str(future), "kind": "file", "format": "csv"}]}
    validation = pipeline._request_validation_summary(envelope)["tasks"]
    assert "artifact_refs_unavailable" not in validation["read"]["issues"]
    assert "artifact_refs_unavailable" in validation["independent"]["issues"]
