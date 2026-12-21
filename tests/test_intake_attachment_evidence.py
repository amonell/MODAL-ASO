import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.request_artifact_evidence import collect_request_artifacts, append_request_artifact_evidence

from aso_agents.pipeline import model_calls as pipeline_model_calls
from aso_agents.pipeline import planning_agents as pipeline_planning_agents


def test_complete_small_table_is_available_before_first_planner_and_question_review(tmp_path, monkeypatch):
    table = tmp_path / "molecules.csv"
    raw = b"name,sequence,chemistry\r\na,AACCGGTT,steric\r\nb,AACCGGTT,gapmer\r\n"
    table.write_bytes(raw)
    request = f"Evaluate every molecule in {table}. Return {tmp_path / 'result.csv'}."
    calls = []
    async def plan(prompt):
        calls.append(prompt)
        assert 'a,AACCGGTT,steric' in prompt and 'b,AACCGGTT,gapmer' in prompt
        assert hashlib.sha256(raw).hexdigest() in prompt
        return {"status": "need_clarification", "questions": ["Which tissue?"], "request_envelope": None}
    async def review(prompt, result, *, source_artifacts=None):
        assert prompt == request
        assert prompt in calls[0]
        assert source_artifacts["entries"][0]["content"] == raw.decode()
        assert source_artifacts["entries"][0]['file_sha256'] == hashlib.sha256(raw).hexdigest()
        return {"error": "test_boundary_reached"}
    monkeypatch.setattr(pipeline_model_calls, "_run_request_workbench_agent_once", plan)
    monkeypatch.setattr(pipeline_planning_agents, "_review_request_clarifications_if_needed", review)
    result = asyncio.run(pipeline._run_verified_request_workbench_agent_once(request))
    assert result == {"error": "test_boundary_reached"}
    assert len(calls) == 1 and table.read_bytes() == raw


def test_only_original_user_paths_are_read_not_generated_proposal_paths(tmp_path, monkeypatch):
    supplied = tmp_path / "supplied.txt"
    proposed = tmp_path / "unrelated.txt"
    supplied.write_text("available user data")
    proposed.write_text("not authorized by original request")
    original = f"Analyze {supplied}"
    prompt = original + f"\nGenerated draft claims source {proposed}"
    async def plan(value):
        assert 'available user data' in value
        assert 'not authorized by original request' not in value
        return {"error": "test_boundary_reached"}
    monkeypatch.setattr(pipeline_model_calls, "_run_request_workbench_agent_once", plan)
    asyncio.run(pipeline._run_verified_request_workbench_agent_once(prompt, request_evidence=original))


def test_quoted_spaced_path_and_duplicate_reference_keep_one_source(tmp_path):
    table = tmp_path / "my table.tsv"
    table.write_text("name\tsequence\na\tACGT\n")
    context = collect_request_artifacts(pipeline, f'Analyze "{table}" and `{table}`.')
    assert len(context['entries']) == 1
    assert context['entries'][0]['declared_path'] == str(table)
    assert context['entries'][0]['preview_truncated'] is False


def test_long_file_is_prefix_bound_and_does_not_claim_full_hash_or_completeness(tmp_path):
    path = tmp_path / 'large.fasta'
    raw = b'>reference\n' + b'ACGT' * 10000
    path.write_bytes(raw)
    item = collect_request_artifacts(pipeline, str(path))['entries'][0]
    assert item['preview_truncated'] is True
    assert 'file_sha256' not in item
    assert item['preview_bytes_sha256'] == hashlib.sha256(raw[:16000]).hexdigest()
    assert len(item['content'].encode()) == 16000


def test_preview_cap_and_missing_destination_are_explicit(tmp_path):
    files = [tmp_path / f'input{i}.txt' for i in range(10)]
    for p in files:
        p.write_text(p.name)
    request = ' '.join(str(p) for p in files) + f" Return {tmp_path / 'new-output.csv'}."
    context = collect_request_artifacts(pipeline, request)
    assert len(context['entries']) == 8
    assert context['omitted_existing_references'] == 2
    assert all(Path(item['resolved_path']).exists() for item in context['entries'])


def test_directory_preview_never_reads_undeclared_children(tmp_path):
    (tmp_path / 'secret.txt').write_text('THIS CONTENT MUST NOT BE READ')
    context = collect_request_artifacts(pipeline, str(tmp_path))
    assert context['entries'][0]['names'] == ['secret.txt']
    assert 'THIS CONTENT' not in json.dumps(context)


def test_corrupt_workbook_is_available_but_unreadable_not_empty_or_a_crash(tmp_path):
    path = tmp_path / 'bad.xlsx'
    path.write_text('not an archive')
    item = collect_request_artifacts(pipeline, str(path))['entries'][0]
    assert item['exists'] is True and item['content_status'] == 'unreadable'
    assert item['error'] and 'content' not in item


def test_workbook_preserves_text_and_formulas_as_bounded_preview(tmp_path):
    from openpyxl import Workbook
    path = tmp_path / 'input.xlsx'
    book = Workbook()
    sheet = book.active
    sheet.append(['name', 'sequence', 'formula'])
    sheet.append(['oligo1', 'AACCGGTT', '=1+1'])
    book.save(path)
    item = collect_request_artifacts(pipeline, str(path))['entries'][0]
    assert item['workbook_preview']['sheets'][0]['rows'][1] == ['oligo1', 'AACCGGTT', '=1+1']
    assert item['preview_truncated'] is True


def test_no_local_inputs_leaves_prompt_unchanged(tmp_path):
    prompt = f"Design ASOs and write {tmp_path / 'future.csv'}."
    assert append_request_artifact_evidence(pipeline, prompt, prompt) == prompt


def test_planner_and_reviewers_share_one_preview_from_user_paths_only(tmp_path, monkeypatch):
    """A path printed in a CSV cell is data. Only the user named the outer file."""
    from aso_agents import request_artifact_evidence as attachments
    from test_initial_clarification_envelope import ready

    other = tmp_path / "another.csv"
    other.write_text("unrelated content")
    table = tmp_path / "source.csv"
    table.write_text(f"column\nSee {other} for details.\n")
    request = f'Check the rows in "{table}".'
    reads, checks = [], []
    collect = attachments.collect_request_artifacts

    def capture(runtime, text):
        reads.append(text)
        return collect(runtime, text)

    async def propose(prompt):
        assert str(other) in prompt
        table.write_text("a later revision")
        return ready()

    async def questions(evidence, current, *, source_artifacts=None):
        assert evidence == request
        checks.append([(v["declared_path"], v.get("content")) for v in source_artifacts["entries"]])
        return current

    async def graph(_prompt):
        return {"status": "valid", "issues": []}

    async def unchanged(_evidence, current):
        return current

    monkeypatch.setattr(attachments, "collect_request_artifacts", capture)
    monkeypatch.setattr(pipeline_model_calls, "_run_request_workbench_agent_once", propose)
    monkeypatch.setattr(pipeline_planning_agents, "_review_request_clarifications_if_needed", questions)
    monkeypatch.setattr(pipeline_planning_agents, "_run_request_graph_review_agent_once", graph)
    monkeypatch.setattr(pipeline_planning_agents, "_review_request_execution_completeness", unchanged)
    monkeypatch.setattr(pipeline_planning_agents, "_synthesize_missing_design_goals", unchanged)
    result = asyncio.run(pipeline._run_verified_request_workbench_agent_once(request))
    assert result["status"] == "ready"
    assert [[path for path, _ in group] for group in checks] == [[str(table)]] * 2
    assert checks == [[(str(table), f"column\nSee {other} for details.\n")]] * 2
    assert reads == [request]


def test_followup_only_discovers_preview_paths_in_the_request_and_caller_reply(tmp_path, monkeypatch):
    """Preserve the question as context while limiting file discovery to caller text."""
    request_table = tmp_path / "source.csv"
    question_path = tmp_path / "mentioned.txt"
    supplied = tmp_path / "new table.csv"
    request_table.write_text("initial table")
    question_path.write_text("unrelated content")
    supplied.write_text("additional table")
    request = f"Read {request_table}"
    state = tmp_path / "state.json"
    folder = tmp_path / "run"
    folder.mkdir()
    state.write_text(json.dumps({
        "version": "2", "status": "initialized", "phase": "initialized",
        "request": request, "run_dir": str(folder), "flags": {}, "last_error": None,
        "pending_questions": [], "clarification": {"isoform_scope_confirmed": False},
        "clarification_qa_history": [{"question": f"Use {question_path} for this?",
                                      "answer": f'Use "{supplied}" instead.', "answer_source": "external_user"}],
        "force_rerun_stages": [], "events": [], "artifacts": {},
    }))
    sent = []

    async def plan(prompt):
        sent.append(prompt)
        return {"error": "test_boundary_reached"}

    monkeypatch.setattr(pipeline_model_calls, "_run_request_workbench_agent_once", plan)
    pipeline.tool_parse_goal_request(str(state))
    prompt, = sent
    assert str(question_path) in prompt
    assert "additional table" in prompt and "initial table" in prompt
    assert "unrelated content" not in prompt


def test_replaced_request_drops_old_attachment_names():
    from aso_agents.pipeline.request_intake import _attachment_text
    assert _attachment_text("current", [
        {"answer": "obsolete", "request_effect": "augment"},
        {"answer": "current", "request_effect": "replace"},
        {"question": "ignore this", "answer": "new input", "evidence_refs": ["scoped"]},
    ]) == "current\nnew input"


@pytest.mark.parametrize("change", ["none", "envelope", "validation", "question", "settings"])
def test_only_a_matching_question_check_is_reused_in_this_intake(tmp_path, monkeypatch, change):
    from test_initial_clarification_envelope import ready, review
    source = tmp_path / "attached.txt"
    marker = "Example data printed once"
    source.write_text(marker)
    request = f"Check {source}"
    stages, graphs = [], []
    validation = {"tasks": []}
    monkeypatch.setattr(pipeline_planning_agents, "_compact_request_execution_validation",
                        lambda _: validation)

    async def propose(prompt):
        assert prompt.count(marker) == 1
        return ready()

    async def verify(**kwargs):
        body = json.loads(kwargs["prompt"])
        stages.append(kwargs["error_prefix"])
        assert kwargs["prompt"].count(marker) == 1
        if kwargs["error_prefix"] == "request_clarification_review_agent":
            assert body["request_evidence"] == request
            assert body["declared_artifact_evidence"][0]["content"] == marker
            scope = body["artifact_preview_scope"]
            assert scope["omitted_existing_references"] == 0 and scope["limits"]["artifacts"] > 0
            assert "entries" not in scope
            assert "declared_artifact_evidence" in kwargs["agent"].instructions
            if body['proposed_questions']:
                assert change == 'question'
                return review(keep=True)
            return review()
        assert kwargs["error_prefix"] == "request_execution_completeness_review_agent"
        assert marker in body["request_evidence"]
        return {"status": "complete", "questions": []}

    async def graph(prompt):
        assert marker in prompt
        graphs.append(prompt)
        return {"status": "valid", "issues": []}

    async def synthesize(evidence, current):
        assert marker in evidence
        if change == 'envelope':
            current['request_envelope']['request_summary'] = 'Revised objective'
        if change == 'validation':
            validation['unavailable'] = ['required table']
        if change == 'settings':
            monkeypatch.setattr(pipeline_planning_agents.request_clarification_review_agent,
                                'model', 'revised-model')
        if change == 'question':
            current.update(status='need_clarification', questions=['Which sample?'])
        return current

    monkeypatch.setattr(pipeline_model_calls, "_run_request_workbench_agent_once", propose)
    monkeypatch.setattr(pipeline_model_calls, "_run_schema_validated_agent_once", verify)
    monkeypatch.setattr(pipeline_planning_agents, "_run_request_graph_review_agent_once", graph)
    monkeypatch.setattr(pipeline_planning_agents, "_synthesize_missing_design_goals", synthesize)
    result = asyncio.run(pipeline._run_verified_request_workbench_agent_once(request))
    assert result["status"] == ("need_clarification" if change == "question" else "ready")
    assert len(graphs) == 2 and graphs[0] != graphs[1]
    expected = ["request_clarification_review_agent", "request_execution_completeness_review_agent"]
    if change != "none":
        expected.append("request_clarification_review_agent")
    assert stages == expected
    if change == "none":
        # A new request, even with identical evidence, requires its own reviews.
        assert asyncio.run(pipeline._run_verified_request_workbench_agent_once(request)) == result
        assert stages == expected * 2
        assert len(graphs) == 4


def test_separate_preview_metadata_keeps_omissions_and_truncation(tmp_path, monkeypatch):
    from aso_agents.request_artifact_evidence import MAX_ARTIFACTS, MAX_PREVIEW_BYTES
    from test_initial_clarification_envelope import ready, review

    files = [tmp_path / f"data-{i}.txt" for i in range(MAX_ARTIFACTS + 2)]
    for f in files:
        f.write_text("x" * (MAX_PREVIEW_BYTES + 50))
    query = "Read " + " and ".join(f'"{f}"' for f in files)
    source = collect_request_artifacts(pipeline, query)
    assert source["omitted_existing_references"] == 2

    async def verify(**kwargs):
        body = json.loads(kwargs["prompt"])
        assert body["request_evidence"] == query
        assert "entries" not in body["artifact_preview_scope"]
        assert {**body["artifact_preview_scope"], "entries": body["declared_artifact_evidence"]} == source
        assert len(body["declared_artifact_evidence"]) == MAX_ARTIFACTS
        assert all(row["preview_truncated"] for row in body["declared_artifact_evidence"])
        return review()

    monkeypatch.setattr(pipeline_model_calls, "_run_schema_validated_agent_once", verify)
    result = asyncio.run(pipeline_planning_agents._review_request_clarifications_if_needed(
        query, ready(), source_artifacts=source))
    assert result["status"] == "ready"
