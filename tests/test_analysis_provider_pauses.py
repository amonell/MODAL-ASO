"""Simulate provider pauses before generation, on repair and during a file review."""
from contextlib import nullcontext
import json

import pytest

from aso_agents.pipeline import controller, exports, request_tools, planning_agents, request_intake
from aso_agents.provider_recovery import ProviderInterruption, interruptible_turn, interrupt
from test_analysis_review import execute, program, satisfied
from test_requested_artifact_delivery import setup_completed_analysis, export_program


def pause(_):
    interrupt('provider_overloaded', 'private provider details', pause_batch=True)


@pytest.mark.parametrize('scoped', [False, True])
def test_interrupted_review_restores_files_and_retains_unreviewed_work(tmp_path, scoped):
    source = tmp_path / 'previous.txt'
    source.write_text('original')
    output = tmp_path / 'totals.json'
    output.write_text('original total')
    code = program('sum(values)') + "Path('previous.txt').write_text('changed')\n"
    with pytest.raises(ProviderInterruption) as error:
        with interruptible_turn() if scoped else nullcontext():
            execute(tmp_path, lambda _: {'python_code': code}, pause, readonly_outputs=[source])
    assert error.value.reason == 'provider_overloaded' and error.value.pause_batch
    assert output.read_text() == 'original total' and source.read_text() == 'original'
    first = tmp_path / 'execution_attempts/01'
    assert json.loads((first / 'unfinished_exports/0').read_text()) == {'total': 5}
    receipt = (first / 'execution.json').read_bytes()
    assert b'private provider details' not in receipt
    info = json.loads(receipt)
    assert info['status'] == 'interrupted' and info['interrupted_stage'] == 'review'
    assert info['restored_output_paths'] == [str(source)]
    assert not (first / 'contract_review.json').exists()
    reviews = []

    def review(payload):
        reviews.append(payload)
        return {'program_sha256': payload['program_sha256'], 'checks': [satisfied()]}

    result = execute(tmp_path, lambda _: {'python_code': program('sum(values)')}, review)
    assert result['ok'] and len(reviews) == 1
    assert json.loads(output.read_text()) == {'total': 5}
    assert result['attempts'][0]['attempt'] == 2
    assert (first / 'execution.json').read_bytes() == receipt


def test_paused_repair_cannot_leave_an_incomplete_delivery(tmp_path):
    output = tmp_path / 'totals.json'
    output.write_text('previous delivery')

    def generate(request):
        if 'execution_repair' in request:
            pause(request)
        return {'python_code': "from pathlib import Path\nPath('totals.json').write_text('unfinished')\nraise ValueError('bad file')"}

    with pytest.raises(ProviderInterruption):
        execute(tmp_path, generate, None)
    assert output.read_text() == 'previous delivery'
    first, = (tmp_path / 'execution_attempts').iterdir()
    assert (first / 'unfinished_exports/0').read_text() == 'unfinished'
    assert json.loads((first / 'execution.json').read_text())['status'] == 'failed'


@pytest.mark.parametrize('stage', ['generate', 'review'])
def test_export_budget_survives_multiple_interruptions_and_still_counts_real_failures(
        tmp_path, monkeypatch, stage):
    directory, state = setup_completed_analysis(tmp_path)
    path = tmp_path / 'state.json'
    path.write_text(json.dumps(state))
    monkeypatch.setattr(request_tools, '_run_sandbox_analysis_sync', pause if stage == 'generate' else export_program)
    monkeypatch.setattr(request_tools, '_run_analysis_contract_review_sync', pause)
    for _ in range(3):
        with pytest.raises(ProviderInterruption):
            controller.finalize_run_state(str(path))
        assert not (directory / 'requested.json').exists()
        assert json.loads(path.read_text())['status'] != 'fatal'
    attempts = directory / 'requested_artifacts' / 'execution_attempts'
    assert len(list(attempts.glob('[0-9]*'))) == (3 if stage == 'review' else 0)
    calls = []

    def broken(request):
        calls.append(request)
        return {'python_code': "raise ValueError('missing output')"}

    monkeypatch.setattr(request_tools, '_run_sandbox_analysis_sync', broken)
    assert not exports._materialize_requested_final_outputs(state, str(directory))['ok']
    assert len(calls) == 3
    assert exports._materialize_requested_final_outputs(
        state, str(directory))['error'] == 'requested_output_execution_budget_exhausted'
    assert len(calls) == 3


def test_intake_propagates_provider_pause_instead_of_recording_tool_failure(tmp_path, monkeypatch):
    path = tmp_path / 'state.json'
    path.write_text(json.dumps({'version': '2', 'status': 'initialized', 'phase': 'initialized',
        'request': 'Summarize the attached file.', 'run_dir': str(tmp_path), 'flags': {}, 'last_error': None,
        'pending_questions': [], 'events': [], 'artifacts': {}, 'force_rerun_stages': []}))

    async def unavailable(*args, **kwargs):
        pause(None)

    monkeypatch.setattr(planning_agents, '_run_verified_request_workbench_agent_once', unavailable)
    with pytest.raises(ProviderInterruption):
        request_intake.tool_parse_goal_request(str(path))
    assert json.loads(path.read_text())['last_error'] is None


def test_unfinished_or_tampered_records_do_not_grant_retries(tmp_path):
    from aso_agents.analysis_execution import used_analysis_attempts

    with pytest.raises(ProviderInterruption):
        execute(tmp_path, lambda _: {'python_code': program('sum(values)')}, pause)
    assert used_analysis_attempts(tmp_path) == 0
    attempt = tmp_path / 'execution_attempts/01'
    (attempt / 'generated_code.py').write_text('pass')
    assert used_analysis_attempts(tmp_path) == 1
    (attempt / 'execution.json').write_text('{"status": "interrupted"}')
    assert used_analysis_attempts(tmp_path) == 1
    (attempt / 'execution.json').unlink()
    assert used_analysis_attempts(tmp_path) == 1


def test_interruption_on_final_review_still_leaves_one_attempt(tmp_path, monkeypatch):
    directory, state = setup_completed_analysis(tmp_path)
    calls = []

    def generate(payload):
        calls.append(payload)
        if len(calls) <= 2:
            return {'python_code': "raise ValueError('bad program')"}
        return export_program(payload)

    monkeypatch.setattr(request_tools, '_run_sandbox_analysis_sync', generate)
    monkeypatch.setattr(request_tools, '_run_analysis_contract_review_sync', pause)
    with pytest.raises(ProviderInterruption):
        exports._materialize_requested_final_outputs(state, str(directory))
    assert not (directory / 'requested.json').exists()
    assert len(calls) == 3

    def checked(request):
        check = {**satisfied(), 'requirement_quote': request['request_text'],
                 'obligation': 'Export the observations.', 'implementation_evidence': 'Output includes score zero.'}
        return {'program_sha256': request['program_sha256'], 'checks': [check]}

    monkeypatch.setattr(request_tools, '_run_analysis_contract_review_sync', checked)
    result = exports._materialize_requested_final_outputs(state, str(directory))
    assert result['ok'] and len(calls) == 4
    assert result['execution_attempts'][0]['attempt'] == 4
    assert json.loads((directory / 'requested.json').read_text()) == {'score': 0, 'unknown': None}
