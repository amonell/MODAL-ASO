import asyncio
from copy import deepcopy
import json

import pytest

from aso_agents import pipeline_tools as p
from aso_agents import report_recovery as recovery
from aso_agents import evaluation_evidence

from aso_agents.pipeline import comparisons as pipeline_comparisons
from aso_agents.pipeline import exports as pipeline_exports
from aso_agents.pipeline import workbench as pipeline_workbench


def fixture_inputs(tmp_path):
    computed = {'rows': [], 'input_row_count': 0, 'limitations': ['Neutral empty fixture.']}
    compact = p._compact_existing_aso_evaluation_for_response(deepcopy(computed))
    source = {'task_type': 'evaluate_existing_aso_set', 'evaluation_summary': compact,
              'request_text': 'Summarize recorded evidence only.'}
    source_path, computed_path = tmp_path/'input.json', tmp_path/'computed.json'
    source_path.write_text(json.dumps(source)); computed_path.write_text(json.dumps(computed))
    return dict(response_input_path=source_path, computed_evaluation_path=computed_path,
                previous_history=tmp_path/'old-history', output_run_dir=tmp_path/'new-output'), source, computed


def test_regeneration_uses_unchanged_evidence_and_fresh_native_components(tmp_path, monkeypatch):
    args, source, computed = fixture_inputs(tmp_path)
    seen = []
    def no_retention(*args, **kwargs):
        raise AssertionError('Previous report drafts must not be read or accepted')
    monkeypatch.setattr(recovery, 'retained_report_drafts', no_retention)
    monkeypatch.setattr(recovery, 'retained_accepted_components', no_retention)
    async def native(payload, **kwargs):
        seen.append((payload, kwargs))
        return {'answer_summary': 'No observations recorded.', 'evaluation_assessments': []}
    monkeypatch.setattr(pipeline_workbench, '_run_workbench_response_agent_once', native)
    monkeypatch.setattr(pipeline_exports, '_write_v2_response_outputs', lambda **kwargs: {'captured': kwargs['response_payload']})
    result = asyncio.run(recovery.recover_existing_aso_report(**args, retain_drafts=False))
    assert len(seen) == 1 and seen[0][0] == source
    assert seen[0][1]['initial_drafts'] == {} and seen[0][1]['initial_findings'] == {}
    final = result['artifacts']['captured']
    assert final['evaluation_summary'] == computed
    assert final['report_recovery']['components_regenerated'] is True
    assert final['report_recovery']['scientific_analysis_recomputed'] is False
    assert final['report_recovery']['accepted_scientific_reviews_reused'] is False
    assert final['report_recovery']['retained_drafts_reaudited'] is False
    assert not args['previous_history'].exists()
    assert json.loads(args['response_input_path'].read_text()) == source
    assert json.loads(args['computed_evaluation_path'].read_text()) == computed


def test_regeneration_still_rejects_changed_scientific_evidence(tmp_path):
    args, source, computed = fixture_inputs(tmp_path)
    source['evaluation_summary']['unexpected_new_evidence'] = True
    args['response_input_path'].write_text(json.dumps(source))
    with pytest.raises(ValueError, match='does not reproduce'):
        asyncio.run(recovery.recover_existing_aso_report(**args, retain_drafts=False))
    assert not args['output_run_dir'].exists()


def test_assembly_only_cannot_bypass_retained_review_validation(tmp_path):
    args, _, _ = fixture_inputs(tmp_path)
    with pytest.raises(ValueError, match='requires retained accepted'):
        asyncio.run(recovery.recover_existing_aso_report(**args, assembly_only=True, retain_drafts=False))
    assert not args['output_run_dir'].exists()


@pytest.mark.parametrize('provider', ['openrouter', 'anthropic'])
@pytest.mark.parametrize('assembly_only', [False, True])
def test_current_report_writer_round_trips_through_recovery(tmp_path, monkeypatch, provider, assembly_only):
    """Exercise the actual writer, reader, configuration and receipt checks together."""
    from aso_agents import llm_provider
    from aso_agents.evaluation_response_audit import response_audit_receipt
    from test_evaluation_response_batches import panel, answer

    args, _, _ = fixture_inputs(tmp_path)
    source = panel(count=2)
    computed = source['evaluation_summary']
    args['response_input_path'].write_text(json.dumps(source))
    args['computed_evaluation_path'].write_text(json.dumps(computed))
    monkeypatch.setattr(pipeline_comparisons, '_compact_existing_aso_evaluation_for_response', lambda data: data)
    monkeypatch.setattr(pipeline_exports, '_write_v2_response_outputs', lambda **kw: {'captured': kw['response_payload']})
    config = llm_provider.ProviderConfig(name=provider, api_key='secret-sentinel',
        default_headers={}, base_url='https://example.invalid', continuation_mode='stateless',
        provider_preferences={}, model_override='neutral')
    monkeypatch.setattr(llm_provider, 'get_provider_config', lambda: config)
    calls = []

    async def compose(payload, **kwargs):
        row, = payload['evaluation_summary']['provided_asos']
        response = answer(row)
        calls.append((row['input_row_id'], kwargs.get('initial_response') == response))
        response['native_consistency_review'] = response_audit_receipt(response, payload, attempts=1, model='neutral')
        return response

    monkeypatch.setattr(pipeline_workbench, '_compose_workbench_response_batch', compose)
    history = args['previous_history']
    asyncio.run(p._run_workbench_response_agent_once(source, artifact_dir=history))
    assert sorted(calls) == [('row_0', False), ('row_1', False)]
    before = {path: path.read_bytes() for path in history.rglob('*.json')}
    assert all(b'secret-sentinel' not in v for v in before.values())
    calls.clear()
    result = asyncio.run(recovery.recover_existing_aso_report(**args, assembly_only=assembly_only))
    assert result['status'] == 'report_ready'
    assert sorted(calls) == ([] if assembly_only else [('row_0', True), ('row_1', True)])
    assert before == {path: path.read_bytes() for path in history.rglob('*.json')}
    recovered = result['artifacts']['captured']['report_recovery']
    assert recovered['accepted_scientific_reviews_reused'] is assembly_only
    assert recovered['retained_drafts_reaudited'] is not assembly_only
    assert recovered['scientific_analysis_recomputed'] is False


def test_every_workbench_reviewer_is_part_of_the_saved_identity(tmp_path, monkeypatch):
    from aso_agents import workbench_response_agent as team
    from aso_agents.response_artifacts import evaluation_report_configuration, ResponseArtifacts

    config = evaluation_report_configuration()
    reviewers = [x for name, x in vars(team).items() if name.endswith('_agent') and isinstance(x, team.Agent)]
    assert sorted(x['name'] for x in config['agents']) == sorted(agent.name for agent in reviewers)
    _, source, _ = fixture_inputs(tmp_path)
    ResponseArtifacts(tmp_path, source, config).accept({'answer_summary': 'Initial text.'})
    for reviewer in reviewers:
        with monkeypatch.context() as scoped:
            scoped.setattr(reviewer, 'instructions', 'Revised instructions')
            changed = evaluation_report_configuration()
            assert ResponseArtifacts(tmp_path, source, changed).accepted() is None
            with pytest.raises(ValueError, match='model or instructions'):
                recovery.retained_report_drafts(source, tmp_path, changed)
