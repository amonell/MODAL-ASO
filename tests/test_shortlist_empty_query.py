"""An empty filter is a result, but it cannot supply a nonempty comparison."""
import json

import pytest

from aso_agents import shortlist_exploration as discovery
from aso_agents.shortlist_evidence import evidence_catalog
from aso_agents.shortlist_query import CandidateIndex
from test_shortlist_scaling import large_pool


def query(index, cutoff):
    field = next(k for k, v in index.fields.items() if v['path'].endswith('/selection_rank'))
    return {'input_sets': ['all'], 'combine': 'union',
            'predicates': [{'field_id': field, 'scope_ids': [], 'operator': 'lte', 'value': cutoff,
                           'aggregation': 'any', 'missing': 'exclude'}],
            'join': 'all', 'context_policy': 'any', 'rationale': 'Compare the stored ranks.',
            'order_by': [], 'offset': 0, 'limit': 64}


@pytest.mark.parametrize('positive,tool_turns', [(False, 4), (True, 0)])
def test_correcting_empty_result_keeps_query_tools(monkeypatch, positive, tool_turns):
    from agents import Runner, _RunResult
    index = CandidateIndex(evidence_catalog(large_pool(45)))
    records = []
    functions = {t._tool_name: t for t in discovery._tools(index, records, lambda: None)}
    if positive:
        assert functions['filter_candidates'](query(index, 40))['matched_count'] == 40
    assert functions['filter_candidates'](query(index, -1))['matched_count'] == 0
    seen = []

    def observe(agent, input, max_steps):
        seen.append(max_steps)
        if max_steps:
            assert 'filter_candidates' in {t._tool_name for t in agent.tools}
        return _RunResult(json.dumps({'unvalidated': True}))

    monkeypatch.setattr(Runner, '_run_sync', observe)
    discovery._run_model('explore', {'corrections': ['Select a valid comparison.'],
        'needs_more_queries': False}, index, records, lambda: None, {'screening_reasoning_effort': 'low'})
    assert seen == [tool_turns]


@pytest.mark.parametrize('recover', [True, False])
def test_no_result_correction_preserves_selection_checks_and_ordinary_fallback(tmp_path, monkeypatch, recover):
    index = CandidateIndex(evidence_catalog(large_pool(45)))
    reserve = list(index.ids[-3:])
    turns = []

    def simulate(phase, request, data, records, save, configuration):
        functions = {t._tool_name: t for t in discovery._tools(data, records, save)}
        if turns:
            assert request['needs_more_queries']
            feedback = ' '.join(request['corrections'])
            assert 'zero matches' in feedback and '45' in feedback
            assert 'required' in feedback and '32' in feedback
        turns.append(phase)
        result = functions['filter_candidates'](query(index, 40 if recover and len(turns) > 1 else -1))
        ids = result['candidate_ids'][:32] or reserve
        return {'candidate_ids': ids, 'basis_set_ids': [result['set_id']], 'query_slices': [],
                'attribute_ids': [], 'summary': 'Compare the stored ranks.'}, []

    monkeypatch.setattr(discovery, '_run_model', simulate)
    payload = {'working_limit': 45, 'constraint_reserve_ids': reserve}
    if recover:
        result = discovery._session('explore', payload, index, tmp_path, {})
        assert len(result['candidate_ids']) == 32
    else:
        with pytest.raises(discovery.ExplorationExhausted):
            discovery._session('explore', payload, index, tmp_path, {})
    assert turns == ['explore', 'explore']
