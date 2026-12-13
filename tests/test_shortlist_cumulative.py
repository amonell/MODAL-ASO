"""Ordered query totals never substitute for a decision about the exact membership."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from aso_agents import shortlist_exploration as exploration
from aso_agents import shortlist_review as review
from aso_agents.shortlist_evidence import evidence_catalog
from aso_agents.shortlist_query import CandidateIndex
from test_shortlist_scaling import large_pool


def test_distinct_totals_keep_first_sources_in_the_original_order():
    index = SimpleNamespace(ordered_sets=dict(red='abcde', blue='deafgh', green='cghibj'))
    proposal = {'candidate_ids': ['c', 'a'], 'query_slices': [
        {'set_id': 'red', 'offset': 1, 'take': 2},
        {'set_id': 'red', 'offset': 0, 'fill_to_distinct': 4},
        {'set_id': 'blue', 'offset': 0, 'fill_to_distinct': 6},
        {'set_id': 'green', 'offset': 2, 'fill_to_distinct': 8}]}
    untouched = deepcopy(proposal)
    origins = exploration._member_origins(proposal, index)
    assert list(origins) == list('cabdefhi')
    assert [(v['slice_index'], v['source_index']) for v in origins.values()] == [
        (None, 0), (None, 1), (0, 1), (1, 3), (2, 1), (2, 3), (3, 2), (3, 3)]
    assert proposal == untouched


@pytest.mark.parametrize('middle,last,expected', [
    (dict(fill_to_distinct=4), dict(take=1), 'final slice'),
    (dict(fill_to_distinct=4), dict(fill_to_distinct=3), 'increase'),
    (dict(fill_to_distinct=4), dict(fill_to_distinct=4), 'increase'),
    (dict(fill_to_distinct=6), dict(fill_to_distinct=7), 'reached 5 distinct'),
    (dict(fill_to_distinct=4), dict(fill_to_distinct=9), 'reached 7 distinct'),
    (dict(fill_to_distinct=4), dict(fill_to_distinct=5, offset=5), 'offset'),
])
def test_impossible_or_ambiguous_totals_are_never_reallocated(middle, last, expected):
    index = SimpleNamespace(ordered_sets=dict(red='abcde', blue='cdefg'))
    request = {'candidate_ids': ['h'], 'query_slices': [
        {'set_id': 'red', 'offset': 1, **middle}, {'set_id': 'blue', 'offset': 0, **last}]}
    with pytest.raises(ValueError, match=expected):
        exploration._response_ids(request, index)


@pytest.mark.parametrize('case', ['confirmed', 'declined', 'withdrawn', 'dependent', 'too_many', 'uninspected'])
def test_challenge_requires_valid_sources_and_confirmation_for_all_groups(tmp_path, monkeypatch, case):
    index = CandidateIndex(evidence_catalog(large_pool(50)))
    keys = list(index.ids)
    for key, values in [('first', keys[:26]), ('second', keys[10:]), ('rejected', keys), ('child', keys)]:
        index.ordered_sets[key] = values
        index.sets[key] = set(values)
    index.operations = [{'set_id': 'child', 'query': {'input_sets': ['rejected']}}]
    chosen = [keys[0]]
    slices = [{'set_id': 'first', 'offset': 0, 'fill_to_distinct': 18},
              {'set_id': 'second', 'offset': 0, 'fill_to_distinct': 36}]
    if case == 'withdrawn':
        slices[0]['set_id'] = 'rejected'
    if case == 'dependent':
        slices[1]['set_id'] = 'child'
    if case == 'uninspected':
        chosen.append(keys[2])
    response = {'additional_candidate_ids': chosen, 'additional_query_slices': slices,
                'filter_decisions': [{'set_id': 'rejected', 'keep': False}],
                'attribute_ids': [], 'summary': 'Combine the two independent lists in order.',
                'strategy_supported': True, 'blocking_issues': [], 'caveats': [],
                'reviewed_outsider_ids': keys[:1]}
    payload = {'goal': {}, 'outsider_ids': keys[:1], 'outsider_evidence': {'ids': keys[:1]},
               'proposed_filter_ids': ['rejected'], 'proposed_ids': keys[1:5],
               'additional_candidate_limit': 32, 'replacement_candidate_limit': 35 if case == 'too_many' else 50}
    called = []
    observed = []

    def decide(phase, request, *args):
        observed.append(request)
        return deepcopy(response), []

    def confirm(kind, request, schema):
        assert kind == 'membership_confirmation'
        assert request['ordered_members'] == keys[:36]
        assert request['introduced_by_overlap_repair'] == []
        assert [row['candidate_id'] for row in request['member_origins']] == keys[:36]
        assert request['member_origins'][18]['slice_index'] == 1
        assert request['member_origins'][18]['source_index'] == 8
        called.append(kind)
        return {'approve': case == 'confirmed', 'reason': 'Checked each source.'}, []

    monkeypatch.setattr(exploration, '_run_model', decide)
    monkeypatch.setattr(review, '_model_call', confirm)

    def run():
        return exploration._session('challenge', payload, index, tmp_path, {})

    if case == 'confirmed':
        assert run() == response
        assert run() == response
        assert len(observed) == 1
    else:
        with pytest.raises(exploration.ExplorationExhausted):
            run()
    assert len(called) == int(case in {'confirmed', 'declined'})
    if case == 'uninspected':
        assert observed[1]['needs_more_queries']
        assert keys[2] in observed[1]['corrections'][0] and keys[0] not in observed[1]['corrections'][0]
