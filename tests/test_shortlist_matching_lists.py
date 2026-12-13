"""Every original source stays readable after sharing repeated list values."""
import json
from collections import defaultdict
from copy import deepcopy

import pytest

from aso_agents import shortlist_paging as paging


LABELS = '/contexts/0/labels'
ARRAY = '/contexts/0/data~1set/possibilities'


def example(count=1200):
    values = [f'text–{i:05d}.' for i in range(count)]
    values[8:11] = ['repeat', 'repeat', 'quoted "line\n"']
    return {LABELS: ','.join(values), ARRAY: values, '/contexts/0/recorded': None}


def check_raw(slices, original):
    position = 0
    for item in slices:
        assert item['start'] == position
        assert item['value'] == original[position:item['stop']]
        position = item['stop']
    assert position == len(original)


@pytest.mark.parametrize('reverse', [False, True])
def test_a_flat_copy_and_its_array_each_round_trip_in_full_and_in_excerpts(reverse):
    facts = example()
    if reverse:
        facts = dict(reversed(facts.items()))
    original = deepcopy(facts)
    plain = paging.bundle_fragments(paging.evidence_fragments(facts))
    shared = paging.review_fragments(facts)
    assert facts == original
    assert paging.encoded_size(shared) < .8 * paging.encoded_size(plain)
    assert [r['id'] for r in shared] == list(range(len(shared)))
    saved = json.loads(json.dumps(shared))
    slices = [r for r in saved if 'comma_joined_text' in r]
    assert len(slices) > 2 and not any(r['path'] == LABELS for r in saved)
    check_raw(slices, original[ARRAY])
    pieces = []
    for part in slices:
        assert paging.encoded_size(part) <= paging.FRAGMENT_CHARACTERS
        assert part['path'] == ARRAY
        text = part['comma_joined_text']
        assert text['path'] == LABELS and text['total'] == len(original[LABELS])
        value = ','.join(part['value']) + (',' if text['stop'] < text['total'] else '')
        pieces.append(dict(text, value=value))
    check_raw(pieces, original[LABELS])
    assert paging.projected_facts(saved, facts) == original
    excerpt = paging.projected_facts([slices[-1], slices[0]], facts)
    for field, kind, parts in [(LABELS, 'string', pieces), (ARRAY, 'array', slices)]:
        assert excerpt[field]['representation'] == 'selected_source_excerpts'
        assert excerpt[field]['source_value_kind'] == kind
        assert excerpt[field]['source_length'] == len(original[field])
        assert excerpt[field]['slices'] == [{k:r[k] for k in ('start','stop','value')}
                                             for r in (parts[0], parts[-1])]


@pytest.mark.parametrize('variant', ['different','order','other_context','ambiguous_text',
                                     'ambiguous_array','null','empty','comma','number','partial'])
def test_keep_separate_sources_unless_the_rendering_is_exact_and_unambiguous(variant):
    facts = example()
    if variant == 'different':
        facts[LABELS] += ' '
    elif variant == 'order':
        facts[ARRAY].reverse()
    elif variant == 'other_context':
        facts['/contexts/1/labels'] = facts.pop(LABELS)
    elif variant == 'ambiguous_text':
        facts[LABELS+'2'] = facts[LABELS]
    elif variant == 'ambiguous_array':
        facts[ARRAY+'2'] = facts[ARRAY].copy()
    elif variant == 'partial':
        facts[LABELS] = ','.join(facts[ARRAY][1:])
    else:
        facts[ARRAY][22] = {'null': None, 'empty': '', 'comma':'a,b', 'number':3}[variant]
        facts[LABELS] = ','.join(map(str, facts[ARRAY]))
    plain = paging.bundle_fragments(paging.evidence_fragments(facts))
    assert paging.review_fragments(facts) == plain


def test_selection_and_final_review_see_identical_records_and_both_source_paths():
    facts = example(8400)
    entry = {'id':'entry', 'identity':['item'], 'facts':facts}
    calls = defaultdict(list)

    def choose(kind, payload, schema, check, *_):
        assert kind == 'evidence'
        calls[payload['review_scope']['phase']].append(payload)
        first = payload['records'][0]
        reply = {'reviewed_count':len(payload['records']), 'selected_ids':[first['id']]}
        assert check(reply) == []
        return reply

    result = paging.review_large_entry(entry, {}, None, {}, choose)
    assert set(result['review_facts']) >= {LABELS, ARRAY}
    assert paging.encoded_size(result['review_facts']) <= paging.COMPARISON_CHARACTERS
    pages = list(paging.source_audit_requests(result, {}, {
        'recommendations':[{'candidate_id':entry['id']}], 'summary':'checked', 'size_reason':'checked'}))
    assert len(pages) > 1
    assert len(pages) == result['evidence_review']['source_pages_reviewed'] == len(calls['source'])
    assert result['evidence_review']['source_fact_count'] == len(facts)
    assert len(pages) < len(paging.evidence_pages(paging.bundle_fragments(paging.evidence_fragments(facts))))
    for a, b in zip(calls['source'], pages):
        assert a['records'] == b['records']
        assert a['record_guide'] == b['record_guide']
        assert 'comma_joined_text' in a['record_guide']
        assert paging.encoded_size(b['records']) <= paging.PAGE_CHARACTERS
    assert paging.projected_facts([r for p in pages for r in p['records']], facts) == facts


def test_unrelated_pages_retain_the_original_payload():
    facts = {'/contexts/0/normal': ['unrelated'] * 800}
    draft = {'recommendations':[{'candidate_id':'x'}], 'summary':'s', 'size_reason':'n'}
    entry = {'id':'x','facts':facts}
    pages = list(paging.source_audit_requests(entry, {}, draft))
    assert all('record_guide' not in payload for payload in pages)
    assert [r for p in pages for r in p['records']] == paging.bundle_fragments(paging.evidence_fragments(facts))


@pytest.mark.parametrize('key', [LABELS, ARRAY])
def test_projection_rejects_a_changed_source(key):
    facts = example()
    part = next(r for r in paging.review_fragments(facts) if 'comma_joined_text' in r)
    facts[key] = facts[key][1:]
    with pytest.raises(paging.EvidencePagingError, match='joined_text_source_mismatch'):
        paging.projected_facts([part], facts)


def test_one_unrepresentable_pair_does_not_affect_another_context():
    facts = example()
    long_value = ['a' * 2850] + ['item'] * 2000
    facts['/contexts/1/text'] = ','.join(long_value)
    facts['/contexts/1/array'] = long_value
    records = paging.review_fragments(facts)
    assert {r['path'] for r in records if 'comma_joined_text' in r} == {ARRAY}
    assert paging.projected_facts(records, facts) == facts


def test_partial_records_cannot_substantiate_a_direct_edit(tmp_path):
    entry = {'id':'x', 'facts':example()}
    draft = {'recommendations':[{'candidate_id':'x'}], 'summary':'s', 'size_reason':'n'}
    page = next(paging.source_audit_requests(entry, {}, draft))
    fragment = next(r for r in page['records'] if 'comma_joined_text' in r)
    def call(kind, payload, schema, check, *_):
        issues = [{'field':'tradeoff', 'problem':'check all values', 'selection_impact':'text_only',
                   'replacement':'unsupported', 'source_paths':[key], 'record_ids':[fragment['id']]}
                  for key in (ARRAY, LABELS)]
        result = {'reviewed_count':len(payload['records']), 'issues':issues}
        assert not check(result)
        return result
    findings, receipt = paging.audit_source_page(entry, page, tmp_path, {}, call)
    assert receipt['issue_count'] == 2
    assert [issue['sources'] for issue in findings] == [[], []]
