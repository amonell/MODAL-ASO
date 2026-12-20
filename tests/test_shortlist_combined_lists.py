"""Require an exact reconstruction of all three views of each list."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_paging as p


def example(name='genes', size=2600):
    root = '/contexts/7/'
    labels = root + 'Off_target_' + name
    array = root + 'source_annotations/Off_target_' + name + '_by_mismatch/3mm'
    text = root + 'source_annotations/Off_target_3mm_' + name
    values = [f'item {n:05d} "\n' for n in range(size)]
    first = ['alpha', 'beta', 'γ', *values[4::13], 'last']
    combined = list(dict.fromkeys(first + values))
    facts = {array: values, labels: ','.join(combined), text: ','.join(values)}
    return facts, (labels, array, text)


@pytest.mark.parametrize('name', ['genes', 'gene_ids'])
@pytest.mark.parametrize('reverse', [False, True])
def test_all_three_sources_and_noncontiguous_excerpts_are_exact(name, reverse):
    facts, (labels, array, text) = example(name)
    if reverse:
        facts = dict(reversed(facts.items()))
    original = deepcopy(facts)
    result = json.loads(json.dumps(p.review_fragments(facts)))
    assert [r['id'] for r in result] == list(range(len(result)))
    assert max(map(p.encoded_size, result)) <= p.FRAGMENT_CHARACTERS
    assert facts == original
    assert p.projected_facts(result, facts) == facts
    assert all(r['path'] in (labels, array) for r in result)
    articles = [r for r in result if 'combined_text' in r]
    assert len(articles) > 3
    assert p.encoded_size(result) < .7 * p.encoded_size(p.bundle_fragments(p.evidence_fragments(facts)))
    parts = [(r['start'], r['stop'], r['value']) for r in result if r['path'] == labels]
    for r in articles:
        assert r['path'] == array
        assert r['comma_joined_text']['path'] == text
        meta = r['combined_text']
        assert meta['path'] == labels
        assert meta['total'] == len(facts[labels])
        body = ','.join(x for i,x in enumerate(r['value']) if i not in meta['skip'])
        if meta['stop'] < meta['total']:
            body += ','
        assert facts[labels][meta['start']:meta['stop']] == body
        parts.append((meta['start'], meta['stop'], body))
    cursor = 0
    for start, end, part in sorted(parts):
        assert start == cursor
        assert part == facts[labels][start:end]
        cursor = end
    assert cursor == len(facts[labels])
    subset = p.projected_facts([articles[-1], articles[0]], facts)
    assert set(subset) == set(facts)
    for key, obj in subset.items():
        assert obj['representation'] == 'selected_source_excerpts'
        assert len(obj['slices']) == 2
        for part in obj['slices']:
            assert part['value'] == facts[key][part['start']:part['stop']]


@pytest.mark.parametrize('kind', ['absent', 'wrong_order', 'repeated', 'missing', 'context',
                                  'other_type', 'different_bin', 'near_match', 'short'])
def test_no_sharing_if_the_third_view_cannot_be_verified(kind):
    facts, (labels, array, text) = example()
    if kind == 'absent':
        del facts[labels]
    elif kind == 'wrong_order':
        facts[labels] = ','.join(reversed(facts[labels].split(',')))
    elif kind == 'repeated':
        facts[labels] += ',' + facts[array][3]
    elif kind == 'missing':
        facts[labels] = facts[labels].replace(facts[array][3] + ',', '')
    elif kind == 'context':
        facts[labels.replace('/7/', '/1/')] = facts.pop(labels)
    elif kind == 'other_type':
        facts[labels + '_new'] = facts.pop(labels)
    elif kind == 'different_bin':
        facts[text.replace('_3mm', '_1mm')] = facts.pop(text)
    elif kind == 'near_match':
        facts[labels] += ' '
    else:
        facts[labels] = 'only a few names'
    records = p.review_fragments(facts)
    assert not any('combined_text' in r for r in records)
    assert p.projected_facts(records, facts) == facts


@pytest.mark.parametrize('bad', ['skip', 'negative', 'duplicate', 'total', 'start', 'source', 'drop_all'])
def test_invalid_skip_indices_or_offsets_are_never_accepted(bad):
    facts, (labels, array, text) = example()
    r = next(r for r in p.review_fragments(facts) if r.get('combined_text', {}).get('skip'))
    meta = r['combined_text']
    if bad == 'skip':
        meta['skip'].append(len(r['value']))
    elif bad == 'negative':
        meta['skip'] = [-1]
    elif bad == 'duplicate':
        meta['skip'] += meta['skip'][:1]
    elif bad == 'source':
        facts[labels] = 'X' * len(facts[labels])
    elif bad == 'drop_all':
        meta['skip'] = list(range(len(r['value'])))
    else:
        meta[bad] -= 1
    with pytest.raises(p.EvidencePagingError):
        p.projected_facts([r], facts)


def test_source_audit_pages_explain_each_combined_view_without_change_to_raw_facts():
    facts, _ = example('gene_ids')
    draft = {'recommendations':[{'candidate_id':'x'}], 'summary':'ok', 'size_reason':'present'}
    entry = {'id':'x','facts':facts}
    pages = list(p.source_audit_requests(entry, {}, draft))
    assert any('combined_text' in x.get('record_guide','') for x in pages)
    assert all('combined_text' in x.get('record_guide','') for x in pages
               if any('combined_text' in r for r in x['records']))
    assert p.projected_facts([r for page in pages for r in page['records']], facts) == facts


@pytest.mark.parametrize("empty_bin", [False, True])
def test_two_lists_with_overlapping_items_preserve_every_field(empty_bin):
    facts, (labels, array, text) = example()
    smaller = facts[array][:75] if not empty_bin else []
    prior = [f"earlier {i}" for i in range(900)] + smaller
    facts[array.replace("3mm", "2mm")] = prior
    facts[text.replace("3mm", "2mm")] = ",".join(prior)
    facts[labels] = ",".join(dict.fromkeys(prior + facts[array]))
    result = p.review_fragments(facts)
    assert {r['path'] for r in result if 'combined_text' in r} == {array}
    assert p.projected_facts(result, facts) == facts


def test_combined_view_cannot_hide_a_repetition_in_bin_or_alias():
    facts, (labels, array, text) = example()
    facts[array].insert(32, facts[array][5])
    facts[text] = ','.join(facts[array])
    records = p.review_fragments(facts)
    assert not any('combined_text' in r for r in records)
    assert p.projected_facts(records, facts) == facts
