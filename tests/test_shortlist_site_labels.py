"""Render only labels recorded for the member about to be reviewed."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_review as review
from aso_agents import shortlist_facts as facts
from test_shortlist_review import model, pool, run


def test_display_site_labels_from_saved_fields_only():
    entry = {'facts': {
        '/contexts/0/site_label': 'donor@123',
        '/contexts/1/candidate_assessment/splice_safeguards/reports/0/label': 'acceptor@321',
        '/contexts/1/source_annotations/splice_site_deltas/3/canonical_label': 'donor@505',
        '/contexts/1/user_notes/label': 'donor@111',
        '/contexts/1/source_annotations/splice_site_deltas/3/display_label': 'see donor@222',
        '/contexts/1/route_label': 'donor@0987',
        '/contexts/1/summary': 'acceptor@999',
        '/contexts/1/notes': ['donor@789']}}
    original = deepcopy(entry)
    labels = facts.recorded_site_labels(entry)
    assert labels == {'donor@123', 'acceptor@321', 'donor@505'}
    text = 'The donor@123 signal and the acceptor@321 signal differ (donor@505).'
    expected = 'The donor (position 123) signal and the acceptor (position 321) signal differ (donor (position 505)).'
    assert facts.display_site_labels(text, labels, 450) == expected
    assert facts.display_site_labels(expected, labels, 450) == expected
    assert facts.display_site_labels(text, labels, len(expected)-1) == text
    assert facts.display_site_labels(text, labels, len(expected)) == expected
    assert entry == original


@pytest.mark.parametrize('text', [
    'donor@1234', 'donor@0123', 'donor@123.4', 'donor@123.abc', 'donor@123+5',
    'donor@123:456', 'donor@123-124', 'donor@123/45', 'donor@123,456', 'donor@123e5',
    'DONOR@123', 'acceptor@123', 'donor@0', 'https://donor@123/', 'a_donor@123',
    'donor@123\u2013124', '/contexts/0/donor@123', 'donor@123.invalid', 'donor@123*4',
])
def test_do_not_rewrite_unrecognized_or_compound_references(text):
    assert facts.display_site_labels(text, {'donor@123'}, 450) == text


def test_recorded_site_is_rendered_before_the_full_audit(tmp_path, monkeypatch):
    rows = pool(2)
    for row in rows:
        row['site_label'] = 'acceptor@2345'
        row['safeguard_report'] = [{'label': 'donor@6789'}]
    sent, audits = [], []

    def call(kind, payload, schema):
        assert kind != 'repair', 'formatting alone should not need a rewrite'
        reply, metadata = model(kind, payload, schema)
        if kind == 'explain':
            reply['summary'] = 'Both entries cover the acceptor@2345 region.'
            reply['recommendations'][0]['tradeoff'] = 'Evidence at donor@6789 varies.'
            sent.append(deepcopy(reply))
        if kind == 'audit':
            audits.append(deepcopy(payload))
        return reply, metadata

    monkeypatch.setattr(review, '_model_call', call)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    audit, = audits
    original, = sent
    assert audit['draft']['summary'] == 'Both entries cover the acceptor (position 2345) region.'
    first = audit['draft']['recommendations'][0]
    assert first['tradeoff'] == 'Evidence at donor (position 6789) varies.'
    assert first['evidence_paths'] == original['recommendations'][0]['evidence_paths']
    assert first['comparison_evidence'] == original['recommendations'][0]['comparison_evidence']
    assert first['candidate_id'] == original['recommendations'][0]['candidate_id']
    assert receipt['recommendations'][first['candidate_id']]['tradeoff'] == first['tradeoff']
    assert all(row['site_label'] == 'acceptor@2345' for row in rows)


def test_another_members_label_still_requires_clarification_in_candidate_prose(tmp_path, monkeypatch):
    rows = pool(2)
    rows[0]['site_label'] = 'donor@4567'
    rows[1]['site_label'] = 'donor@7654'
    other = {review.molecule_id(rows[i]): rows[1-i]['site_label'] for i in range(2)}
    calls = []
    def call(kind, payload, schema):
        reply, metadata = model(kind, payload, schema)
        if kind == 'explain':
            entry = reply['recommendations'][0]
            entry['why_chosen'] = 'It overlaps ' + other[entry['candidate_id']] + '.'
        if kind == 'repair':
            calls.append(payload['repair_fields'])
            reply['recommendations'][0]['why_chosen'] = 'The recorded search was complete.'
        return reply, metadata
    monkeypatch.setattr(review, '_model_call', call)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert len(calls) == 1 and list(calls[0].values()) == [['why_chosen']]
