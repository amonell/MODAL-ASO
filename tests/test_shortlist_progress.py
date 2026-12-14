"""The detail review may split the user's shortlist into several smaller groups."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_review as review
from test_shortlist_review import model, pool, run


def test_progress_for_a_small_review_group_still_shows_the_total(monkeypatch, tmp_path):
    messages = []

    def capture(_, message, **data):
        if data.get('phase') in ('explaining', 'auditing'):
            messages.append((message, data))

    monkeypatch.setattr(review, '_progress', capture)
    monkeypatch.setattr(review, '_model_call', model)
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 2)
    _, _, receipt = run(pool(5), tmp_path, {'candidate_limit': 3})
    assert receipt['status'] == 'completed'
    assert len(receipt['selected_ids']) == 3
    for phase in ('explaining', 'auditing'):
        stage = [(text, data) for text, data in messages if data['phase'] == phase]
        assert any('ASOs 1–2 of 3' in text for text, _ in stage)
        assert any('ASO 3 of 3' in text for text, _ in stage)
        assert all(data['total'] == 3 and '1 ASOs' not in text for text, data in stage)


@pytest.mark.parametrize('field', ['summary', 'size_reason'])
def test_combining_separate_reviews_rejects_unexpanded_markers(monkeypatch, tmp_path, field):
    attempts = []
    checked = []

    def respond(kind, payload, schema):
        response, metadata = model(kind, payload, schema)
        if kind == 'summarize':
            attempts.append(deepcopy(payload))
            if len(attempts) == 1:
                response[field] += ' [F3].'
        if kind == 'audit_summary':
            checked.append(deepcopy(payload))
        return response, metadata

    monkeypatch.setattr(review, '_model_call', respond)
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 2)
    _, _, result = run(pool(5), tmp_path, {'candidate_limit': 3})
    assert result['status'] == 'completed'
    assert '[F3]' not in result[field]
    assert len(attempts) == 2 and 'plain prose' in ' '.join(attempts[1]['corrections_needed'])
    assert len(checked) == 1


@pytest.mark.parametrize('size', [1, 5, 127])
def test_large_source_progress_counts_only_finished_entries(monkeypatch, tmp_path, size):
    from aso_agents import shortlist_paging as paging

    observations = []
    finished = []
    entries = {str(i): {'id': str(i), 'eligible': True, 'identity': (str(i),),
                        'facts': {'/source': i}} for i in range(size)}
    entries['skipped'] = {'id': 'skipped', 'eligible': False}

    def review_one(kind, payload, *args):
        finished.append(payload['molecule']['id'])
        return {'reviewed_count': len(payload['records']), 'selected_ids': []}

    def capture(directory, message, **details):
        assert details['phase'] == 'evidence_review' and details['total'] == size
        assert details['reviewed'] <= len(finished)
        assert '1 ASOs' not in message
        observations.append((message, details['reviewed']))

    monkeypatch.setattr(review, '_progress', capture)
    monkeypatch.setattr(paging, 'needs_paging', lambda *a: True)
    monkeypatch.setattr(review, '_call', review_one)
    output = review._page_large_evidence(entries, {}, tmp_path, {})
    assert output['skipped'] == entries['skipped']
    assert len(finished) == size == sum(bool(e.get('evidence_review')) for e in output.values())
    assert observations[0][1] == 0 and observations[-1][1] == size
    assert observations[-1][0].endswith(f'{size} of {size} ASOs.' if size > 1 else '1 ASO.')
    counts = [n for text, n in observations]
    assert counts == sorted(set(counts)) and len(counts) <= 22


def test_interrupted_source_review_never_claims_completion(monkeypatch, tmp_path):
    from aso_agents import shortlist_paging as paging
    from aso_agents.provider_recovery import ProviderInterruption

    observed = []

    def review_entry(kind, payload, *args):
        if payload['molecule']['id'] == '1':
            raise ProviderInterruption('transport', 'No result received')
        return {'reviewed_count': len(payload['records']), 'selected_ids': []}

    monkeypatch.setattr(review, '_progress', lambda _, text, **data: observed.append(data['reviewed']))
    monkeypatch.setattr(review, 'MAX_WORKERS', 1)
    monkeypatch.setattr(paging, 'needs_paging', lambda *a: True)
    monkeypatch.setattr(review, '_call', review_entry)
    entries = {str(i): {'id': str(i), 'eligible': True, 'identity': (str(i),),
                        'facts': {'/source': i}} for i in range(3)}
    with pytest.raises(ProviderInterruption):
        review._page_large_evidence(entries, {}, tmp_path, {})
    assert observed == [0, 1]
