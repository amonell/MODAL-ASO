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
