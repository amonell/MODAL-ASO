"""Check concurrency at the boundary between source evidence and the final report."""
from contextvars import ContextVar
from copy import deepcopy
from threading import Barrier, Event, Lock

import pytest

from aso_agents import shortlist_review as review
from aso_agents.provider_recovery import ProviderInterruption, interrupt, interruptible_turn
from aso_agents.shortlist_evidence import digest
from aso_agents.shortlist_paging import source_audit_requests


@pytest.fixture()
def example():
    entry = {'id': 'one', 'facts': {'/contexts/0/long_log': 'data ' * 90_000}}
    draft = {'summary': 'Review', 'size_reason': 'One entry.',
             'recommendations': [{'candidate_id': 'one', 'why_chosen': 'Example.'}]}
    pages = list(source_audit_requests(entry, {}, draft))
    assert len(pages) >= 4
    entry['evidence_review'] = {'source_pages_reviewed': len(pages)}
    return entry, draft, pages


def test_one_candidate_pages_share_field_workers_and_preserve_order(example, tmp_path, monkeypatch):
    entry, draft, pages = example
    before = deepcopy((entry, draft))
    monkeypatch.setattr(review, 'MAX_WORKERS', 2)
    context = ContextVar('review_id')
    context.set('saved')
    first = Barrier(2, timeout=5)
    next_page = Event()
    lock = Lock()
    calls = []
    active = peak = 0

    def field(index, part):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        first.wait()
        with lock:
            active -= 1
        return part

    def call(kind, payload, schema, check, directory, configuration):
        nonlocal active, peak
        assert context.get() == 'saved'
        assert kind == 'evidence_audit'
        number = payload['page']
        assert payload == pages[number - 1]
        with lock:
            active += 1
            peak = max(peak, active)
        if number == 1:
            first.wait()
            assert next_page.wait(timeout=5)
        issue = {'record_ids': [payload['records'][0]['id']], 'field': 'why_chosen',
                 'problem': 'Page %d' % number}
        response = {'issues': [issue], 'reviewed_count': len(payload['records'])}
        assert check(response) == []
        assert check({**response, 'issues': [{**issue, 'record_ids': [999999]}]})
        with lock:
            calls.append(number)
            active -= 1
        if number == 2:
            next_page.set()
        return response

    monkeypatch.setattr(review, '_call', call)
    fields, sources = review._audit_draft(['field'], field, [entry], {}, draft, tmp_path, {})
    assert fields == ['field'] and active == 0 and peak == 2
    assert calls.index(2) < calls.index(1)
    assert sorted(calls) == list(range(1, len(pages) + 1))
    (key, findings, receipt), = sources
    assert key == 'one' and receipt['draft_sha256'] == digest(draft)
    assert [item['problem'] for item in findings] == [f"Page {p['page']}" for p in pages]
    assert receipt['passes'] == [
        {'input_sha256': digest(p), 'reviewed_count': len(p['records']), 'issue_count': 1}
        for p in pages]
    assert (entry, draft) == before


def test_interrupt_precedes_field_error_and_stops_new_pages(example, tmp_path, monkeypatch):
    entry, draft, _ = example
    monkeypatch.setattr(review, 'MAX_WORKERS', 2)
    joined = Barrier(2, timeout=5)
    calls = []

    def field(*args):
        joined.wait()
        raise review.ReviewUnavailable('missing_text')

    def call(kind, payload, *args):
        calls.append(payload['page'])
        joined.wait()
        interrupt('spending_limit', 'paused')

    monkeypatch.setattr(review, '_call', call)
    with pytest.raises(ProviderInterruption) as exc, interruptible_turn():
        review._audit_draft(['field'], field, [entry], {}, draft, tmp_path, {})
    assert exc.value.pause_batch and exc.value.reason == 'spending_limit'
    assert calls == [1]


def test_resume_after_provider_pause_keeps_accepted_pages(example, tmp_path, monkeypatch):
    entry, draft, pages = example
    monkeypatch.setattr(review, 'MAX_WORKERS', 2)
    first_two = Barrier(2, timeout=5)
    calls = []

    def model(kind, payload, schema):
        number = payload['page']
        calls.append(number)
        if number in (1, 2) and calls.count(number) == 1:
            first_two.wait()
            if number == 2:
                interrupt('temporary', 'retry later')
        return {'reviewed_count': len(payload['records']), 'issues': []}, []

    monkeypatch.setattr(review, '_model_call', model)
    def run():
        return review._audit_draft(['text'], lambda *_: 'ok', [entry], {}, draft, tmp_path, {})

    with pytest.raises(ProviderInterruption), interruptible_turn():
        run()
    fields, sources = run()
    assert fields == ['ok']
    assert sources[0][2]['source_pages_checked'] == len(pages)
    assert sorted(calls) == sorted([2, *range(1, len(pages) + 1)])
    assert run() == (fields, sources)
    assert len(calls) == len(pages) + 1


@pytest.mark.parametrize('delta', [-1, 1])
def test_mismatched_page_inventory_cannot_pass(example, tmp_path, monkeypatch, delta):
    entry, draft, _ = example
    entry['evidence_review']['source_pages_reviewed'] += delta
    monkeypatch.setattr(review, '_call', lambda kind, payload, *args:
                        {'reviewed_count': len(payload['records']), 'issues': []})
    with pytest.raises(review.ReviewUnavailable, match='source_audit_page_count_changed'):
        review._audit_draft(['text'], lambda *_: 'ok', [entry], {}, draft, tmp_path, {})
