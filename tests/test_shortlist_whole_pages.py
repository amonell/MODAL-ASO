"""Batch whole source pages only when the same record choices remain available."""
from copy import deepcopy
import json

import pytest

from aso_agents import shortlist_paging as pg
from aso_agents.response_context import decode_response_context, render_response_context


def input_row(count=52, repeat=True):
    # The common header is repeated in the source. The observations are distinct.
    facts = {f'/contexts/0/fields/f{i}':
             (('A' if repeat else str(i).zfill(2)) * (2400 if repeat else 1200))
             for i in range(count)}
    return {'id': 'item', 'identity': ['item'], 'facts': facts}


def limits(pages, facts):
    return [min(pg.FACTS_PER_SELECTION, max(1, len(p) // 2),
                max(1, (pg.COMPARISON_CHARACTERS // len(pages) - 2)
                    // max(pg.encoded_size(pg.projected_facts([r], facts)) for r in p)))
            for p in pages]


def draft():
    return {'summary': 'text', 'size_reason': 'count', 'recommendations': [{'candidate_id': 'item'}]}


@pytest.mark.parametrize('count', [52, 100])
def test_whole_tail_retains_every_id_previous_choice_and_audit(count):
    row = input_row(count)
    before = deepcopy(row)
    records = pg.review_fragments(row['facts'])
    pages = pg.evidence_pages(records)
    assert len(pages) == (2 if count == 52 else 3)
    budget = limits(pages, row['facts'])
    ids = {r['id'] for p, n in zip(pages, budget) for r in p[:n]}
    calls = []

    def pick(kind, payload, schema, validate, *_):
        assert kind == 'evidence'
        if payload['review_scope']['phase'] == 'source':
            calls.append(payload)
        present = [r['id'] for r in payload['records']]
        assert schema['properties']['selected_ids']['items']['enum'] == present
        reply = {'reviewed_count': len(present), 'selected_ids': [k for k in present if k in ids]}
        assert not validate(reply)
        assert validate({**reply, 'reviewed_count': len(present) - 1})
        assert validate({**reply, 'selected_ids': [count+1]})
        return reply

    reviewed = pg.review_large_entry(row, {}, None, {}, pick)
    assert [p['selection_limit'] for p in calls] == budget[:-2] + [sum(budget[-2:])]
    assert calls[-1]['records'] == pages[-2] + pages[-1]
    assert [r for p in calls for r in p['records']] == records
    assert reviewed['review_facts'] == pg.projected_facts([r for r in records if r['id'] in ids], row['facts'])
    assert row == before
    audited = list(pg.source_audit_requests(reviewed, {}, draft()))
    assert len(audited) == len(calls) == reviewed['evidence_review']['source_pages_reviewed']
    assert [r for p in audited for r in p['records']] == records
    for i,(choice,audit) in enumerate(zip(calls,audited), 1):
        assert choice['records'] == audit['records']
        assert audit['page'] == i and audit['page_count'] == len(calls)
        assert audit['record_count'] == len(choice['records'])
        for p in (audit, choice):
            encoded = json.loads(render_response_context(p, share_records=True, record_min_bytes=24_000))
            restored = decode_response_context(encoded) if 'context_encoding' in encoded else encoded
            assert restored == p
            assert pg.encoded_size(encoded) < pg.PAGE_CHARACTERS
    assert pg.projected_facts([r for p in audited for r in p['records']], row['facts']) == row['facts']


def test_no_batch_when_raw_ceiling_or_shared_size_exceeded():
    for row in (input_row(52, False), input_row(85)):
        original = pg.evidence_pages(pg.review_fragments(row['facts']))
        assert len(original) == 2
        assert [p['records'] for p in pg.source_audit_requests(row, {}, draft())] == original


@pytest.mark.parametrize('page_limit, comparison_limit', [(11_000, 24_000), (120_000, 6_000)])
def test_custom_budgets_keep_original_groups_during_selection_and_audit(page_limit, comparison_limit):
    row = input_row()
    received = []

    def empty(kind, payload, *_):
        received.append(payload['records'])
        return {'selected_ids': [], 'reviewed_count': len(payload['records'])}

    reviewed = pg.review_large_entry(row, {}, None, {}, empty, page_limit=page_limit, comparison_limit=comparison_limit)
    assert received == pg.evidence_pages(pg.review_fragments(row['facts']), limit=page_limit)
    assert all(pg.encoded_size(page) <= page_limit for page in received)
    assert [p['records'] for p in pg.source_audit_requests(reviewed, {}, draft())] == received


def test_combining_pages_cannot_remove_the_original_selection_allowance(monkeypatch):
    row = input_row(65)
    records = pg.review_fragments(row['facts'])
    pages = pg.evidence_pages(records)
    budget = limits(pages, row['facts'])
    monkeypatch.setattr(pg, 'FACTS_PER_SELECTION', max(budget))
    assert len(pages) == 2
    assert pg._source_pages(records, row['facts']) == (pages, None)
