"""A summary may shorten evidence names, but must not create missing sources."""

from copy import deepcopy

import pytest

from aso_agents import shortlist_review as review
from aso_agents.shortlist_evidence import compact_packet, evidence_catalog, fact_value
from aso_agents.shortlist_facts import audit_reference_errors, reference_error
from test_shortlist_review import pool


def test_absent_overview_sections_do_not_look_like_recorded_results():
    row, = pool(1)
    del row['candidate_assessment']['off_target']
    original = deepcopy(row)
    entry, = evidence_catalog([row]).values()
    assert row == original
    summary, = entry['overview']
    assert set(summary) == {'context', 'binding_and_objective', 'length', 'evidence_status',
                            'unavailable_evidence'}
    assert summary['context'] == 0 and summary['unavailable_evidence'] == ['target_RNA_accessibility']
    assert fact_value(entry, '/contexts/0/candidate_assessment/unavailable_evidence') == summary['unavailable_evidence']
    assert all(not k.startswith('/contexts/0/activity') for k in entry['facts'])
    assert compact_packet([entry], include_overviews=True)['candidate_overviews'][0]['contexts'] == [summary]


@pytest.mark.parametrize('supplied', [None, {}, {'status': None}, {'contexts': []}, {'contexts': None},
                                       {'conditions': None, 'minimum_predicted_inhibition_percent': 0}])
def test_overview_preserves_explicit_null_empty_and_zero(supplied):
    row, = pool(1)
    row.update(gc_fraction=0, exon_identity_evidence=None, oligoai_evaluation=supplied)
    row['candidate_assessment'].update(splice_safeguards=None, off_target={}, native_prediction=0)
    entry, = evidence_catalog([row]).values()
    summary, = entry['overview']
    assert summary['activity'] == supplied
    assert summary['gc_fraction'] == summary['native_prediction'] == 0
    assert summary['exon_identity'] is None and summary['splice_safeguards'] is None
    assert summary['off_target'] == {}
    assert fact_value(entry, '/contexts/0/gc_fraction') == 0
    assert fact_value(entry, '/contexts/0/exon_identity_evidence') is None


def test_summary_paths_cannot_supply_a_citation_even_if_the_value_is_real():
    row, = pool(1)
    row['oligoai_evaluation'] = {'status': 'recorded', 'contexts': [
        {'status': 'available', 'other_field': 'only in original'}, {'flank_padding_nt': 0}]}
    catalog = evidence_catalog([row, {k: v for k, v in row.items() if k != 'oligoai_evaluation'}])
    entry, = catalog.values()
    first, second = entry['overview']
    assert 'activity' not in second
    assert first['activity'] == {'status': 'recorded', 'contexts': [
        {'status': 'available'}, {'flank_padding_nt': 0}]}
    assert fact_value(entry, '/contexts/0/oligoai_evaluation/contexts/0/other_field') == 'only in original'
    key = entry['id']
    assert reference_error(catalog, key, '/contexts/0/oligoai_evaluation/status', {}) is None
    correction = {'sources': [{'candidate_id': key, 'path': '/contexts/0/activity/status'}]}
    error, = audit_reference_errors([correction], catalog, str, {})
    assert 'candidate_overviews' in error and '/contexts/0/activity' not in error
    for kind in ('explain', 'repair', 'audit'):
        assert 'candidate_overviews' in review._instructions(kind)


def test_real_source_precedes_an_identically_named_overview():
    row, = pool(1)
    row.update(activity={'status': 'unmeasured'}, oligoai_evaluation={'status': 'recorded'})
    catalog = evidence_catalog([row])
    key, = catalog
    pointer = '/contexts/0/activity/status'
    assert reference_error(catalog, key, pointer, {}) is None
    assert fact_value(catalog[key], pointer) == 'unmeasured'
    assert catalog[key]['overview'][0]['activity']['status'] == 'recorded'


def test_non_object_is_unavailable_in_overview_and_stays_visible_in_the_source():
    row, = pool(1)
    row['oligoai_evaluation'] = False
    row['candidate_assessment']['splice_safeguards'] = ''
    entry, = evidence_catalog([row]).values()
    summary, = entry['overview']
    assert summary['activity'] is None and summary['splice_safeguards'] is None
    assert fact_value(entry, '/contexts/0/oligoai_evaluation') is False
    assert fact_value(entry, '/contexts/0/candidate_assessment/splice_safeguards') == ''
