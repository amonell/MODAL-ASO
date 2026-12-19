"""Check that a recorded genome search keeps its limits in the displayed sentence."""
from copy import deepcopy

import pytest

from aso_agents.shortlist_evidence import evidence_catalog, fact_value
from aso_agents.shortlist_facts import (count_edit_requirements, render_phrases,
                                        resolve_citations, verified_phrases)
from test_shortlist_review import pool


def row_with_screen():
    row, = pool(1)
    row['candidate_assessment']['off_target'] = {
        'status': 'complete_within_declared_scope', 'search_status': 'complete',
        'species_statuses': {'organism': 'complete'}, 'counts_by_mismatch': [0.0, 1, 12, None],
        'mismatch_budget': 2, 'unit': 'loci',
        'references_by_species': {'organism': {
            'species': 'organism', 'assembly': 'build17', 'mismatch_budget': 2,
            'mapping_mode': 'Bowtie ungapped genomic placements, both strands',
            'count_unit': 'genomic_loci', 'target_exclusion': 'intended genomic placement only',
            'junction_search': 'not performed by genomic tiling'}}}
    return row


def test_complete_genomic_count_phrase_binds_every_bin_and_the_search_scope():
    row = row_with_screen()
    catalog = evidence_catalog([row])
    owner, = catalog
    before = deepcopy(catalog)
    phrases = verified_phrases(catalog, [owner], {})
    assert before == catalog
    handle, = phrases
    item = dict(candidate_id=owner, why_chosen='First.', panel_role='Third.',
                tradeoff=handle+'.', evidence_paths=[], comparison_evidence=[])
    assert render_phrases(item, phrases) == []
    assert resolve_citations(item, catalog, str, {}) == []
    assert item['tradeoff'] == (
        'Excluding the intended site, Bowtie found 0 loci with an exact match, 1 with one mismatch '
        'and 12 with two mismatches (ungapped search of both strands of build17, '
        'exon junctions were not searched).')
    sources = {p: fact_value(catalog[owner], p) for p in item['evidence_paths']}
    prefix = '/contexts/0/candidate_assessment/off_target/'
    counts = [prefix+f'counts_by_mismatch/{i}' for i in range(3)]
    assert [sources[p] for p in counts] == [0, 1, 12]
    assert prefix+'counts_by_mismatch/3' not in sources
    for field in ('count_unit', 'assembly', 'mapping_mode', 'target_exclusion', 'junction_search', 'mismatch_budget'):
        assert prefix+'references_by_species/organism/'+field in sources
    edits = [{'selection_impact': 'text_only', 'candidate_id': owner, 'field': 'tradeoff',
              'replacement': 'Correct the counts.', 'sources': [
                  {'candidate_id': owner, 'path': path} for path in counts]}]
    assert count_edit_requirements({'recommendations': [item]}, edits, phrases, str) == {
        owner: {'tradeoff': [handle]}}


@pytest.mark.parametrize('limit', range(4))
def test_recorded_limit_decides_which_mismatch_classes_can_be_named(limit):
    row = row_with_screen()
    data = row['candidate_assessment']['off_target']
    data['mismatch_budget'] = data['references_by_species']['organism']['mismatch_budget'] = limit
    data['counts_by_mismatch'] = [1, 2, 3, 4][:limit+1] + [None]*(3-limit)
    catalog = evidence_catalog([row])
    phrase, = verified_phrases(catalog, list(catalog), {}).values()
    assert '1 locus with an exact match' in phrase['text']
    assert 'exon junctions were not searched' in phrase['text']
    for i, text in enumerate(('one mismatch', 'two mismatches', 'three mismatches'), 1):
        assert (text in phrase['text']) == (i <= limit)
    assert len(phrase['text']) < 240


@pytest.mark.parametrize('field,value', [
    ('mapping_mode', 'gapped'), ('assembly', '[[F0]]'), ('assembly', None),
    ('target_exclusion', 'whole gene'), ('species', 'different'),
    ('mismatch_budget', 1), ('junction_search', 'additional junction data'), ('count_unit', 'genes')])
def test_cannot_assert_a_genome_search_from_a_different_or_missing_source(field, value):
    row = row_with_screen()
    row['candidate_assessment']['off_target']['references_by_species']['organism'][field] = value
    catalog = evidence_catalog([row])
    phrases = verified_phrases(catalog, list(catalog), {})
    assert all('Bowtie' not in p['text'] for p in phrases.values())


@pytest.mark.parametrize('mode', ['incomplete', 'problem', 'different_species', 'extra_species', 'missing_count',
                                 'inconsistent_budget', 'missing_provenance', 'multi_context', 'wrong_unit'])
def test_no_combined_genome_count_claim_for_ambiguous_screens(mode):
    row = row_with_screen()
    source = row['candidate_assessment']['off_target']
    if mode == 'incomplete':
        source['search_status'] = 'incomplete_or_censored'
    elif mode == 'problem':
        source['incomplete_reasons'] = ['reference missing']
    elif mode == 'different_species':
        source['species_statuses'] = {'another': 'complete'}
    elif mode == 'extra_species':
        source['references_by_species']['another'] = {'species': 'another'}
    elif mode == 'missing_count':
        source['counts_by_mismatch'][1] = None
    elif mode == 'inconsistent_budget':
        source['counts_by_mismatch'][-1] = 2
    elif mode == 'missing_provenance':
        del source['references_by_species']
    elif mode == 'wrong_unit':
        source['unit'] = 'transcripts'
    catalog = evidence_catalog([row, deepcopy(row)] if mode == 'multi_context' else [row])
    phrases = verified_phrases(catalog, list(catalog), {})
    assert all('Bowtie' not in p['text'] for p in phrases.values())
    if mode == 'missing_count':
        assert all('one mismatch' not in p['text'] for p in phrases.values())


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), True, -2, 1.5])
def test_malformed_count_does_not_invent_an_exact_measurement(invalid):
    row = row_with_screen()
    data = row['candidate_assessment']['off_target']
    data['counts_by_mismatch'][0] = invalid
    catalog = evidence_catalog([row])
    phrases = verified_phrases(catalog, list(catalog), {})
    assert all('exact match' not in p['text'] and 'exact sequence match' not in p['text']
               for p in phrases.values())
