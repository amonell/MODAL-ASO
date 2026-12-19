"""Evidence handles, targeted edits, and independent final review."""
from copy import deepcopy

import pytest

from aso_agents import shortlist_review as review
from aso_agents.shortlist_evidence import citation, evidence_catalog, panel_binding_geometry
from aso_agents.shortlist_facts import (apply_mismatch_findings, audit_reference_errors, render_phrases,
    resolve_citations, sourced_audit_edit, verified_phrases)
from test_shortlist_review import model, pool, run


@pytest.mark.parametrize("impact,expected", [
    ("text_only", False), ("uncertain", True), ("reconsider", True), (None, True)])
def test_page_corrections_reopen_selection_only_when_membership_is_in_question(impact, expected):
    finding = {"candidate_id": "a", "field": "tradeoff", "selection_impact": impact,
               "problem": "Clarify scope.", "sources": []}
    checks = [{"biological_interpretation_supported": True, "tradeoffs_relevant_to_goal": True}]
    audit = {"checks": checks, "issues": [finding]}
    assert review._needs_selection_review(audit, [finding]) is expected
    assert review._needs_selection_review(audit, [{"selection_impact": "reconsider"}])
    for key in checks[0]:
        assert review._needs_selection_review({**audit, "checks": [{**checks[0], key: False}]}, [finding])


def test_text_correction_still_needs_repair_and_full_independent_audit(tmp_path, monkeypatch):
    calls = []

    def edit(kind, payload, schema):
        outcome, metadata = model(kind, payload, schema)
        calls.append(kind)
        if kind == "repair":
            outcome["recommendations"][0]["tradeoff"] = "RNA accessibility has not been assessed for this ASO."
        if kind == "audit" and calls.count(kind) == 1:
            member = payload["draft"]["recommendations"][0]["candidate_id"]
            rejected = next(row for row in outcome["field_reviews"]
                            if row["candidate_id"] == member and row["field"] == "tradeoff")
            rejected.update(supported=False, evidence_statement="State the scope of this comparison.")
            outcome["issues"] = [{"candidate_id": member, "field": "tradeoff",
                                  "problem": "Clarify scope.", "selection_impact": "text_only"}]
        return outcome, metadata

    monkeypatch.setattr(review, "_model_call", edit)
    _, _, result = run(pool(2), tmp_path, {"candidate_limit": 1}, review_strategy="auto")
    assert calls.count("audit") == 2 and calls.count("repair") == 1
    assert "selection_reconsideration" not in calls
    assert result["status"] == "completed"


@pytest.mark.parametrize('fields', [{}, {'/contexts/0/score': None}])
def test_sparse_comparisons_name_the_missing_cell_and_keep_measured_zero(fields):
    path = '/contexts/0/score'
    entries = {'a': {'facts': {path: 0}}, 'b': {'facts': fields}}
    aliases = {path: 'f_7'}

    def expand(raw):
        return path if raw == 'f_7' else raw

    comparison = {'candidate_id': 'b', 'path': path}
    item = {'candidate_id': 'a', 'evidence_paths': ['f_7'], 'comparison_evidence': [comparison]}
    original = deepcopy(item)
    errors = resolve_citations(item, entries, expand, aliases)
    assert len(errors) == 1 and 'a/comparison_evidence/0' in errors[0]
    assert 'f_7 is unavailable for b' in errors[0]
    assert item == original
    correction = {'sources': [{'candidate_id': 'a', 'path': 'f_7'}, comparison]}
    hints = audit_reference_errors([correction], entries, expand, aliases)
    assert len(hints) == 1 and 'review_corrections/0/sources/1' in hints[0]
    assert 'unavailable for b' in hints[0]
    item['comparison_evidence'] = []
    assert resolve_citations(item, entries, expand, aliases) == []
    assert item['evidence_paths'] == [path]


def test_retry_preserves_other_corrected_entries_and_checks_the_entire_patch(tmp_path, monkeypatch):
    packet = {'repair_candidate_ids': ['first', 'second', 'third'], 'repair_panel': True,
              'repair_fields': {key: ['tradeoff'] for key in ['first', 'second', 'third']}}
    calls, checked = [], []

    def revise(kind, payload, schema):
        calls.append(deepcopy(payload))
        ids = payload['repair_candidate_ids']
        panel = payload['repair_panel']
        return {'summary': 'Kept' if panel else None, 'size_reason': 'Same' if panel else None,
            'recommendations': [{'candidate_id': key, 'tradeoff': 'edit ' + str(len(calls)),
                'why_chosen': 'Reason.', 'panel_role': 'Role.', 'evidence_paths': ['/example'],
                'comparison_evidence': []} for key in ids]}, []

    def check(response):
        checked.append(deepcopy(response))
        return {1: ['first/tradeoff is too long.', 'third/panel_role is incomplete.'],
                2: ['third/comparison_evidence/0: Invalid.']}.get(len(checked), [])

    monkeypatch.setattr(review, '_model_call', revise)
    final = review._call('repair', packet, review.PATCH_SCHEMA, check, tmp_path, {})
    assert [p['repair_candidate_ids'] for p in calls] == [
        ['first', 'second', 'third'], ['first', 'third'], ['third']]
    assert not calls[1]['repair_panel'] and list(calls[-1]['repair_fields']) == ['third']
    assert all(len(p['recommendations']) == 3 and p['summary'] == 'Kept' for p in checked)
    assert [row['tradeoff'] for row in final['recommendations']] == ['edit 2', 'edit 1', 'edit 3']
    receipt = review._read(next((tmp_path / 'recommendation_review/components').glob('*.json')))
    assert len(receipt['attempts'][1]['candidate_revision']['recommendations']) == 2
    assert receipt['attempts'][1]['response'] == checked[1] and receipt['response'] == final


@pytest.mark.parametrize('error', ['panel/summary is invalid.', 'Invalid response.', 'unknown/field is invalid.'])
def test_unscoped_problem_cannot_narrow_repair(error):
    request = {'repair_candidate_ids': ['a', 'b'], 'repair_fields': {'a': ['tradeoff'], 'b': ['tradeoff']},
               'previous_response': {'recommendations': [{'candidate_id': 'a'}, {'candidate_id': 'b'}]},
               'corrections_needed': ['a/tradeoff invalid.', error]}
    assert review.focus_repair(request) is None


@pytest.mark.parametrize('keys,summary', [(['b'], None), (['a', 'b'], None), ([], None),
                                           (['a', 'a'], None), (['a'], 'Rewrite')])
def test_targeted_retry_rejects_extra_missing_or_duplicated_members_and_panel_changes(keys, summary):
    prior = {'recommendations': [{'candidate_id': 'a'}, {'candidate_id': 'b'}]}
    revision = {'summary': summary, 'size_reason': None, 'recommendations': [{'candidate_id': k} for k in keys]}
    with pytest.raises(ValueError):
        review.merge_repair(prior, revision, ['a'])
    assert prior == {'recommendations': [{'candidate_id': 'a'}, {'candidate_id': 'b'}]}


@pytest.mark.parametrize('candidate,path', [('unknown text', 'f_1'), ('b', 'invalid text'), ('b', '/contexts/0/bins/3')])
def test_unknown_references_stay_invalid_and_untrusted_input_is_not_repeated(candidate, path):
    entries = {key: {'facts': {'/contexts/0/bins': [0, 2]}} for key in ('a', 'b')}
    item = {'candidate_id': 'a', 'evidence_paths': ['/contexts/0/bins/0'],
            'comparison_evidence': [{'candidate_id': candidate, 'path': path}]}
    errors = resolve_citations(item, entries, lambda x: x, {})
    assert len(errors) == 1 and 'a/comparison_evidence/0' in errors[0]
    assert 'text' not in errors[0] and 'unavailable' not in errors[0]


def test_corrected_sparse_column_is_reaudited_with_no_phantom_comparison(tmp_path, monkeypatch):
    rows = pool(2)
    rows[0]['optional_score'] = 0
    records = evidence_catalog(rows)
    own, other = list(records)
    path = '/contexts/0/optional_score'
    audits, repairs = [], []

    def reviewer(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit':
            audits.append(deepcopy(payload))
            if len(audits) == 1:
                issue = {'candidate_id': own, 'field': 'tradeoff',
                         'problem': 'Indicate which entries have a recorded score.',
                         'selection_impact': 'text_only', 'replacement': 'Only one score is recorded.',
                         'sources': [{'candidate_id': cid, 'path': path} for cid in (own, other)],
                         'superseded_sources': []}
                result['issues'] = [issue]
                check = next(x for x in result['checks'] if x['candidate_id'] == own)
                check['facts_and_citations_match'] = False
                field = next(x for x in result['field_reviews']
                             if x['candidate_id'] == own and x['field'] == 'tradeoff')
                field.update(supported=False, evidence_statement='Only one score was available.')
        elif kind == 'repair':
            repairs.append(deepcopy(payload))
            entry = next(x for x in result['recommendations'] if x['candidate_id'] == own)
            entry['tradeoff'] = 'A score was recorded for only one panel member.'
            entry['evidence_paths'] = [path]
            if len(repairs) == 1:
                entry['comparison_evidence'] = [{'candidate_id': other, 'path': path}]
        return result, metadata

    monkeypatch.setattr(review, '_model_call', reviewer)
    _, _, outcome = run(rows, tmp_path)
    assert outcome['status'] == 'completed' and len(repairs) == len(audits) == 2
    assert 'unavailable for ' + other in repairs[0]['invalid_suggested_sources'][0]
    assert 'comparison_evidence' in repairs[1]['corrections_needed'][0]
    item = next(x for x in audits[1]['cited_measurements'] if x['displayed_candidate'] == own)
    assert [x for x in item['citations'] if x['path'] == path] == [
        {'candidate_id': own, 'path': path, 'value': 0}]


def test_rejected_fact_names_both_owners_and_keeps_the_unedited_entry():
    phrases = {
        '[[F1]]': {'candidate_id': 'first', 'text': 'one fact',
                   'sources': [{'candidate_id': 'first', 'path': '/fact'}]},
        '[[F2]]': {'candidate_id': 'second', 'text': 'another fact',
                   'sources': [{'candidate_id': 'second', 'path': '/other'}]},
    }
    item = {'candidate_id': 'first', 'why_chosen': '[[F1]].', 'tradeoff': 'Tradeoff.',
            'panel_role': 'Compared with [[F2]].', 'evidence_paths': [], 'comparison_evidence': []}
    submitted = deepcopy(item)
    errors = render_phrases(item, phrases)
    assert len(errors) == 1
    assert all(token in errors[0] for token in ('first/panel_role', '[[F2]]', 'second', 'comparison_evidence'))
    assert item == submitted
    item['panel_role'] = 'Compared with the second entry.'
    item['comparison_evidence'] = [{'candidate_id': 'second', 'path': '/other'}]
    assert render_phrases(item, phrases) == []
    assert item['evidence_paths'] == ['/fact']
    assert item['comparison_evidence'] == [{'candidate_id': 'second', 'path': '/other'}]


def test_invalid_handle_never_injects_its_contents_back_into_the_correction():
    item = {'candidate_id': 'first', 'why_chosen': '[[untrusted text]]', 'tradeoff': 'Limitation.',
            'panel_role': 'Reason.', 'evidence_paths': [], 'comparison_evidence': []}
    errors = render_phrases(item, {})
    assert errors and 'first/why_chosen' in errors[0] and 'untrusted' not in errors[0]


def test_foreign_handle_is_repaired_before_whole_panel_audit(tmp_path, monkeypatch):
    attempts = []
    audits = []

    def reviewer(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            item = result['recommendations'][0]
            other = result['recommendations'][1]['candidate_id']
            token = next(h for h, fact in payload['verified_phrases'].items() if fact['candidate_id'] == other)
            attempts.append(deepcopy(payload))
            if len(attempts) == 1:
                item['panel_role'] += ' ' + token
        if kind == 'audit':
            audits.append(deepcopy(payload['draft']))
        return result, metadata

    monkeypatch.setattr(review, '_model_call', reviewer)
    _, _, outcome = run(pool(2), tmp_path)
    assert outcome['status'] == 'completed'
    assert len(attempts) == 2 and audits
    correction = ' '.join(attempts[1]['corrections_needed'])
    assert 'comparison_evidence' in correction and '/panel_role' in correction
    assert '[[' in attempts[1]['previous_response']['recommendations'][0]['panel_role']
    assert all('[[' not in r['panel_role'] for draft in audits for r in draft['recommendations'])


@pytest.mark.parametrize('strand,edge', [('+', '8 nt upstream and 5 nt downstream'),
                                         ('-', '5 nt upstream and 8 nt downstream')])
def test_verified_geometry_and_counts_resolve_to_original_rows(strand, edge):
    rows = pool(2)
    for i, row in enumerate(rows):
        row['strand'] = strand
        row['source_annotations'] = {'binding_site_membership': [{'label': 'declared target',
            'genomic_segments_bed0_half_open': [['chr1', 108 + i*20, 111 + i*20, 'target', 0, strand]]}]}
    catalog = evidence_catalog(rows)
    ids = list(catalog)
    phrases = verified_phrases(catalog, ids, panel_binding_geometry(catalog, ids))
    own = {ref: fact for ref, fact in phrases.items() if fact['candidate_id'] == ids[1]}
    extension = next(ref for ref, fact in own.items() if edge in fact['text'])
    relative = next(ref for ref, fact in own.items() if 'of ASO 1' in fact['text'])
    matches = next(ref for ref, fact in own.items() if 'exactly 2 mismatches' in fact['text'])
    item = {'candidate_id': ids[1], 'why_chosen': 'This ASO ' + extension + '.', 'tradeoff': matches + '.',
            'panel_role': 'It ' + relative + '.', 'evidence_paths': [], 'comparison_evidence': []}
    assert render_phrases(item, phrases) == []
    assert item['tradeoff'] == 'The screen found 1 gene with exactly 2 mismatches.'
    direction = 'downstream' if strand == '+' else 'upstream'
    assert item['panel_role'] == f'It starts 20 bp {direction} of ASO 1 on the genome.'
    assert any(path.endswith('/counts_by_mismatch/2') for path in item['evidence_paths'])
    assert any(path.endswith('/genomic_segments_bed0_half_open') for path in item['evidence_paths'])
    for pointer in item['evidence_paths']:
        assert citation(catalog[ids[1]], pointer)['source_pointer'].startswith('/rows/1/')
    assert item['comparison_evidence'] and all(ref['candidate_id'] == ids[0] for ref in item['comparison_evidence'])
    for invalid in (matches, '[[F9999]]', '[[F1', 'F1]]'):
        other = dict(item, candidate_id=ids[0], why_chosen=invalid)
        assert render_phrases(other, phrases)


@pytest.mark.parametrize('strand,direction', [('+', 'downstream'), ('-', 'upstream')])
def test_distance_across_exons_identifies_the_genomic_coordinate_system(strand, direction):
    rows = pool(2)
    cdna_starts = (43, 1046) if strand == '+' else (1046, 43)
    for row, start, cdna_start in zip(rows, (55039590, 55052748), cdna_starts):
        row.update(strand=strand, site_label=f'cDNA {cdna_start}–{cdna_start + 19}',
                   binding_intervals_bed0_half_open=[['chr1', start - 1, start + 19]])
    catalog = evidence_catalog(rows)
    ids = list(catalog)
    geometry = panel_binding_geometry(catalog, ids)
    assert abs(geometry[ids[1]]['start_shift_genomic_bp']) == 13158
    phrases = verified_phrases(catalog, ids, geometry)
    relative = next(fact for fact in phrases.values() if 'of ASO 1' in fact['text'])
    assert relative['text'] == f'starts 13,158 bp {direction} of ASO 1 on the genome'
    assert {ref['candidate_id'] for ref in relative['sources']} == set(ids)


def test_missing_or_incomparable_screening_stays_in_original_evidence():
    rows = pool(3)
    rows[0]['candidate_assessment']['off_target']['status'] = 'incomplete'
    rows[1]['candidate_assessment']['off_target']['counts_by_mismatch'] = [0, None, None, 10]
    rows.append({**deepcopy(rows[2]), 'program_id': 'different-context'})
    catalog = evidence_catalog(rows)
    phrases = verified_phrases(catalog, list(catalog), {})
    assert len(phrases) == 1
    assert next(iter(phrases.values()))['text'] == 'the screen found 0 genes with an exact sequence match'


@pytest.mark.parametrize('rounds', [1, 6])
def test_sourced_auditor_edit_rechecks_complete_text_and_replaces_wrong_citation(tmp_path, monkeypatch, rounds):
    monkeypatch.setattr(review, 'EDITORIAL_ROUNDS', rounds)
    path = '/contexts/0/candidate_assessment/off_target/counts_by_mismatch/'
    drafts, calls = [], []
    def reviewer(kind, payload, schema):
        calls.append(kind)
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            item = result['recommendations'][0]
            item['why_chosen'] = 'The screen found a two-mismatch match.'
            item['evidence_paths'] = [path + '1']
        if kind == 'audit':
            drafts.append(deepcopy(payload['draft']))
            item = payload['draft']['recommendations'][0]
            cid = item['candidate_id']
            if len(drafts) == 1:
                handle = next(key for key, v in payload['verified_phrases'].items()
                              if v['candidate_id'] == cid and 'exactly 2 mismatches' in v['text'])
                result['issues'] = [{'candidate_id': cid, 'problem': 'The citation points to the one-mismatch bin.',
                    'field': 'why_chosen', 'selection_impact': 'text_only', 'replacement': handle + '.',
                    'sources': [{'candidate_id': cid, 'path': path + '2'}],
                    'superseded_sources': [{'candidate_id': cid, 'path': path + '1'}]}]
                result['checks'][0]['facts_and_citations_match'] = False
                result['mismatch_count_claims'] = [{'candidate_id': cid, 'source_candidate_id': cid,
                    'context': 0, 'mismatches': 2, 'count': 2, 'field': 'why_chosen'}]
                field = next(r for r in result['field_reviews'] if r['candidate_id'] == cid and r['field'] == 'why_chosen')
                field.update(supported=False, evidence_statement='Use the two-mismatch bin.')
        return result, metadata
    monkeypatch.setattr(review, '_model_call', reviewer)
    _, _, result = run(pool(3), tmp_path, {'candidate_limit': 2})
    assert result['status'] == 'completed' and calls.count('audit') == 2
    assert 'repair' not in calls and 'selection_reconsideration' not in calls
    assert drafts[0]['recommendations'][1] == drafts[1]['recommendations'][1]
    item = drafts[1]['recommendations'][0]
    assert '[[' not in item['why_chosen'] and 'exactly 2 mismatches' in item['why_chosen']
    assert path + '1' not in item['evidence_paths'] and path + '2' in item['evidence_paths']


def test_reviewer_cannot_retype_a_different_count_while_fixing_the_sentence(tmp_path, monkeypatch):
    path = '/contexts/0/candidate_assessment/off_target/counts_by_mismatch/'
    drafts, repairs = [], []
    def reviewer(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit':
            drafts.append(deepcopy(payload['draft']))
            if len(drafts) == 1:
                owner = drafts[0]['recommendations'][0]['candidate_id']
                result['issues'] = [{'candidate_id': owner, 'field':'tradeoff',
                    'problem':'State the recorded scope.', 'selection_impact':'text_only',
                    'replacement':'The screen found 97 genes with one mismatch and 98 with two.',
                    'sources':[{'candidate_id':owner,'path':path+bin_id} for bin_id in ('1','2')]}]
                field = next(r for r in result['field_reviews']
                             if r['candidate_id']==owner and r['field']=='tradeoff')
                field.update(supported=False, evidence_statement='State the scope.')
        if kind == 'repair':
            item, = result['recommendations']
            handles = payload['required_count_handles'][item['candidate_id']]['tradeoff']
            assert len(handles)==2
            repairs.append(payload)
            item['tradeoff'] = ('The screen found 97 genes.' if len(repairs)==1
                                else handles[0]+', and '+handles[1]+'.')
        return result, metadata
    monkeypatch.setattr(review,'_model_call',reviewer)
    _, _, result = run(pool(3), tmp_path, {'candidate_limit':2})
    assert result['status']=='completed'
    assert len(repairs)==2 and 'verified count handles' in str(repairs[1]['corrections_needed'])
    assert len(drafts)==2 and drafts[0]['recommendations'][1]==drafts[1]['recommendations'][1]
    item = drafts[-1]['recommendations'][0]
    assert '0 genes with exactly one mismatch' in item['tradeoff']
    assert '2 genes with exactly 2 mismatches' in item['tradeoff']
    assert all(path+index in item['evidence_paths'] for index in ('1','2'))


def test_count_requirements_do_not_import_a_comparison_or_assume_missing_counts():
    catalog = evidence_catalog(pool(2))
    own, other = list(catalog)
    phrases = verified_phrases(catalog,[own,other],{})
    path = '/contexts/0/candidate_assessment/off_target/counts_by_mismatch/'
    draft = {'recommendations':[{'candidate_id':own, 'tradeoff':'Unchanged.'}]}
    issue = {'candidate_id':own,'field':'tradeoff','selection_impact':'text_only',
             'replacement':'A changed sentence.',
             'sources':[{'candidate_id':other,'path':path+'1'}, {'candidate_id':own,'path':path+'8'}]}
    assert review.count_edit_requirements(draft, [issue], phrases, str)=={}
    issue['sources'].append({'candidate_id':own, 'path':'m17'})
    assert len(review.count_edit_requirements(draft, [issue], phrases,
               lambda k: path+'1' if k=='m17' else k)[own]['tradeoff'])==1
    issue['replacement']='Unchanged.'
    assert review.count_edit_requirements(draft, [issue], phrases, lambda k:path+'1')=={}


@pytest.mark.parametrize('defect', ['source', 'contradiction', 'selection', 'uncertain', 'missing_field', 'second_edit'])
def test_incomplete_or_conflicting_edits_require_further_review(defect):
    catalog = evidence_catalog(pool(1))
    cid = next(iter(catalog))
    draft = {'recommendations': [{'candidate_id': cid, 'tradeoff': 'Old.', 'evidence_paths': ['/contexts/0/length'],
                                 'comparison_evidence': []}]}
    field = {'candidate_id': cid, 'field': 'tradeoff', 'supported': False}
    issue = {'candidate_id': cid, 'field': 'tradeoff', 'selection_impact': 'text_only', 'replacement': 'Revised.',
             'sources': [{'candidate_id': cid, 'path': '/contexts/0/length'}]}
    audit = {'issues': [issue], 'field_reviews': [field]}
    if defect == 'source':
        issue['sources'][0]['path'] = '/contexts/0/absent'
    elif defect == 'contradiction':
        audit['field_reviews'].append({**field, 'supported': True})
    elif defect in ('selection', 'uncertain'):
        issue['selection_impact'] = 'reconsider' if defect == 'selection' else defect
    elif defect == 'missing_field':
        audit['field_reviews'].append({**field, 'field': 'panel_role'})
    else:
        audit['issues'].append({**issue, 'replacement': 'Different.'})
    assert sourced_audit_edit(draft, audit, catalog, lambda value: value) is None
    assert draft['recommendations'][0]['tradeoff'] == 'Old.'


@pytest.mark.parametrize('subject', ['owner', 'comparison'])
def test_independently_extracted_one_mismatch_claim_cannot_pass_on_a_two_mismatch_citation(subject):
    from aso_agents.shortlist_facts import mismatch_citation_findings
    rows = pool(2)
    # Deliberately identical values in two different bins and two different molecules.
    for row in rows:
        row['candidate_assessment']['off_target']['counts_by_mismatch'] = [0, 2, 2]
        row['Off_target_1mm_count'] = row['Off_target_2mm_count'] = 2
    catalog = evidence_catalog(rows)
    owner, other = list(catalog)
    source = owner if subject == 'owner' else other
    item = {'candidate_id': owner, 'tradeoff': 'Two loci have one mismatch.',
            'evidence_paths': ['/contexts/0/Off_target_2mm_count'],
            'comparison_evidence': [{'candidate_id': other, 'path': '/contexts/0/Off_target_2mm_count'}]}
    claim = {'candidate_id': owner, 'source_candidate_id': source, 'context': 0, 'mismatches': 1,
             'count': 2, 'field': 'tradeoff'}
    draft = {'recommendations': [item]}
    finding, = mismatch_citation_findings(draft, [claim], catalog)
    assert finding['selection_impact'] == 'text_only'
    assert finding['sources'] == [{'candidate_id': source, 'path': '/contexts/0/candidate_assessment/off_target/counts_by_mismatch/1'}]
    if source == owner:
        item['evidence_paths'].append('/contexts/0/Off_target_1mm_count')
    else:
        item['comparison_evidence'].extend(finding['sources'])
    assert mismatch_citation_findings(draft, [claim], catalog) == []
    assert mismatch_citation_findings(draft, [{**claim, 'count': 1}], catalog)[0]['selection_impact'] == 'uncertain'


def test_large_final_comparison_gets_the_existing_bounded_allowance_on_first_read(tmp_path, monkeypatch):
    budgets = []
    def model_call(kind, payload, schema):
        budgets.append(payload['_generation_token_budget'])
        return {'count': 1}, []
    monkeypatch.setattr(review, '_model_call', model_call)
    schema = review._object({'count': {'type': 'integer'}})
    for size in (1, review.SCREEN_PACKET_CHARACTERS):
        review._call('select', {'evidence': {'source': 'a' * size}}, schema, lambda value: [], tmp_path, {})
    assert budgets == [review.DEFAULT_OUTPUT_TOKENS, review.MAX_OUTPUT_TOKENS]


@pytest.mark.parametrize('other_reference_count', [0, 6, 8])
def test_saved_citation_fixes_are_stable_when_several_bins_are_missing(other_reference_count):
    def source(path):
        return {'candidate_id': 'molecule', 'path': path}
    common = {'candidate_id': 'molecule', 'field': 'why_chosen', 'selection_impact': 'text_only',
              'replacement': 'The original wording.', 'superseded_sources': []}
    findings = [{**common, 'problem': f'Cite bin {n}.', 'sources': [source(f'/counts/{n}')]} for n in range(3)]
    independent = {**common, 'problem': 'Describe the binding position.', 'replacement': 'The revised wording.',
                   'sources': [source(f'/original/{n}') for n in range(other_reference_count)]}
    uncertain = {**common, 'problem': 'The two original counts disagree.', 'selection_impact': 'uncertain',
                 'sources': [source('/original/evidence')], 'replacement': None}
    audit = {'issues': [deepcopy(uncertain)] + ([deepcopy(independent)] if other_reference_count else []),
             'field_reviews': [{'candidate_id': 'molecule', 'field': 'why_chosen', 'supported': True}]}
    apply_mismatch_findings(audit, findings, str)
    first = deepcopy(audit)
    for _ in range(2):
        apply_mismatch_findings(audit, findings, str)
        assert audit == first
    assert uncertain in audit['issues'] and not audit['field_reviews'][0]['supported']
    all_sources = [ref for entry in audit['issues'] for ref in entry['sources']]
    assert all(issue['sources'][0] in all_sources for issue in findings)
    if other_reference_count:
        assert any(entry['replacement'] == independent['replacement'] for entry in audit['issues'])


def test_terminal_audit_blocks_a_still_unsupported_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'EDITORIAL_ROUNDS', 1)
    audits = []
    def disagree(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit':
            item = payload['draft']['recommendations'][0]
            key = item['candidate_id']
            audits.append(item['tradeoff'])
            field = next(row for row in result['field_reviews'] if row['candidate_id'] == key and row['field'] == 'tradeoff')
            field.update(supported=False, evidence_statement='The original record leaves the activity unresolved.')
            result['issues'] = [{'candidate_id': key, 'field': 'tradeoff', 'selection_impact': 'text_only',
                'problem': field['evidence_statement'], 'replacement': 'This activity remains unresolved.' if len(audits) == 1
                    else 'This revised statement still needs evidence.',
                'sources': [{'candidate_id': key, 'path': '/contexts/0/candidate_assessment/unavailable_evidence'}]}]
        return result, metadata
    monkeypatch.setattr(review, '_model_call', disagree)
    _, _, result = run(pool(2), tmp_path, {'candidate_limit': 1})
    assert len(audits) == 2 and audits[-1] == 'This activity remains unresolved.'
    assert result['status'] == 'unavailable' and result['failure_code'] == 'explanation_evidence_review_incomplete'


@pytest.mark.parametrize('second_objection', [False, True])
def test_terminal_summary_can_cite_a_selected_member_and_requires_full_review(tmp_path, monkeypatch, second_objection):
    monkeypatch.setattr(review, 'EDITORIAL_ROUNDS', 1)
    drafts = []
    unit = '/contexts/0/candidate_assessment/off_target/unit'
    budget = '/contexts/0/candidate_assessment/off_target/mismatch_budget'
    def reviewer(kind, request, schema):
        result, meta = model(kind, request, schema)
        if kind == 'audit':
            draft = request['draft']
            drafts.append(deepcopy(draft))
            if len(drafts) == 1 or second_objection:
                field = next(row for row in result['field_reviews'] if row['field'] == 'summary')
                field.update(supported=False, evidence_statement='Specify the scope of the screen.')
                result['issues'] = [{'candidate_id': 'panel', 'field': 'summary', 'selection_impact': 'text_only',
                    'problem': 'Specify the scope of the screen.', 'replacement': 'The screen counted matching genes.'
                        if len(drafts) == 1 else 'The screen counted genes with up to two mismatches.',
                    'sources': [{'candidate_id': draft['recommendations'][0]['candidate_id'],
                                 'path': unit if len(drafts) == 1 else budget}], 'superseded_sources': []}]
        return result, meta
    monkeypatch.setattr(review, '_model_call', reviewer)
    _, _, result = run(pool(3), tmp_path, {'candidate_limit': 1})
    assert len(drafts) == 2
    first, second = [draft['recommendations'][0] for draft in drafts]
    assert second == {**first, 'evidence_paths': [*first['evidence_paths'], unit]}
    assert drafts[1]['summary'] == 'The screen counted matching genes.'
    if second_objection:
        assert result['status'] == 'unavailable' and result['failure_code'] == 'explanation_evidence_review_incomplete'
    else:
        assert result['status'] == 'completed'
        evidence = result['recommendations'][first['candidate_id']]['evidence']
        assert any(ref['path'] == unit and ref['value'] == 'genes' for ref in evidence)


def test_terminal_summary_cannot_attach_another_molecules_uncited_reference():
    catalog = evidence_catalog(pool(2))
    selected, outside = catalog
    draft = {'summary': 'Original.', 'recommendations': [{'candidate_id': selected,
             'evidence_paths': ['/contexts/0/length'], 'comparison_evidence': []}]}
    finding = {'candidate_id': 'panel', 'field': 'summary', 'selection_impact': 'text_only',
               'problem': 'Specify length.', 'replacement': 'The panel uses 16-nucleotide molecules.',
               'sources': [{'candidate_id': outside, 'path': '/contexts/0/length'}]}
    audit = {'issues': [finding], 'field_reviews': [{'candidate_id': 'panel', 'field': 'summary', 'supported': False}]}
    assert sourced_audit_edit(draft, audit, catalog, str, attach_panel_sources=True) is None
    assert draft['summary'] == 'Original.'


@pytest.mark.parametrize('rounds', [1, review.EDITORIAL_ROUNDS])
def test_sourced_replacement_is_audited_verbatim_even_with_a_style_note(tmp_path, monkeypatch, rounds):
    monkeypatch.setattr(review, 'EDITORIAL_ROUNDS', rounds)
    calls, drafts = [], []
    def edit(kind, payload, schema):
        calls.append(kind)
        result, meta = model(kind, payload, schema)
        if kind == 'audit':
            drafts.append(deepcopy(payload['draft']))
            if len(drafts) == 1:
                key = payload['selected_ids'][0]
                field = next(row for row in result['field_reviews'] if row['candidate_id'] == key and row['field'] == 'tradeoff')
                field.update(supported=False, evidence_statement='Describe the recorded limitation.')
                result['issues'] = [{'candidate_id': key, 'selection_impact': 'text_only', 'field': 'tradeoff',
                    'problem': 'State the actual evidence gap.', 'replacement': 'Accessibility is predicted rather than measured.',
                    'sources': [{'candidate_id': key, 'path': '/contexts/0/candidate_assessment/unavailable_evidence'}]}]
        return result, meta
    monkeypatch.setattr(review, '_model_call', edit)
    _, _, result = run(pool(3), tmp_path, {'candidate_limit': 2})
    assert result['status'] == 'completed' and len(drafts) == 2
    assert 'selection_reconsideration' not in calls and 'repair' not in calls
    assert drafts[0]['recommendations'][1] == drafts[1]['recommendations'][1]
    assert drafts[1]['recommendations'][0]['tradeoff'] == 'Accessibility is predicted rather than measured.'
    assert result['style_notes'] == [{'candidate_id': result['selected_ids'][0],
                                      'field': 'tradeoff', 'kind': 'contrastive_phrasing'}]


@pytest.mark.parametrize('second_objection', [False, True])
def test_last_evidence_correction_can_fix_its_wording_before_audit(tmp_path, monkeypatch, second_objection):
    """A patch needing a local edit still needs the last full evidence check."""
    monkeypatch.setattr(review, 'EDITORIAL_ROUNDS', 2)
    repairs, drafts, actions = [], [], []

    def edit(kind, payload, schema):
        result, meta = model(kind, payload, schema)
        actions.append(kind)
        if kind == 'repair':
            mode = payload['repair_mode']
            repairs.append(mode)
            key = payload['repair_candidate_ids'][0]
            assert payload['repair_fields'] == {key: ['why_chosen']}
            result['recommendations'][0]['why_chosen'] = (
                'Recorded selection rank 3 for this region.' if mode == 'evidence'
                else 'The search used the requested mismatch cutoff.')
        if kind == 'audit':
            drafts.append(deepcopy(payload['draft']))
            if len(drafts) == 1 or second_objection:
                key = payload['selected_ids'][0]
                field = next(r for r in result['field_reviews'] if r['candidate_id'] == key
                             and r['field'] == 'why_chosen')
                field.update(supported=False, evidence_statement='Check the stated cutoff.')
                result['issues'] = [{'candidate_id': key, 'problem': 'Check the stated cutoff.'}]
        return result, meta

    monkeypatch.setattr(review, '_model_call', edit)
    rows = pool(3)
    goal = {'candidate_limit': 2}
    _, _, receipt = run(rows, tmp_path, goal)
    assert repairs == ['evidence', 'wording']
    assert actions[-3:] == ['repair', 'repair', 'audit']
    assert len(drafts) == 2
    assert drafts[0]['recommendations'][1] == drafts[1]['recommendations'][1]
    assert drafts[1]['recommendations'][0]['why_chosen'] == 'The search used the requested mismatch cutoff.'
    if second_objection:
        assert receipt['status'] == 'unavailable'
        assert receipt['failure_code'] == 'explanation_evidence_review_incomplete'
    else:
        assert receipt['status'] == 'completed'
        before = actions.copy()
        _, _, reopened = run(rows, tmp_path, goal)
        assert reopened['selected_ids'] == receipt['selected_ids']
        assert actions == before


def test_persistent_wording_problem_never_publishes_an_unchecked_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'EDITORIAL_ROUNDS', 1)
    calls = []

    def repeat(kind, payload, schema):
        calls.append(kind)
        out, meta = model(kind, payload, schema)
        if kind in {'repair', 'explain'}:
            out['recommendations'][0]['why_chosen'] = 'Recorded selection rank 3.'
        return out, meta

    monkeypatch.setattr(review, '_model_call', repeat)
    _, _, receipt = run(pool(3), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'unavailable'
    assert calls.count('repair') == review.ATTEMPTS and 'audit' not in calls


def _phrase_example():
    phrases = {
        '[[F1]]': {'candidate_id': 'a', 'text': 'first fact',
                   'sources': [{'candidate_id': 'a', 'path': '/one'}]},
        '[[F10]]': {'candidate_id': 'a', 'text': 'second fact',
                    'sources': [{'candidate_id': 'a', 'path': '/two'},
                                {'candidate_id': 'b', 'path': '/other'}]},
        '[[F2]]': {'candidate_id': 'b', 'text': 'foreign fact',
                   'sources': [{'candidate_id': 'b', 'path': '/other'}]},
    }
    item = {'candidate_id': 'a', 'why_chosen': '[F1], then [[F10]].', 'tradeoff': '[F10].',
            'panel_role': 'F1 score, [Fe], [1] and [FOXP1] are text.',
            'evidence_paths': ['/prior'], 'comparison_evidence': []}
    return item, phrases


def test_single_brackets_use_the_same_verified_facts_and_citations_as_double_brackets():
    from aso_agents.shortlist_facts import missing_count_handles
    item, phrases = _phrase_example()
    required = {'a': {'tradeoff': ['[[F10]]']}}
    assert not missing_count_handles([item], required)
    assert missing_count_handles([{**item, 'tradeoff': '[F10] and [[F10]]'}], required)
    assert missing_count_handles([{**item, 'tradeoff': '[F1]'}], required)
    canonical = {**item, 'why_chosen': '[[F1]], then [[F10]].', 'tradeoff': '[[F10]].'}
    assert render_phrases(canonical, phrases) == []
    assert render_phrases(item, phrases) == []
    assert item == canonical
    assert item['why_chosen'] == 'First fact, then second fact.'
    assert item['tradeoff'] == 'Second fact.'
    assert item['panel_role'] == 'F1 score, [Fe], [1] and [FOXP1] are text.'
    assert item['comparison_evidence'] == [{'candidate_id': 'b', 'path': '/other'}]
    assert set(item['evidence_paths']) == {'/prior', '/one', '/two'}
    saved = deepcopy(item)
    assert render_phrases(item, phrases) == []
    assert item == saved


@pytest.mark.parametrize('bad', ['[F2]', '[F3]', '[F01]', '[F1]]', '[[F1]', '[f1]', '[ F1 ]', '[F1', 'F1]', '[F1. ',
                                 'x' * 445 + '[F1]'])
def test_bad_short_handle_never_leaves_a_partial_edit(bad):
    item, phrases = _phrase_example()
    item['tradeoff'] = bad
    before = deepcopy(item)
    assert any('a/tradeoff' in error for error in render_phrases(item, phrases))
    assert item == before


def test_a_source_phrase_cannot_inject_another_fact():
    item, phrases = _phrase_example()
    phrases['[[F1]]']['text'] = 'label [F10]'
    before = deepcopy(item)
    assert render_phrases(item, phrases)
    assert item == before


@pytest.mark.parametrize('where', ['summary', 'size_reason'])
def test_no_phrase_aliases_in_panel_text(tmp_path, monkeypatch, where):
    drafts = []

    def reviewer(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            drafts.append(deepcopy(payload))
            if len(drafts) == 1:
                result[where] += ' [F1].'
        if kind == 'audit':
            assert '[F1]' not in payload['draft'][where]
        return result, metadata

    monkeypatch.setattr(review, '_model_call', reviewer)
    _, _, outcome = run(pool(2), tmp_path)
    assert outcome['status'] == 'completed'
    assert len(drafts) == 2 and 'plain prose' in ' '.join(drafts[1]['corrections_needed'])
