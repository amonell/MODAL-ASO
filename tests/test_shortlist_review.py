"""Adversarial recommendation responses and real typed panel selection."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from aso_agents import shortlist_review as review
from aso_agents.shortlist_evidence import evidence_catalog, molecule_id


def pool(count=7):
    return [{'synthesized_antisense_sequence': 'ACGTACGTACGT' + ''.join('ACGT'[(i//4**j)%4] for j in range(4)),
        'IDT': 'fixture-chemistry', 'sequence': 'ACGTACGTACGTACGT',
        'selection_rank': i + 1, 'length': 16, 'program_id': 'p',
        'binding_intervals_bed0_half_open': [['chr1', 100+i*20, 116+i*20]],
        'candidate_assessment': {'selection_eligible': True, 'recommendation_status': 'provisional',
            'off_target': {'status': 'complete_within_declared_scope', 'counts_by_mismatch': [0, 0, i],
                'mismatch_budget': 2, 'unit': 'genes'}, 'unavailable_evidence': ['target_RNA_accessibility']}}
        for i in range(count)]


def selector(directory):
    from aso_agents.pipeline_tools import _select_generated_design_panel
    return lambda rows, goal: _select_generated_design_panel(rows, goal, directory=directory)


def model(kind, payload, schema):
    if kind == 'ranking_intent':
        return {'fewer_isoform_matches_used_as_preference': 'without weighting' not in payload['summary'],
                'reason': 'The stated ranking criterion was checked.'}, []
    if kind == 'summarize':
        return {'summary': 'Together these ASOs cover the requested binding regions.',
                'size_reason': 'The complete panel follows the requested count.'}, []
    if kind == 'audit_summary':
        return {'supported': True, 'issues': []}, []
    if kind == 'rank':
        ids = list(reversed(payload['evidence']['ids']))
        return {'ordered_ids': ids, 'preferred_ids': ids[:payload['promotion_limit']],
                'suggested_size': min(3, len(ids)), 'summary': 'Three candidates cover complementary binding sites.'}, []
    if kind == 'repair':
        previous = payload['previous_draft']
        return {'summary': previous['summary'] if payload['repair_panel'] else None,
                'size_reason': previous['size_reason'] if payload['repair_panel'] else None,
                'recommendations': [dict(item) for item in previous['recommendations']
                                    if item['candidate_id'] in payload['repair_candidate_ids']]}, []
    if kind == 'explain':
        return {'summary': 'This panel covers distinct binding sites.', 'size_reason': 'The panel follows the requested count.',
            'recommendations': [{'candidate_id': key, 'why_chosen': 'This ASO has complete scoped off-target evidence.',
                'tradeoff': 'Target RNA accessibility remains unresolved.', 'panel_role': 'Adds another recorded binding site.',
                'evidence_paths': ['/contexts/0/candidate_assessment/off_target/status',
                                   '/contexts/0/candidate_assessment/unavailable_evidence'],
                'comparison_evidence': []} for key in payload['selected_ids']]}, []
    return {'reviewed_ids': list(payload['selected_ids']),
            'quantitative_comparisons': [],
            'checks': [{'candidate_id': key, **{check: True for check in review.AUDIT_CHECKS}}
                       for key in payload['selected_ids']], 'issues': [],
            'field_reviews': [{'candidate_id': key, 'field': field, 'supported': True,
                              'evidence_statement': 'The recorded off-target search covers two mismatches.'}
                             for key, fields in [*[(key, ('why_chosen', 'tradeoff', 'panel_role'))
                                                  for key in payload['selected_ids']],
                                                 ('panel', ('summary', 'size_reason'))]
                             for field in fields]}, []


@pytest.fixture
def fake_model(monkeypatch):
    calls = []
    def call(*args):
        calls.append(args)
        return model(*args)
    monkeypatch.setattr(review, '_model_call', call)
    return calls


def run(rows, tmp_path, goal=None, **kwargs):
    # These tests exercise the established exhaustive evidence reviewer.
    # Query-driven orchestration has separate adversarial integration tests.
    kwargs.setdefault('review_strategy', 'exhaustive')
    return review.recommend_panel(rows, goal or {}, tmp_path, select_panel=selector(tmp_path),
                                  allow_model_calls=True, **kwargs)


def test_model_changes_membership_preserves_pool_and_exports_sources(tmp_path, fake_model):
    rows = pool(); before = deepcopy(rows)
    selected, selection, receipt = run(rows, tmp_path, {'candidate_limit': 3})
    assert [r['selection_rank'] for r in selected] == [7, 6, 5]
    assert receipt['status'] == 'completed'
    assert receipt['reviewed_molecule_count'] == 7
    assert rows == before
    assert [call[0] for call in fake_model] == ['rank', 'explain', 'audit']
    assert fake_model[-1][1]['selected_ids'] == receipt['selected_ids']
    for entry in receipt['recommendations'].values():
        assert entry['evidence'][0]['value'] == 'complete_within_declared_scope'
        assert entry['evidence'][0]['source_pointer'].startswith('/rows/')
    assert all('_recommendation_order' not in row for row in selected)


def test_direct_shortlist_interruption_does_not_retry_or_mark_review_unavailable(tmp_path, monkeypatch):
    from aso_agents.provider_recovery import ProviderInterruption, interrupt
    calls = []

    def unavailable(kind, payload, schema):
        calls.append(kind)
        interrupt("incomplete_response", "Provider stopped before returning a complete answer.")

    monkeypatch.setattr(review, '_model_call', unavailable)
    with pytest.raises(ProviderInterruption) as caught:
        run(pool(), tmp_path, {'candidate_limit': 3})
    assert caught.value.reason == "incomplete_response"
    assert calls == ['rank']
    assert not (tmp_path / 'recommendation_review.json').exists()
    assert not list(tmp_path.glob('recommendation_review/components/*.json'))


@pytest.mark.parametrize('first', ['validation', 'transport'])
@pytest.mark.parametrize('in_turn', [False, True])
def test_concurrent_shortlist_review_preserves_account_pause(tmp_path, monkeypatch, first, in_turn):
    from contextlib import nullcontext
    from threading import Barrier
    from aso_agents.provider_recovery import ProviderInterruption, interrupt, interruptible_turn

    # This test requires two simultaneous requests to race for the pause.
    monkeypatch.setattr(review, 'AUDIT_BATCH_MOLECULES', 2)
    both = Barrier(2, timeout=15)
    calls = []

    def simultaneous(kind, payload, schema):
        calls.append(kind)
        if kind != 'audit':
            return model(kind, payload, schema)
        both.wait()
        if payload['audit_scope']['include_panel_fields']:
            if first == 'transport':
                interrupt("transport", "No reply.")
            raise review.IntentReviewUnavailable("Invalid answer.")
        interrupt("spending_limit", "No funds for the next request.")

    monkeypatch.setattr(review, '_model_call', simultaneous)
    with pytest.raises(ProviderInterruption) as caught, (interruptible_turn() if in_turn else nullcontext()):
        run(pool(), tmp_path, {'candidate_limit': 3})
    assert caught.value.reason == 'spending_limit' and caught.value.pause_batch
    assert calls == ['rank', 'explain', 'audit', 'audit']
    assert not (tmp_path / 'recommendation_review.json').exists()
    receipts = [json.loads(f.read_text()) for f in tmp_path.glob('recommendation_review/components/*.json')]
    assert {r['kind'] for r in receipts if r['status'] == 'accepted'} == {'rank', 'explain'}
    timing, = tmp_path.glob('recommendation_review/timings/*.json')
    assert json.loads(timing.read_text())['status'] == 'interrupted'

    resumed = []

    def available(kind, payload, schema):
        resumed.append(kind)
        return model(kind, payload, schema)

    monkeypatch.setattr(review, '_model_call', available)
    _, _, result = run(pool(), tmp_path, {'candidate_limit': 3})
    assert result['status'] == 'completed'
    assert resumed == ['audit', 'audit']
    assert json.loads(timing.read_text())['status'] == 'interrupted'
    assert len(list(tmp_path.glob('recommendation_review/timings/*.json'))) == 2


def test_review_uses_saved_request_and_keeps_child_task_scope(tmp_path, fake_model):
    from aso_agents.shortlist_evidence import review_request
    request = 'Use the canonical transcript as the reference for knockdown.'
    envelope = {'request_text': request, 'tasks': [{'label': 'Review the requested target group.'}]}
    assert review_request(tmp_path, {'request_envelope': envelope}) == request
    (tmp_path/'request.txt').write_text(request)
    assert review_request(tmp_path, {}) == request
    child = tmp_path/'child_runs'/'design'
    intake = {'payload': {'request': 'Internal task instructions'}, 'request_envelope': envelope}
    assert review_request(child, intake) == envelope['tasks'][0]['label']
    assert review_request(child, {'payload': intake['payload']}) == ''
    goal = {'candidate_limit': 2, 'splice_isoform_objectives': [{'objective_scope': 'specific_isoform'}]}
    _, _, receipt = run(pool(), tmp_path, goal, request_text=request)
    assert receipt['status'] == 'completed'
    for _, payload, *_ in fake_model:
        assert payload['goal']['request_text'] == request
    assert 'request_text' not in goal


def test_nomination_note_uses_the_same_bounded_space_as_final_comparison():
    note = 'The binding and screening evidence supports these alternatives. ' * 12
    response = {'reviewed_count': 3, 'nominated_ids': [1], 'summary': note.strip()}
    assert 650 < len(response['summary']) <= 900
    assert review._validate(response, review.NOMINATE_SCHEMA, lambda value: []) == []
    response['summary'] += note
    assert review._validate(response, review.NOMINATE_SCHEMA, lambda value: [])


def test_citing_an_alternative_neither_adds_it_to_the_panel_nor_invents_missing_values():
    metric, other = '/contexts/0/value', '/contexts/0/other'
    allowed = {key: {'facts': values} for key, values in (
        ('a', {metric: 9, other: 2}), ('b', {metric: 9}), ('alternative', {metric: 1, other: 3}))}
    recs = [{'evidence_paths': [metric], 'comparison_evidence': [
        {'candidate_id': 'alternative', 'path': path} for path in (metric, other)]}]
    tables = review._numeric_comparisons(
        recs, ['a', 'b'], allowed, lambda k, p: allowed[k]['facts'].get(p), lambda scope, path: True)
    assert [row['path'] for row in tables] == [metric]
    assert tables[0]['values'] == {'a': 9, 'b': 9}
    assert tables[0]['descending_rank'] == {'a': 1, 'b': 1}


def test_comparison_only_citations_supply_complete_arithmetic_to_every_auditor(tmp_path, monkeypatch):
    rows = pool(4)
    for row, value in zip(rows, [7, -4, -4, None]):
        row['recorded_value'] = value
    scalar = '/contexts/0/recorded_value'
    counts = '/contexts/0/candidate_assessment/off_target/counts_by_mismatch'
    seen = []

    def compare(kind, payload, schema):
        response, metadata = model(kind, payload, schema)
        if kind == 'explain':
            # Only one recommendation cites the other entry. The evidence is
            # neither a self-citation nor a reason to restrict the comparison.
            for item in response['recommendations']:
                if item['candidate_id'] == molecule_id(rows[0]):
                    item['comparison_evidence'] = [
                        {'candidate_id': molecule_id(rows[1]), 'path': path} for path in (scalar, counts)]
        if kind == 'audit':
            assert all(path not in {scalar, counts}
                       for item in payload['draft']['recommendations'] for path in item['evidence_paths'])
            tables = {item['path']: item for item in payload['numeric_comparisons']}
            assert len(tables) == len(payload['numeric_comparisons'])
            first, second, third, missing = map(molecule_id, rows)
            assert tables[scalar]['values'] == {first: 7, second: -4, third: -4}
            assert tables[scalar]['ascending_rank'] == {first: 3, second: 1, third: 1}
            assert tables[scalar]['absolute_descending_rank'] == {first: 1, second: 2, third: 2}
            assert tables[counts + '/2']['values'] == {first: 0, second: 1, third: 2, missing: 3}
            seen.extend(payload['selected_ids'])
        return response, metadata

    monkeypatch.setattr(review, '_model_call', compare)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 4})
    assert receipt['status'] == 'completed'
    assert sorted(seen) == sorted(molecule_id(row) for row in rows)


@pytest.mark.parametrize("bad_rank", [False, True])
def test_rank_of_another_selected_entry_in_a_separate_explanation_batch(tmp_path, monkeypatch, bad_rank):
    rows = pool(3)
    for row, measure in zip(rows, [4, 9, 6]):
        row["recorded_quantity"] = measure
    metric = "/contexts/0/recorded_quantity"
    original = review._batches
    def split(entries, **kwargs):
        if kwargs.get("include_overviews"):
            return [[entry] for entry in entries]
        return original(entries, **kwargs)
    monkeypatch.setattr(review, "_batches", split)
    owner, subject = molecule_id(rows[2]), molecule_id(rows[1])
    corrections, observed = [], []
    def compare(kind, payload, schema):
        response, metadata = model(kind, payload, schema)
        if kind == "explain" and owner in payload["selected_ids"]:
            item, = response["recommendations"]
            item["panel_role"] = "ASO 2 has the larger value in this pair."
            item["evidence_paths"].append(metric)
            item["comparison_evidence"] = [{"candidate_id": subject, "path": metric}]
        if kind == "audit" and payload["selected_ids"] == [owner] and not observed:
            observed.append(payload)
            response["quantitative_comparisons"] = [{
                "candidate_id": owner, "source_candidate_id": subject,
                "field": "panel_role", "path": metric, "scope_ids": [owner, subject],
                "order": "descending", "claimed_rank": 2 if bad_rank else 1,
            }]
        if kind == "repair":
            corrections.append(payload)
            response["recommendations"][0]["panel_role"] = "Contributes a second comparison."
        return response, metadata
    monkeypatch.setattr(review, "_model_call", compare)
    _, _, receipt = run(rows, tmp_path, {"candidate_limit": 3})
    assert receipt["status"] == "completed"
    first, = observed
    assert first["selected_ids"] == [owner]
    table, = [row for row in first["numeric_comparisons"] if row["path"] == metric]
    assert table["values"] == {molecule_id(row): row["recorded_quantity"] for row in rows}
    assert table["descending_rank"][subject] == 1 and table["descending_rank"][owner] == 2
    if bad_rank:
        repair, = corrections
        assert repair["repair_candidate_ids"] == [owner]
        assert "give rank 1" in str(repair["review_corrections"])
    else:
        assert not corrections


def test_mismatch_arrays_supply_scalar_arithmetic_without_imputing_missing_bins(tmp_path, monkeypatch):
    rows = pool(4)
    rows[0]['candidate_assessment']['off_target']['counts_by_mismatch'][2] = None
    observed = []
    def check_tables(kind, payload, schema):
        response, metadata = model(kind, payload, schema)
        if kind == 'explain':
            for item in response['recommendations']:
                item['evidence_paths'].append('/contexts/0/candidate_assessment/off_target/counts_by_mismatch')
        if kind == 'audit':
            tables = {item['path']: item for item in payload['numeric_comparisons']}
            prefix = '/contexts/0/candidate_assessment/off_target/counts_by_mismatch/'
            assert set(tables[prefix+'0']['values']) == {molecule_id(row) for row in rows}
            assert tables[prefix+'2']['values'] == {molecule_id(row): row['candidate_assessment'][
                'off_target']['counts_by_mismatch'][2] for row in rows[1:]}
            observed.append(True)
        return response, metadata
    monkeypatch.setattr(review, '_model_call', check_tables)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 4})
    assert receipt['status'] == 'completed' and observed


def test_legacy_metric_labels_are_defined_before_evidence_audit(tmp_path, monkeypatch):
    def legacy_label(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            result['recommendations'][0]['tradeoff'] = 'Expression-weighted off-target risk is 0.25 in blood; the risk of an unintended RNA effect remains unresolved.'
        if kind == 'audit':
            assert payload['draft']['recommendations'][0]['tradeoff'] == 'Expression-weighted off-target score is 0.25 in blood; the risk of an unintended RNA effect remains unresolved.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', legacy_label)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert 'Expression-weighted off-target score' in receipt['recommendations'][receipt['selected_ids'][0]]['tradeoff']


def test_conservation_metric_uses_plain_label_before_evidence_audit(tmp_path, monkeypatch):
    def named_metric(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            result['recommendations'][0]['why_chosen'] = 'Predicted activity is 76.92%, with phastcons of 0.6942.'
        if kind == 'audit':
            assert payload['draft']['recommendations'][0]['why_chosen'] == (
                'Predicted activity is 76.92%, with sequence conservation score of 0.6942.')
        return result, metadata
    monkeypatch.setattr(review, '_model_call', named_metric)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert 'sequence conservation score of 0.6942' in receipt['recommendations'][receipt['selected_ids'][0]]['why_chosen']


def test_automatic_size_does_not_alter_request(tmp_path, fake_model):
    goal = {'candidate_minimum': 2}; before = deepcopy(goal)
    selected, _, receipt = run(pool(), tmp_path, goal)
    assert len(selected) == 3 and goal == before
    assert receipt['suggested_size'] == 3


def test_plural_legacy_metric_names_keep_correct_grammar_and_values():
    assert review._metric_labels('Expression-weighted risks range from 87 to 323 in brain.') == (
        'Expression-weighted off-target scores range from 87 to 323 in brain.')
    assert review._metric_labels('The weighted expression of matching RNAss range from 87 to 323.') == (
        'The expression-weighted off-target scores range from 87 to 323.')


@pytest.mark.parametrize('text', [
    'Blocks donor@123456 with the strongest recorded prediction.',
    'The search found three 2-mm matches.',
    'The off-target effect is unavoidable.',
    'Provides clean donor coverage.',
    'Weighted expression is unavailable (null).',
    'It has isoform_hit_count=1 and target_only binding.',
    'Off_target_expression_weighted_risk is 0.0 in blood.',
    'Off_target_2mm_count is 2.',
    'The ISOFORM_HIT_COUNT is 1.',
    'Best selection rank (294) among the selected panel.',
    'This ASO has the highest native ranking.',
])
def test_visible_notation_and_overclaims_are_fixed_before_audit(tmp_path, monkeypatch, text):
    corrections, calls = [], []
    def wording(kind, payload, schema):
        calls.append(kind)
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            result['recommendations'][0]['why_chosen'] = text
        if kind == 'repair':
            corrections.append(payload['repair_fields'])
            assert list(payload['repair_fields'].values()) == [['why_chosen']]
            assert '/contexts/0/selection_rank' not in {path for fact in payload['evidence']['facts']
                                                        for path in fact['paths'].values()}
            result['recommendations'][0]['why_chosen'] = 'This ASO has complete scoped off-target evidence.'
            result['recommendations'][0]['tradeoff'] = 'Unsolicited unrelated rewrite.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', wording)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed' and len(corrections) == 1
    assert calls == ['rank', 'explain', 'repair', 'audit']
    assert all(entry['why_chosen'] != text for entry in receipt['recommendations'].values())
    assert all(entry['tradeoff'] == 'Target RNA accessibility remains unresolved.'
               for entry in receipt['recommendations'].values())
    assert review._prose_issue('Target RNA accessibility was not measured.') is None
    assert review._prose_issue('Uses NM_018238.4 with c.1047_1049del.') is None
    assert review._prose_issue('Uses NM_018238 as the reference.') is None
    assert review._prose_issue('Targets HLA_A.', context={'gene_symbol': 'HLA_A'}) is None


@pytest.mark.parametrize('summary', [
    'Four ASOs tile 0–3 nt downstream of the splice donor.',
    'ASO1 has the highest score and ASO4 has the fewest matches.',
    'The directional mean ranges from 0.039 to 0.053.',
    'Four ASOs cover the target. Two bind the donor. Activity remains unresolved.',
])
def test_summary_keeps_scores_and_relative_offsets_in_candidate_details(tmp_path, monkeypatch, summary):
    final_summary = 'Four ASOs target the selected splice region; cellular activity remains unresolved.'
    def wording(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            result['summary'] = summary
        if kind == 'repair':
            assert payload['repair_fields'] == {'panel': ['summary']}
            result['summary'] = final_summary
        return result, metadata
    monkeypatch.setattr(review, '_model_call', wording)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed' and receipt['summary'] == final_summary


def test_canonical_target_alone_cannot_support_an_isoform_selectivity_preference(tmp_path, monkeypatch):
    def wording(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            result['recommendations'][0]['why_chosen'] = 'Matches two isoforms for greater selectivity.'
        if kind == 'repair':
            for item in result['recommendations']:
                item['why_chosen'] = 'This ASO has complete scoped off-target evidence.'
        if kind == 'audit' and payload['draft']['recommendations'][0]['why_chosen'] == 'Matches two isoforms for greater selectivity.':
            key = payload['selected_ids'][0]
            finding = 'The request supplies a canonical reference; fewer matching isoforms alone does not establish desired selectivity.'
            result['checks'][0]['biological_interpretation_supported'] = False
            result['issues'] = [{'candidate_id': key, 'problem': finding}]
            result['field_reviews'][0].update(supported=False, evidence_statement=finding)
        return result, metadata
    monkeypatch.setattr(review, '_model_call', wording)
    goal = {'candidate_limit': 2, 'target_scope': 'canonical protein-coding transcript',
            'splice_isoform_objectives': [{'objective_scope': 'specific_isoform', 'desired_abundance': 'decrease'}]}
    _, _, receipt = run(pool(), tmp_path, goal)
    assert receipt['status'] == 'completed'
    assert all('selectiv' not in item['why_chosen'] for item in receipt['recommendations'].values())
    explicit = {'preservation_targets': [{'action': 'preserve', 'transcript_id': 'TX.2'}]}
    assert review._prose_issue('Matches the target isoform and spares TX.2 for selectivity.', context=explicit) is None


@pytest.mark.parametrize("overlong", [False, True])
def test_ranking_reconsiders_unsupported_isoform_preference_before_selecting(tmp_path, monkeypatch, overlong):
    ranks = []
    def ranked(kind, payload, schema):
        if kind == 'rank_summary':
            return {'summary': 'Ranked by predicted inhibition.'}, []
        result, metadata = model(kind, payload, schema)
        if kind == 'rank':
            ranks.append(payload)
            if len(ranks) == 1:
                result['ordered_ids'] = list(payload['evidence']['ids'])
                result['preferred_ids'] = result['ordered_ids'][:payload['promotion_limit']]
                result['summary'] = 'Ranked by isoform specificity, then predicted inhibition.'
                if overlong:
                    result['summary'] += ' Additional detail.' * 50
            else:
                assert 'same-gene isoform matches' in ' '.join(payload['corrections_needed'])
        return result, metadata
    monkeypatch.setattr(review, '_model_call', ranked)
    selected, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed' and len(ranks) == 2
    assert [row['selection_rank'] for row in selected] == [7, 6]


def test_new_checks_feed_rejected_saved_response_into_first_repair(tmp_path, fake_model):
    context = {'candidate_limit': 2}
    catalog = evidence_catalog(pool())
    configuration = {'provider': 'fixture', 'model': 'fixture', 'reasoning_effort': 'high'}
    review._rank(catalog, context, tmp_path, configuration)
    component = next((tmp_path/'recommendation_review/components').glob('*.json'))
    saved = json.loads(component.read_text())
    saved['response']['summary'] = 'Ranked by isoform specificity.'
    saved['response_sha256'] = review.digest(saved['response'])
    component.write_text(json.dumps(saved))
    fake_model.clear()
    order, _, _ = review._rank(catalog, context, tmp_path, configuration)
    assert [call[0] for call in fake_model] == ['ranking_intent', 'rank']
    assert 'same-gene isoform matches' in ' '.join(fake_model[1][1]['corrections_needed'])
    assert fake_model[1][1]['previous_response'] == saved['response']
    assert len(order) == len(pool())


def test_ranking_can_explicitly_exclude_isoform_specificity(tmp_path, monkeypatch):
    kinds = []
    def reviewed(kind, payload, schema):
        kinds.append(kind)
        result, metadata = model(kind, payload, schema)
        if kind == 'rank':
            result['summary'] = 'Ranked by predicted inhibition, without weighting isoform-specificity.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', reviewed)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert kinds == ['rank', 'ranking_intent', 'explain', 'audit']


def test_ranking_criterion_outage_stops_instead_of_splitting_batches(tmp_path, monkeypatch):
    kinds = []
    def reviewed(kind, payload, schema):
        kinds.append(kind)
        if kind == 'ranking_intent':
            raise RuntimeError('provider unavailable')
        result, metadata = model(kind, payload, schema)
        if kind == 'rank':
            result['summary'] = 'Ranked by isoform specificity.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', reviewed)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'unavailable'
    assert receipt['failure_code'] == 'ranking_criterion_review_unavailable'
    assert kinds.count('rank') == 1
    assert kinds.count('ranking_intent') == review.ATTEMPTS


def test_explicit_retry_resumes_last_audited_draft_with_a_fresh_bounded_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'EDITORIAL_ROUNDS', 2)
    calls, repairs = [], []
    def editing(kind, payload, schema):
        calls.append(kind)
        result, metadata = model(kind, payload, schema)
        if kind == 'repair':
            repairs.append(True)
            result['recommendations'][0]['why_chosen'] = 'Revised explanation ' + str(len(repairs)) + '.'
        if kind == 'audit' and payload['draft']['recommendations'][0]['why_chosen'] != 'Revised explanation 2.':
            key = payload['selected_ids'][0]
            result['issues'] = [{'candidate_id': key, 'problem': 'Clarify the evidence behind this choice.'}]
            for item in result['field_reviews']:
                if item['candidate_id'] == key and item['field'] == 'why_chosen':
                    item['supported'] = False
        return result, metadata
    monkeypatch.setattr(review, '_model_call', editing)
    rows = pool()
    _, _, first = run(rows, tmp_path, {'candidate_limit': 2})
    assert first['status'] == 'unavailable' and len(repairs) == 1
    before = list(calls)
    _, _, ordinary_reopen = run(rows, tmp_path, {'candidate_limit': 2})
    assert ordinary_reopen['status'] == 'unavailable' and calls == before
    _, _, completed = run(rows, tmp_path, {'candidate_limit': 2}, retry_failed=True)
    assert completed['status'] == 'completed' and len(repairs) == 2
    assert calls[len(before):] == ['repair', 'audit']


def test_unchanged_repair_gets_actionable_feedback_instead_of_replaying_forever(tmp_path, monkeypatch):
    attempts = []
    def editing(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            result['recommendations'][0]['why_chosen'] = 'The search covers one mismatch.'
        if kind == 'audit' and payload['draft']['recommendations'][0]['why_chosen'] == 'The search covers one mismatch.':
            key = payload['selected_ids'][0]
            result['issues'] = [{'candidate_id': key, 'problem': 'The recorded search covers two mismatches.'}]
        if kind == 'repair':
            attempts.append(payload.get('corrections_needed'))
            if payload.get('corrections_needed'):
                result['recommendations'][0]['why_chosen'] = 'The search covers two mismatches.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', editing)
    _, _, result = run(pool(), tmp_path, {'candidate_limit': 2})
    assert result['status'] == 'completed' and len(attempts) == 2
    assert any('unchanged' in issue for issue in attempts[1])


def test_pre_checkpoint_receipts_resume_the_last_checked_draft(tmp_path, fake_model, monkeypatch):
    rows = pool()
    _, _, first = run(rows, tmp_path, {'candidate_limit': 2})
    assert first['status'] == 'completed'
    for path in (tmp_path/'recommendation_review/editorial').glob('*.json'):
        path.unlink()
    root = tmp_path/'recommendation_review.json'
    receipt = json.loads(root.read_text()); receipt['input_sha256'] = 'earlier-source'
    root.write_text(json.dumps(receipt))
    original, kinds = review._call, []
    def calls(kind, *args):
        kinds.append(kind)
        return original(kind, *args)
    monkeypatch.setattr(review, '_call', calls)
    monkeypatch.setattr(review, '_model_call', lambda *args: pytest.fail('Saved checked draft should reopen offline'))
    _, _, reopened = run(rows, tmp_path, {'candidate_limit': 2})
    assert reopened['status'] == 'completed' and kinds == ['rank', 'audit']


def test_review_receipt_identifies_the_loaded_worker_version(tmp_path, fake_model, monkeypatch):
    rows = pool()
    run(rows, tmp_path, {'candidate_limit': 2})
    path = tmp_path/'recommendation_review.json'
    first = json.loads(path.read_text())['input_sha256']
    original_read = Path.read_text
    def changed_source(source, *args, **kwargs):
        if source.name == 'shortlist_review.py':
            return 'on-disk edits after this worker imported its implementation'
        return original_read(source, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', changed_source)
    run(rows, tmp_path, {'candidate_limit': 2})
    assert json.loads(path.read_text())['input_sha256'] == first
    monkeypatch.setattr(review, '_IMPLEMENTATION_FINGERPRINT', {'loaded_worker': 'next-version'})
    run(rows, tmp_path, {'candidate_limit': 2})
    assert json.loads(path.read_text())['input_sha256'] != first


def test_audit_upgrade_rechecks_saved_draft_without_restarting_explanation(tmp_path, fake_model, monkeypatch):
    rows = pool()
    _, _, first = run(rows, tmp_path, {'candidate_limit': 2})
    for path in (tmp_path/'recommendation_review/editorial').glob('*.json'):
        path.unlink()
    original_instructions = review._instructions
    monkeypatch.setattr(review, '_instructions', lambda kind: original_instructions(kind)
                        + ('\nApply the updated tradeoff review.' if kind == 'audit' else ''))
    monkeypatch.setattr(review, '_IMPLEMENTATION_FINGERPRINT', {'loaded_worker': 'updated-audit'})
    original_call, kinds = review._call, []
    def calls(kind, *args):
        kinds.append(kind)
        return original_call(kind, *args)
    monkeypatch.setattr(review, '_call', calls)
    fake_model.clear()
    _, _, reopened = run(rows, tmp_path, {'candidate_limit': 2})
    assert reopened['status'] == 'completed' and kinds == ['rank', 'audit']
    assert [call[0] for call in fake_model] == ['audit']
    assert fake_model[0][1]['draft']['recommendations'][0]['why_chosen'] == (
        first['recommendations'][first['selected_ids'][0]]['why_chosen'])


def test_all_eligible_and_explicit_count_win_over_suggested_size(tmp_path, fake_model):
    for i, (goal, count) in enumerate([({'shortlist_size_preference': 'all_eligible'}, 7),
                                     ({'candidate_limit': 5, 'candidate_minimum': 5}, 5)]):
        selected, _, receipt = run(pool(), tmp_path/str(i), goal)
        assert len(selected) == count and receipt['status'] == 'completed'


@pytest.mark.parametrize('corruption', ['unknown_id', 'duplicate_id', 'missing_id', 'unknown_path', 'opaque_id_in_prose'])
def test_invalid_response_is_repaired_before_publication(tmp_path, monkeypatch, corruption):
    seen = []
    def broken_once(kind, payload, schema):
        result, meta = model(kind, payload, schema)
        if corruption == 'unknown_path' and kind == 'explain' and kind not in seen:
            result['recommendations'][0]['evidence_paths'] = ['/invented/potency']
        elif corruption == 'opaque_id_in_prose' and kind == 'explain' and kind not in seen:
            result['recommendations'][0]['why_chosen'] = 'Complements aso_6bb8463.'
        elif kind == 'rank' and kind not in seen:
            if corruption == 'unknown_id': result['ordered_ids'][0] = 'invented'
            if corruption == 'duplicate_id': result['ordered_ids'][0] = result['ordered_ids'][1]
            if corruption == 'missing_id': result['ordered_ids'].pop()
        seen.append(kind)
        return result, meta
    monkeypatch.setattr(review, '_model_call', broken_once)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert seen.count('explain' if corruption in {'unknown_path', 'opaque_id_in_prose'} else 'rank') == 2


def test_unsupported_rationale_requires_independent_repair(tmp_path, monkeypatch):
    audits, stages = [], []
    def critic(kind, payload, schema):
        if kind in {'explain', 'audit', 'repair'}:
            info = json.loads((tmp_path / 'recommendation_review/progress.json').read_text())
            stages.append((kind, info))
        result, meta = model(kind, payload, schema)
        if kind == 'audit':
            if not audits:
                result['issues'] = [{'candidate_id': payload['selected_ids'][0],
                                     'problem': 'Explain the scoped uncertainty more clearly.'}]
            audits.append(result)
        if kind == 'repair':
            result['recommendations'][0]['tradeoff'] = 'The target-site accessibility prediction is unavailable.'
        return result, meta
    monkeypatch.setattr(review, '_model_call', critic)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed' and len(audits) == 2
    assert [(kind, state['phase'], state['evidence_check']) for kind, state in stages] == [
        ('explain', 'explaining', 0), ('audit', 'auditing', 1),
        ('repair', 'revising', 1), ('audit', 'auditing', 2)]
    assert all(state['group'] == state['groups'] == 1 for _, state in stages)
    assert len({state['message'] for _, state in stages}) == len(stages)


def test_repairs_preserve_individually_approved_fields(tmp_path, monkeypatch):
    audits = []
    def repair_one_field(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit' and not audits:
            first = payload['selected_ids'][0]
            result['issues'] = [{'candidate_id': first, 'problem': 'Use the exact search scope in why_chosen.'}]
            for item in result['field_reviews']:
                if item['candidate_id'] == first and item['field'] == 'why_chosen':
                    item['supported'] = False
            audits.append(result)
        if kind == 'repair':
            result['recommendations'][0].update(why_chosen='The search covers two mismatches.',
                tradeoff='An unsolicited new inference.', panel_role='An unrelated new comparison.')
        return result, metadata
    monkeypatch.setattr(review, '_model_call', repair_one_field)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    entry = receipt['recommendations'][receipt['selected_ids'][0]]
    assert entry['why_chosen'] == 'The search covers two mismatches.'
    assert entry['tradeoff'] == 'Target RNA accessibility remains unresolved.'
    assert entry['panel_role'] == 'Adds another recorded binding site.'


def test_repairs_keep_exact_citations_and_audits_keep_complete_evidence(tmp_path, monkeypatch):
    rows = pool(2)
    rows[0]['uncited_future_analysis'] = {'score': 0.12345}
    audit_paths, repair_paths = [], []
    def paths(packet):
        if 'fields' in packet:
            return ({path for paths in packet['fields'].values() for path in paths}
                    | {path for fact in packet['shared_facts'] for path in fact['paths']})
        return {path for fact in packet['facts'] for path in fact['paths'].values()}
    def focused_repair(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit':
            audit_paths.append(paths(payload['evidence']))
            if len(audit_paths) == 1:
                result['issues'] = [{'candidate_id': payload['selected_ids'][0], 'problem': 'Clarify the search scope.'}]
        if kind == 'repair':
            repair_paths.append(paths(payload['evidence']))
            assert len(payload['evidence']['candidate_overviews']) == len(rows)
            assert '/contexts/0/candidate_assessment/off_target/status' in repair_paths[0]
            result['recommendations'][0]['why_chosen'] = 'The search covers two mismatches.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', focused_repair)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert len(repair_paths) == 1 and audit_paths[0] == audit_paths[1]
    assert '/contexts/0/uncited_future_analysis/score' in audit_paths[0]
    assert '/contexts/0/uncited_future_analysis/score' in repair_paths[0]
    assert repair_paths[0] == audit_paths[0]


def test_panel_only_repair_ignores_unsolicited_candidate_rewrites(tmp_path, monkeypatch):
    audits = []
    def panel_repair(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit' and not audits:
            result['issues'] = [{'candidate_id': 'panel', 'problem': 'Describe the panel count directly.'}]
            for item in result['field_reviews']:
                if item['candidate_id'] == 'panel' and item['field'] == 'summary':
                    item['supported'] = False
            audits.append(result)
        if kind == 'repair':
            result['summary'] = 'Three ASOs cover distinct binding sites.'
            result['recommendations'] = deepcopy(payload['previous_draft']['recommendations'])
            for item in result['recommendations']:
                item['why_chosen'] = 'An unsolicited replacement.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', panel_repair)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 3})
    assert receipt['status'] == 'completed'
    assert receipt['summary'] == 'Three ASOs cover distinct binding sites.'
    assert all(item['why_chosen'] != 'An unsolicited replacement.' for item in receipt['recommendations'].values())


@pytest.mark.parametrize('number_type', [int, str])
def test_arithmetic_overrides_a_model_approving_an_incorrect_comparison(tmp_path, monkeypatch, number_type):
    audits = []
    def incorrect_rank(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit' and payload['audit_scope']['include_panel_fields'] and not audits:
            result['quantitative_comparisons'] = [{'candidate_id': payload['selected_ids'][0],
                'field': 'why_chosen', 'path': '/contexts/0/selection_rank', 'order': 'ascending',
                'claimed_rank': 1, 'scope_ids': [item['id'] for item in payload['complete_panel']]}]
            audits.append(result)
        if kind == 'repair':
            assert 'give rank 3' in str(payload['review_corrections'])
            result['recommendations'][0]['why_chosen'] = 'The off-target search is complete within its recorded scope.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', incorrect_rank)
    rows = pool()
    for row in rows:
        row['selection_rank'] = number_type(row['selection_rank'])
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 3})
    assert receipt['status'] == 'completed'
    assert receipt['recommendations'][receipt['selected_ids'][0]]['why_chosen'] == 'The off-target search is complete within its recorded scope.'


def test_provider_failure_is_explicit_and_keeps_a_working_panel(tmp_path, monkeypatch):
    def unavailable(*args): raise ConnectionError('secret must never enter receipts')
    monkeypatch.setattr(review, '_model_call', unavailable)
    selected, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'unavailable' and len(selected) == 2
    assert 'secret' not in ''.join(p.read_text() for p in tmp_path.rglob('*.json'))


def test_generation_limit_retries_with_a_bounded_larger_allowance(tmp_path, monkeypatch):
    budgets = []
    def needs_more_room(kind, payload, schema):
        if kind == 'rank':
            budgets.append(payload['_generation_token_budget'])
            if len(budgets) == 1:
                raise review.ReviewTokenLimit('generation_budget_exhausted')
        return model(kind, payload, schema)
    monkeypatch.setattr(review, '_model_call', needs_more_room)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert budgets == [review.DEFAULT_OUTPUT_TOKENS, review.MAX_OUTPUT_TOKENS]


def test_failure_is_bounded_across_report_stages_and_explicit_retry_resumes(tmp_path, monkeypatch):
    calls = []
    def unavailable(*args): calls.append(args); raise ConnectionError()
    monkeypatch.setattr(review, '_model_call', unavailable)
    rows = pool()
    run(rows, tmp_path, {'candidate_limit': 2})
    first_count = len(calls)
    assert first_count == review.ATTEMPTS
    _, _, repeated = run(rows, tmp_path, {'candidate_limit': 2})
    assert len(calls) == first_count and repeated['status'] == 'unavailable'
    monkeypatch.setattr(review, '_model_call', model)
    _, _, resumed = run(rows, tmp_path, {'candidate_limit': 2}, retry_failed=True)
    assert resumed['status'] == 'completed'
    from scripts.summarize_shortlist_timings import summarize
    timings = summarize([tmp_path, tmp_path])
    assert timings['groups']['first']['statuses'] == {'unavailable': 1}
    assert timings['groups']['continuation']['statuses'] == {'completed': 1}
    second = timings['groups']['continuation']['slowest_completed']
    assert second['attempt'] == 2
    assert {'ranking', 'explanation', 'evidence_audit'} <= second['stage_wall_seconds'].keys()
    assert all(0 <= value <= second['wall_seconds'] for value in second['stage_wall_seconds'].values())


def test_completed_review_reopens_offline_and_evidence_change_invalidates_it(tmp_path, fake_model, monkeypatch):
    rows = pool(); first, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    monkeypatch.setattr(review, '_model_call', lambda *a: pytest.fail('Must reuse accepted result'))
    monkeypatch.setattr(review, 'evidence_catalog', lambda *a: pytest.fail('Export rebuilt the full evidence catalog'))
    again, _, saved = review.recommend_panel(rows, {'candidate_limit': 2}, tmp_path,
        select_panel=selector(tmp_path), allow_model_calls=False, review_strategy='exhaustive')
    assert again == first and saved['status'] == 'completed'
    rows[-1]['candidate_assessment']['off_target']['counts_by_mismatch'][0] = 10
    _, _, changed = review.recommend_panel(rows, {'candidate_limit': 2}, tmp_path,
        select_panel=selector(tmp_path), allow_model_calls=False, review_strategy='exhaustive')
    assert changed['status'] == 'pending'
    assert len(list((tmp_path / 'recommendation_review' / 'timings').glob('*.json'))) == 1


def test_parallel_shortlist_components_count_wall_time_once():
    from aso_agents.shortlist_timing import union_seconds
    assert union_seconds([(1, 4), (2, 3), (3, 5), (6, 7)]) == 5


def test_returning_to_default_model_rechecks_an_earlier_provider_review(tmp_path, fake_model, monkeypatch):
    monkeypatch.delenv('OPENROUTER_MODEL', raising=False)
    monkeypatch.setenv('ASO_LLM_PROVIDER', 'openai')
    rows = pool()
    _, _, previous = run(rows, tmp_path, {'candidate_limit': 2})
    assert previous['reviewer']['provider'] == 'openai'
    first_count = len(fake_model)
    monkeypatch.delenv('ASO_LLM_PROVIDER')
    _, _, current = run(rows, tmp_path, {'candidate_limit': 2})
    assert current['status'] == 'completed'
    assert current['reviewer']['provider'] == 'openrouter'
    assert current['reviewer']['model'] == 'deepseek/deepseek-v4.1-flash-1017'
    assert len(fake_model) > first_count


def test_all_candidates_enter_bounded_review_and_global_comparison(tmp_path, fake_model, monkeypatch):
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 12)
    rows = pool(31)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert set(receipt['review_levels'][0]['input_ids']) == {molecule_id(row) for row in rows}
    assert len(receipt['review_levels']) > 1
    assert receipt['reviewed_molecule_count'] == 31


def test_multiple_explanation_batches_produce_one_checked_introduction(tmp_path, fake_model, monkeypatch):
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 2)
    _, _, receipt = run(pool(5), tmp_path, {'candidate_limit': 4})
    assert receipt['status'] == 'completed'
    assert receipt['summary'] == 'Together these ASOs cover the requested binding regions.'
    summaries = [args[1] for args in fake_model if args[0] == 'summarize']
    assert len(summaries) == 1 and summaries[0]['panel_count'] == 4
    assert len(summaries[0]['checked_notes']) == 2
    assert [args[0] for args in fake_model][-1] == 'audit_summary'


def test_parallel_ranking_retains_run_telemetry_context(tmp_path, monkeypatch):
    from aso_agents.telemetry import evaluation_trace, current_evaluation_trace, record_resource_acquisition
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 4)
    seen = []
    def traced(kind, payload, schema):
        active = current_evaluation_trace()
        assert active is not None
        seen.append(active.trace_id)
        record_resource_acquisition({'resource': 'shortlist-test', 'wait_seconds': 0, 'slot': 0, 'limit': 4})
        return model(kind, payload, schema)
    monkeypatch.setattr(review, '_model_call', traced)
    with evaluation_trace({'case': 'parallel-shortlist'}) as trace:
        _, _, receipt = run(pool(9), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert len(seen) > 3 and set(seen) == {trace.trace_id}
    assert len(trace.resource_acquisitions) == len(seen)


def test_repeated_missing_ids_reduce_batch_size_without_losing_candidates(tmp_path, monkeypatch):
    batch_sizes = []
    def incomplete_large_batch(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'rank':
            size = len(payload['evidence']['ids'])
            batch_sizes.append(size)
            if size > 4:
                result['ordered_ids'].pop()
        return result, metadata
    monkeypatch.setattr(review, '_model_call', incomplete_large_batch)
    rows = pool(11)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert receipt['reviewed_molecule_count'] == 11
    assert set(receipt['ranked_ids']) == {molecule_id(row) for row in rows}
    assert min(batch_sizes) <= 4 and max(batch_sizes) == 11


def test_field_audit_requires_coverage_and_actionable_corrections(tmp_path, monkeypatch):
    attempts = []
    def incomplete_audit(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit':
            attempts.append(payload)
            if len(attempts) == 1:
                result['field_reviews'].pop()
            elif len(attempts) == 2:
                result['field_reviews'][0]['supported'] = False
        return result, metadata
    monkeypatch.setattr(review, '_model_call', incomplete_audit)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed' and len(attempts) == 3
    assert 'every candidate field' in ' '.join(attempts[1]['corrections_needed'])
    assert 'actionable issue' in ' '.join(attempts[2]['corrections_needed'])


def test_extra_audit_metadata_cannot_approve_unreviewed_fields(tmp_path, monkeypatch):
    def repeats_panel(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit':
            result['reviewed_ids'].append('another_panel_member')
            result['checks'].append({'candidate_id': 'another_panel_member',
                                    **{key: True for key in review.AUDIT_CHECKS}})
        return result, metadata
    monkeypatch.setattr(review, '_model_call', repeats_panel)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert len(receipt['recommendations']) == 2


def test_reconsideration_preserves_complete_membership_and_independent_audit_objections():
    panel = [{'id': 'a'}, {'id': 'b'}, {'id': 'c'}]
    draft = {'recommendations': [{'candidate_id': 'b'}]}
    issues = [{'candidate_id': 'panel', 'problem': 'Incorrect size in summary.'}]
    findings = [{'candidate_id': 'b', 'problem': 'Opposing evidence.', 'source_records': [1, 2]}]
    payload = {'goal': {'candidate_limit': 3}, 'complete_panel': panel,
               'explanation_scope': review._explanation_scope(panel, ['b'], 2, 3),
               'selection_contract_result': {'selected_count': 3}, 'evidence': {'unneeded_copy': True}}
    decision = review._selection_review_input(payload, draft, issues, findings)
    assert decision['selection_contract_result']['selected_count'] == decision['explanation_scope']['panel_count'] == 3
    assert decision['complete_panel'] == panel
    assert decision['draft'] == draft and decision['explanation_scope']['draft_ids'] == ['b']
    assert decision['findings'] == issues and decision['source_findings'] == findings
    assert 'evidence' not in decision


def test_each_explanation_batch_owns_its_fields_when_auditor_repeats_other_members(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 2)
    audited = []
    explanations = []
    def repeats_other_members(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind in {'explain', 'audit'}:
            scope = payload['explanation_scope']
            assert scope['panel_count'] == len(payload['complete_panel']) == 4
            assert scope['batch_count'] == len(scope['draft_ids']) == 2
            assert set(payload['selected_ids']) <= set(scope['draft_ids'])
            if kind == 'explain':
                explanations.append(scope['batch_number'])
        if kind == 'audit':
            audited.extend(payload['selected_ids'])
            other = next(item['id'] for item in payload['complete_panel'] if item['id'] not in payload['selected_ids'])
            result['field_reviews'].append({'candidate_id': other, 'field': 'why_chosen',
                'supported': False, 'evidence_statement': 'This candidate belongs to another review batch.'})
            result['issues'].append({'candidate_id': other, 'problem': 'Review this candidate in its own batch.'})
        return result, metadata
    monkeypatch.setattr(review, '_model_call', repeats_other_members)
    _, _, receipt = run(pool(4), tmp_path, {'candidate_limit': 4})
    assert receipt['status'] == 'completed'
    assert sorted(audited) == sorted(receipt['selected_ids'])
    assert explanations == [1, 2]


@pytest.mark.parametrize('pointer', ['panel_order', '/panel_order', '/complete_panel/0/panel_order'])
def test_panel_numbers_are_checked_as_metadata(tmp_path, monkeypatch, pointer):
    def panel_number(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit' and payload['audit_scope']['include_panel_fields']:
            result['quantitative_comparisons'] = [{'candidate_id': payload['selected_ids'][0],
                'field': 'panel_role', 'path': pointer, 'order': 'ascending',
                'claimed_rank': 1, 'scope_ids': payload['selected_ids']}]
        return result, metadata
    monkeypatch.setattr(review, '_model_call', panel_number)
    _, _, receipt = run(pool(), tmp_path, {'candidate_limit': 3})
    assert receipt['status'] == 'completed'


@pytest.mark.parametrize('strand,shift', [('+', 20), ('-', -20)])
def test_panel_binding_geometry_uses_transcript_direction_and_skips_ambiguous_placements(strand, shift):
    from aso_agents.shortlist_evidence import panel_binding_geometry
    rows = pool(3)
    for row in rows:
        row['strand'] = strand
    catalog = evidence_catalog(rows)
    ids = [molecule_id(row) for row in rows]
    geometry = panel_binding_geometry(catalog, ids)
    assert geometry[ids[0]]['start_shift_genomic_bp'] == 0
    assert geometry[ids[1]]['start_shift_genomic_bp'] == shift
    assert geometry[ids[2]]['start_shift_genomic_bp'] == shift * 2
    assert geometry[ids[1]]['start_direction_from_anchor'] == ('downstream' if strand == '+' else 'upstream')
    rows.append({**deepcopy(rows[1]), 'binding_intervals_bed0_half_open': [['chr1', 800, 816]]})
    assert ids[1] not in panel_binding_geometry(evidence_catalog(rows), ids)


def test_rna_position_comparisons_use_recorded_strand(tmp_path, monkeypatch):
    rows = pool(3)
    for row in rows:
        row['strand'] = '-'
    def position(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit' and payload['audit_scope']['include_panel_fields']:
            first = payload['selected_ids'][0]
            result['quantitative_comparisons'] = [{'candidate_id': first, 'field': 'panel_role',
                'path': '/binding_geometry/' + first + '/start_shift_genomic_bp', 'order': 'ascending',
                'claimed_rank': 1, 'scope_ids': payload['selected_ids']}]
            assert payload['binding_geometry'][payload['selected_ids'][1]]['start_direction_from_anchor'] == 'downstream'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', position)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 3})
    assert receipt['status'] == 'completed'


def test_a_small_batch_cannot_discard_candidates_for_a_global_count_shortfall(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 3)
    corrected = []
    def misread_count(kind, payload, schema):
        result, meta = model(kind, payload, schema)
        if kind == 'rank':
            # This is a global count, including when this batch has one ASO.
            result['suggested_size'] = 4
        if kind == 'rank' and not payload['review_scope']['is_final_comparison']:
            assert payload['review_scope']['complete_pool_molecule_count'] == 5
            if not payload.get('corrections_needed'):
                result.update(preferred_ids=[], suggested_size=0,
                              summary='This subset has fewer candidates than the requested global count.')
            else:
                corrected.append(payload['evidence']['ids'])
        return result, meta
    monkeypatch.setattr(review, '_model_call', misread_count)
    selected, _, receipt = run(pool(5), tmp_path, {'candidate_limit': 4})
    assert len(selected) == 4 and receipt['status'] == 'completed'
    assert len(corrected) == 2


def test_ineligible_motif_rows_cannot_be_recommended(tmp_path, fake_model):
    rows = pool(); rows[-1]['candidate_assessment']['selection_eligible'] = False
    selected, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert len(selected) == 2 and selected[0]['selection_rank'] == 6
    assert receipt['reviewed_molecule_count'] == 6


def test_no_eligible_candidates_needs_no_model(tmp_path, fake_model):
    rows = pool();
    for row in rows: row['candidate_assessment']['selection_eligible'] = False
    selected, _, receipt = run(rows, tmp_path)
    assert not selected and not fake_model and receipt['status'] == 'no_eligible_candidates'


def test_large_pool_outage_stops_unsent_review_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'MAX_BATCH_MOLECULES', 2)
    attempts = []
    def unavailable(kind, payload, schema):
        attempts.append(tuple(payload['evidence']['ids']))
        raise ConnectionError('simulated provider outage')
    monkeypatch.setattr(review, '_model_call', unavailable)
    rows = pool(20)
    selected, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'unavailable' and len(selected) == 2
    assert len(set(attempts)) <= review.MAX_WORKERS
    assert len(attempts) <= review.MAX_WORKERS * review.ATTEMPTS


def test_hard_nonoverlap_is_enforced_after_model_preference(tmp_path, fake_model):
    rows = pool(4)
    rows[-1]['binding_intervals_bed0_half_open'] = [['chr1', 140, 156]]
    selected, summary, receipt = run(rows, tmp_path, {'candidate_limit': 3, 'candidate_minimum': 3,
        'candidate_selection_policy': 'nonoverlapping_target_sites'})
    assert receipt['status'] == 'completed' and summary['status'] == 'complete'
    assert len(selected) == 3
    starts = [r['binding_intervals_bed0_half_open'][0][1] for r in selected]
    assert len(set(starts)) == 3


def test_same_sequence_with_different_chemistry_stays_distinct(tmp_path, fake_model):
    rows = pool(2); rows[1]['synthesized_antisense_sequence'] = rows[0]['synthesized_antisense_sequence']
    rows[1]['IDT'] = 'second-chemistry'
    selected, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert len(selected) == 2 and receipt['reviewed_molecule_count'] == 2


def test_chemistries_without_ordering_notation_keep_physical_identity(tmp_path, fake_model):
    from aso_molecule import molecule_record
    rows = pool(2)
    sequence = rows[0]['synthesized_antisense_sequence']
    for row, architecture in zip(rows, ('steric-pmo', 'unspecified')):
        row.pop('IDT')
        row['synthesized_antisense_sequence'] = sequence
        row['molecule_specification'] = molecule_record(sequence, architecture, '')
    selected, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed' and receipt['reviewed_molecule_count'] == 2
    assert len({molecule_id(row) for row in selected}) == 2


def test_duplicate_contexts_do_not_fill_a_molecule_count(tmp_path, fake_model):
    rows = pool(4); rows.append({**deepcopy(rows[-1]), 'job_id': 'second-context'})
    selected, _, receipt = run(rows, tmp_path, {'candidate_limit': 3})
    assert len({molecule_id(row) for row in selected}) == 3
    assert receipt['reviewed_binding_record_count'] == 5


def test_full_evidence_keeps_new_attributes_and_bounds_bulk_sequence():
    rows = pool(1); rows[0]['new_future_measurement'] = 0.123456789
    rows[0]['reference_sequence'] = 'ACGT' * 10000
    catalog = evidence_catalog(rows)
    facts = next(iter(catalog.values()))['facts']
    assert facts['/contexts/0/new_future_measurement'] == 0.123456789
    assert facts['/contexts/0/reference_sequence']['length'] == 40000


def test_array_elements_keep_exact_source_pointers_and_comparison_values(tmp_path, monkeypatch):
    from aso_agents.shortlist_evidence import citation, fact_value
    rows = pool(3)
    entry = evidence_catalog(rows)[molecule_id(rows[2])]
    pointer = '/contexts/0/candidate_assessment/off_target/counts_by_mismatch/2'
    assert fact_value(entry, pointer) == 2
    assert citation(entry, pointer)['source_pointer'] == '/rows/2/candidate_assessment/off_target/counts_by_mismatch/2'
    for suffix in ('02', '-1', '99', 'unavailable'):
        with pytest.raises(KeyError):
            fact_value(entry, pointer.rsplit('/', 1)[0] + '/' + suffix)
    def array_reference(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            for item in result['recommendations']:
                item['evidence_paths'].append(pointer)
        if kind == 'audit':
            result['quantitative_comparisons'] = [{'candidate_id': payload['selected_ids'][0],
                'field': 'why_chosen', 'path': pointer, 'order': 'descending', 'claimed_rank': 1,
                'scope_ids': payload['selected_ids']}]
        return result, metadata
    monkeypatch.setattr(review, '_model_call', array_reference)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 3})
    assert receipt['status'] == 'completed'
    assert receipt['recommendations'][molecule_id(rows[2])]['evidence'][-1]['value'] == 2


def test_sparse_tree_encoding_preserves_every_original_fact():
    from aso_agents.shortlist_evidence import nested_packet, _leaves
    rows = pool(3)
    rows[0]['extra/measurement'] = {'~unit': [1, 2, 3]}
    rows[1]['contexts_with_arrays'] = [{'value': 0.123456789}, {'value': None}]
    entries = list(evidence_catalog(rows).values())
    packet = nested_packet(entries)
    shared = dict(_leaves(packet['shared_facts']))
    for entry, saved in zip(entries, packet['candidate_facts']):
        own = dict(_leaves(saved['facts']))
        shared.pop('', None); own.pop('', None)
        assert {**shared, **own} == entry['facts']


def test_indexed_encoding_preserves_nulls_mixed_shapes_arrays_and_escaped_paths():
    from aso_agents.shortlist_evidence import indexed_packet
    rows = pool(3)
    rows[0]['optional'] = None
    rows[1]['optional'] = {'nested/key': {'~unit': [1, 2, 3]}}
    rows[0]['sometimes_empty'] = {}
    rows[1]['sometimes_empty'] = {'child': 0.123456789}
    entries = list(evidence_catalog(rows).values())
    packet = indexed_packet(entries)
    paths = {}
    def walk(node, path=''):
        if isinstance(node, str):
            paths[path] = node
            return
        if isinstance(node, list):
            paths[path], node = node
        for name, child in node.items():
            walk(child, path + '/' + name.replace('~', '~0').replace('/', '~1'))
    walk(packet['path_index'])
    for index, entry in enumerate(entries):
        restored = {}
        for path, key in paths.items():
            fact = packet['fact_values'][key]
            if index not in fact.get('available_for', range(len(entries))):
                continue
            restored[path] = (fact.get('overrides', {}).get(str(index), fact['shared']) if 'shared' in fact
                              else fact['values_in_id_order'][index])
        assert restored == entry['facts']


@pytest.mark.parametrize('strand,upstream,downstream,covered', [('+', 8, 9, [1, 3]), ('-', 9, 8, [1, 3])])
def test_coordinate_observations_follow_rna_direction(strand, upstream, downstream, covered):
    from aso_agents.shortlist_evidence import coordinate_observations
    row = {'source_annotations': {'binding_site_membership': [{'label': 'declared target',
        'genomic_segments_bed0_half_open': [['chr1', 108, 111, 'target', 0, strand]]}]}}
    geometry = {'strand': strand, 'binding_intervals_1based': [{'chrom': 'chr1', 'start': 101, 'end': 120}]}
    observation = coordinate_observations(row, geometry)[0]
    assert observation['bases_beyond_target_upstream_in_RNA'] == upstream
    assert observation['bases_beyond_target_downstream_in_RNA'] == downstream
    assert observation['target_bases_covered_1based_in_RNA_order'] == covered
    geometry['binding_intervals_1based'][0]['end'] = 110
    assert coordinate_observations(row, geometry)[0]['target_bases_covered_1based_in_RNA_order'] == ([1, 2] if strand == '+' else [2, 3])
    geometry['strand'] = '-' if strand == '+' else '+'
    assert coordinate_observations(row, geometry) == []


@pytest.mark.parametrize('request_pointer,wrong_target', [(False, False), (True, False), (False, True)])
def test_coordinate_comparisons_use_verified_geometry(tmp_path, monkeypatch, request_pointer, wrong_target):
    rows = pool(2)
    for index, row in enumerate(rows):
        row['strand'] = '-'
        row['binding_intervals_bed0_half_open'] = [['chr1', 100 + index, 116 + index]]
        row['source_annotations'] = {'binding_site_membership': [{'label': 'declared target',
            'genomic_segments_bed0_half_open': [['chr1', 108, 111 + int(wrong_target and index == 1), 'target', 0, '-']]}]}
    calls = []
    def geometry_claim(kind, payload, schema):
        result, metadata = model(kind, payload, schema)
        if kind == 'audit':
            calls.append(payload)
            field = 'bases_beyond_target_upstream_in_RNA'
            pointer = ('/coordinate_observations/0/observations/0/' if request_pointer
                       else '/coordinate_observations/0/') + field
            if len(calls) == 1:
                result['quantitative_comparisons'] = [{'candidate_id': payload['selected_ids'][0],
                    'field': 'panel_role', 'path': pointer, 'order': 'descending', 'claimed_rank': 1,
                    'scope_ids': payload['selected_ids']}]
        if kind == 'repair':
            assert wrong_target and 'comparable numerical values are unavailable' in str(payload['review_corrections'])
            result['recommendations'][0]['panel_role'] = 'Covers a different declared target.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', geometry_claim)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    if wrong_target:
        assert receipt['status'] == 'completed' and len(calls) == 2
        assert receipt['recommendations'][molecule_id(rows[1])]['panel_role'] == 'Covers a different declared target.'
    else:
        assert receipt['status'] == 'completed' and len(calls) == 1
        comparison = next(item for item in calls[0]['numeric_comparisons']
            if item['path'].endswith('/bases_beyond_target_upstream_in_RNA'))
        assert comparison['values'] == {molecule_id(rows[0]): 5, molecule_id(rows[1]): 6}


def test_missing_comparison_value_repairs_prose_without_retrying_the_auditor(tmp_path, monkeypatch):
    rows = pool(2)
    rows[0]['expression_score'] = 10
    rows[1]['expression_score'] = None
    calls = []
    def missing_value(kind, payload, schema):
        calls.append(kind)
        result, metadata = model(kind, payload, schema)
        if kind == 'audit' and calls.count('audit') == 1:
            result['quantitative_comparisons'] = [{'candidate_id': payload['selected_ids'][0],
                'field': 'why_chosen', 'path': '/contexts/0/expression_score', 'order': 'ascending',
                'claimed_rank': 1, 'scope_ids': payload['selected_ids']}]
        if kind == 'repair':
            result['recommendations'][0]['why_chosen'] = 'The requested binding region is covered; the expression score is unavailable.'
        return result, metadata
    monkeypatch.setattr(review, '_model_call', missing_value)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed'
    assert calls == ['rank', 'explain', 'audit', 'repair', 'audit']
    assert 'expression score is unavailable' in receipt['recommendations'][molecule_id(rows[1])]['why_chosen']


@pytest.mark.parametrize('order,claim', [('absolute_ascending', 1), ('ascending', 2)])
def test_signed_changes_and_magnitudes_have_distinct_rankings(tmp_path, monkeypatch, order, claim):
    rows = pool(2)
    rows[0]['site_change'] = -0.9
    rows[1]['site_change'] = -0.01
    calls = []
    def signed_claim(kind, payload, schema):
        calls.append(kind)
        result, metadata = model(kind, payload, schema)
        if kind == 'explain':
            result['recommendations'][0]['evidence_paths'].append('/contexts/0/site_change')
        if kind == 'audit':
            result['quantitative_comparisons'] = [{'candidate_id': payload['selected_ids'][0],
                'field': 'tradeoff', 'path': '/contexts/0/site_change', 'order': order,
                'claimed_rank': claim, 'scope_ids': payload['selected_ids']}]
            comparison = next(item for item in payload['numeric_comparisons'] if item['path'] == '/contexts/0/site_change')
            assert comparison['absolute_ascending_rank'][molecule_id(rows[1])] == 1
            assert comparison['ascending_rank'][molecule_id(rows[1])] == 2
        return result, metadata
    monkeypatch.setattr(review, '_model_call', signed_claim)
    _, _, receipt = run(rows, tmp_path, {'candidate_limit': 2})
    assert receipt['status'] == 'completed' and calls == ['rank', 'explain', 'audit']


def test_large_fact_paths_do_not_prevent_cross_batch_comparison(tmp_path, fake_model, monkeypatch):
    from aso_agents.shortlist_evidence import compact_packet, nested_packet
    rows = pool(3)
    for i, row in enumerate(rows):
        row['long_context_name_' * 7] = {'measurement_' + str(j): i + j for j in range(150)}
    entries = list(evidence_catalog(rows).values())
    size = lambda packet: len(json.dumps(packet, separators=(',', ':')))
    cap = max(size(compact_packet([entry])) for entry in entries) + 100
    assert size(nested_packet(entries)) < cap
    assert size(compact_packet(entries[:2])) > cap
    monkeypatch.setattr(review, 'MAX_PACKET_CHARACTERS', cap)
    order, _, _ = review._rank({entry['id']: entry for entry in entries}, {}, tmp_path, {})
    assert set(order) == {entry['id'] for entry in entries}
    assert any('shared_facts' in args[1]['evidence'] or 'path_index' in args[1]['evidence'] for args in fake_model)


@pytest.mark.parametrize("minimum", [None, 1])
def test_empty_model_recommendation_is_preserved_when_reopened(tmp_path, monkeypatch, minimum):
    statements = []
    def none_supported(kind, payload, schema):
        if kind in ('explain', 'audit'):
            statements.append(deepcopy(payload['selection_contract_result']))
        if kind != 'rank':
            return model(kind, payload, schema)
        return {'ordered_ids': payload['evidence']['ids'], 'preferred_ids': [], 'suggested_size': 0,
                'summary': 'All recorded perturbations favor the opposite splicing change.'}, []
    monkeypatch.setattr(review, '_model_call', none_supported)
    rows = pool()
    goal = {'candidate_limit': 2}
    if minimum is not None:
        goal['candidate_minimum'] = minimum
    selected, selection, receipt = run(rows, tmp_path, goal)
    assert not selected and receipt['status'] == 'completed'
    assert selection['selected_count'] == 0
    assert selection['unselected_count'] == selection['eligible_count'] == len(rows)
    assert len(statements) == 2 and all(item == selection for item in statements)
    assert selection.get('shortfall_count') == minimum
    monkeypatch.setattr(review, '_model_call', lambda *a: pytest.fail('Reuse the empty recommendation'))
    selected, reopened, again = run(rows, tmp_path, goal)
    assert not selected and again['status'] == 'completed'
    assert reopened == selection == again['selection_constraints']


def test_fit_all_paths_in_one_comparison_before_splitting_into_smaller_tables(tmp_path, fake_model, monkeypatch):
    from aso_agents.shortlist_evidence import _leaves, nested_packet, screening_packet

    rows = pool(6)
    for index, row in enumerate(rows):
        row["repeat/context~" * 5] = {f"measurement_{j}": index + j for j in range(75)}
        if index % 2:
            row["optional"] = None if index == 1 else [0.0, False, 3.678912345]
    catalog = evidence_catalog(rows)
    batch = list(catalog.values())
    before = deepcopy(batch)

    def size(value):
        return len(json.dumps(value, separators=(",", ":")))

    def table(items):
        return screening_packet(items, include_provenance=True, local_ids=False)

    cap = max(size(nested_packet(batch)), size(table(batch[:3])), size(table(batch[3:])))
    assert size(table(batch)) > cap
    monkeypatch.setattr(review, "MAX_PACKET_CHARACTERS", cap)
    order, _, levels = review._rank_detailed(catalog, {}, tmp_path, {})
    assert set(order) == set(catalog)
    assert len(levels) == 1
    call, = [args[1] for args in fake_model if args[0] == "rank"]
    packet = call["evidence"]
    assert call["review_scope"]["is_final_comparison"]
    assert size(packet) <= cap and packet["ids"] == list(catalog)
    shared = {k: v for k, v in _leaves(packet["shared_facts"]) if k}
    for item in packet["candidate_facts"]:
        local = {k: v for k, v in _leaves(item["facts"]) if k}
        actual = json.dumps({**shared, **local}, sort_keys=True)
        assert actual == json.dumps(catalog[item["id"]]["facts"], sort_keys=True)
    assert batch == before


def test_small_comparison_keeps_its_existing_input_and_cache_key(tmp_path, fake_model):
    from aso_agents.shortlist_evidence import screening_packet

    catalog = evidence_catalog(pool(4))
    review._rank_detailed(catalog, {}, tmp_path, {})
    expected = screening_packet(list(catalog.values()), include_provenance=True, local_ids=False)
    assert [args[1]["evidence"] for args in fake_model if args[0] == "rank"] == [expected]
    review._rank_detailed(catalog, {}, tmp_path, {})
    assert len(fake_model) == 1


@pytest.mark.parametrize("parent_first", [False, True])
@pytest.mark.parametrize("parent", [None, 0, [], {"recorded": True}])
def test_nested_comparison_preserves_a_value_and_its_subfields(parent_first, parent):
    from aso_agents.shortlist_evidence import nested_packet

    paths = [("/fields/original~1label", parent), ("/fields/original~1label/0", False)]
    if not parent_first:
        paths.reverse()
    entries = [{"id": "a", "facts": dict(paths)}, {"id": "b", "facts": {"/fields/separate": 1}}]
    original = deepcopy(entries)
    packet = nested_packet(entries)
    node = packet["path_index"]["fields"]["original/label"]
    assert isinstance(node, list) and len(node) == 2
    for name, expected in ((node[0], parent), (node[1]["0"], False)):
        data = packet["fact_values"][name]
        assert data["available_for"] == [0]
        assert json.dumps(data["values_in_id_order"][0]) == json.dumps(expected)
    assert entries == original


def test_shared_prefix_collision_does_not_change_the_value_for_other_rows():
    from aso_agents.shortlist_evidence import nested_packet

    rows = [{"id": "a", "facts": {"/check": {}, "/check/present": 1}},
            {"id": "b", "facts": {"/check": {}}}]
    untouched = deepcopy(rows)
    packet = nested_packet(rows)
    common, descendants = packet["path_index"]["check"]
    assert packet["fact_values"][common]["shared"] == {}
    assert packet["fact_values"][descendants["present"]]["available_for"] == [0]
    assert rows == untouched


def test_reuse_one_path_index_before_splitting_a_large_comparison(tmp_path, fake_model, monkeypatch):
    from aso_agents.shortlist_evidence import indexed_packet, nested_packet, screening_packet

    # Many changing measurements have exactly the same labels in every record.
    # A nested layout still repeats each label for every ID.
    entries = []
    for i in range(12):
        facts = {f"/context/measurements/recorded_value_{j}": j + i for j in range(50)}
        if i % 2 == 0:
            facts["/metric~1a/~0key"] = None if i == 0 else False
        facts["/variant"] = 0.0 if i == 3 else 0
        entries.append({"id": f"row_{i}", "eligible": True, "facts": facts})
    original = deepcopy(entries)

    def size(packet):
        return len(json.dumps(packet, separators=(",", ":")))

    indexed = indexed_packet(entries)
    cap = size(indexed)
    assert size(screening_packet(entries, include_provenance=True, local_ids=False)) > cap
    assert size(nested_packet(entries)) > cap
    monkeypatch.setattr(review, "MAX_PACKET_CHARACTERS", cap)
    catalog = {row["id"]: row for row in entries}
    order, _, levels = review._rank_detailed(catalog, {}, tmp_path, {})
    assert set(order) == set(catalog)
    assert len(levels) == 1
    call, = [args[1] for args in fake_model if args[0] == "rank"]
    assert call["review_scope"]["is_final_comparison"] and call["evidence"] == indexed
    data = indexed["fact_values"][indexed["path_index"]["metric/a"]["~key"]]
    assert data["available_for"] == [0, 2, 4, 6, 8, 10]
    assert data["shared"] is False and data["overrides"] == {"0": None}
    variant = indexed["fact_values"][indexed["path_index"]["variant"]]
    assert type(variant["shared"]) is int and type(variant["overrides"]["3"]) is float
    assert entries == original


def test_split_when_no_detailed_representation_fits(monkeypatch):
    from aso_agents.shortlist_evidence import indexed_packet, nested_packet, screening_packet

    entries = [{"id": str(i), "facts": {"/data": str(i) * 2000}} for i in range(4)]
    cap = 6000
    monkeypatch.setattr(review, "MAX_PACKET_CHARACTERS", cap)

    def size(packet):
        return len(json.dumps(packet, separators=(",", ":")))

    table = screening_packet(entries, include_provenance=True, local_ids=False)
    assert all(size(packet) > cap for packet in [table, nested_packet(entries), indexed_packet(entries)])
    groups = review._batches(entries, packet_builder=review._ranking_packet)
    assert groups == [entries[:2], entries[2:]]
    assert all(size(review._ranking_packet(group)) <= cap for group in groups)
