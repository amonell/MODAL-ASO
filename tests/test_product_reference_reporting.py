"""A verified list and completed review cannot establish which RNA responds."""
import csv
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from aso_agents.candidate_assessment import assess_candidates, write_assessment_artifacts
from aso_agents.report_assessment import render_shortlist_markdown
from aso_agents.report_explorer_data import project_run
from aso_agents.report_explorer import explorer_html
from aso_agents.report_recommendations import recommendations_html
from aso_agents.shortlist_evidence import review_context
from aso_agents import splice_priority_scope as scope
from test_candidate_assessment import row
from test_report_explorer import run_fixture
from test_splice_priority_scope import same_record

from aso_agents.pipeline import checkpoints as pipeline_checkpoints
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling


def shared(strand='+'):
    goal = same_record(strand)
    goal.update(intent='splice_modulation', candidate_limit=1,
                splice_isoform_objectives=[{'isoform_label': 'changed', 'desired_abundance': 'decrease',
                                            'objective_scope': 'specific_isoform'}],
                design_programs=[{'program_id': 'p', 'modality': 'steric', 'intent': 'splice_modulation',
                                  'isoform_label': 'changed', 'target_type': 'isoform'}])
    return goal


@pytest.mark.parametrize('strand', ['+', '-'])
def test_reconstruct_limitation_from_current_references_without_a_saved_diagnostic(strand):
    goal = shared(strand)
    before = deepcopy(goal)
    result = scope.product_reference_limit(goal)
    assert result['error'] == 'indistinguishable_product_references'
    assert result['reference_conflicts'] == [{'requested_product': 'changed',
        'protected_products': ['normal'], 'shared_transcript_id': 'TX_NORMAL.2'}]
    assert 'same transcript' in result['message']
    assert 'selective reduction' in result['message']
    assert result['message'] in review_context(goal)['unresolved_site_selection']
    assert goal == before


@pytest.mark.parametrize('change', [
    'other_version', 'different_boundary', 'other_intent', 'explicit_event', 'other_program',
    'other_label', 'independent_action', 'missing_reference', 'missing_objective',
    'other_direction', 'missing_plan', 'unresolved', 'aggregate', 'unscoped_product',
])
def test_do_not_downgrade_an_independent_target_or_trust_a_stale_error(change):
    goal = shared()
    goal['splice_strategy_analysis_error'] = scope.product_reference_limit(goal)
    changed = goal['isoform_transcripts']['changed']
    if change == 'other_version':
        changed['metadata']['versioned_id'] = 'TX_NORMAL.3'
    elif change == 'different_boundary':
        changed['exons_tx'][1]['end'] += 1
    elif change == 'other_intent':
        goal['intent'] = 'knockdown'
    elif change == 'explicit_event':
        goal['explicit_splice_targets'] = [{'target_type': 'feature'}]
    elif change == 'other_program':
        goal['design_programs'].append({'modality': 'gapmer', 'program_id': 'q'})
    elif change == 'other_label':
        goal['design_programs'][0]['isoform_label'] = 'other'
    elif change == 'independent_action':
        goal['splice_site_plan'][0]['delta_direction'] = 'increase'
    elif change == 'missing_reference':
        changed.pop('exons_tx')
    elif change == 'missing_objective':
        goal.pop('splice_isoform_objectives')
    elif change == 'other_direction':
        goal['splice_isoform_objectives'][0]['desired_abundance'] = 'increase'
    elif change == 'missing_plan':
        goal.pop('splice_site_plan')
    elif change == 'unresolved':
        goal['preservation_targets'][0]['isoform_label'] = 'other'
    elif change == 'aggregate':
        goal['splice_isoform_objectives'][0]['objective_scope'] = 'aggregate_class'
    elif change == 'unscoped_product':
        goal['splice_isoform_objectives'].append({'desired_abundance': 'decrease'})
    assert scope.product_reference_limit(goal) is None
    assert 'product_reference_limit' not in review_context(goal)
    assert assess_candidates([row()], goal)[0]['candidate_assessment']['recommendation_status'] != 'exploratory'


@pytest.mark.parametrize('status', ['completed', 'unavailable', 'pending', 'skipped'])
def test_delivery_keeps_rank_measurements_and_review_result_separate(tmp_path, status):
    goal = shared()
    review = {'status': status, 'summary': 'Ranked the available comparisons.', 'reviewed_molecule_count': 1}
    original = deepcopy(review)
    original_goal, _, sample = run_fixture(tmp_path)
    goal['steric_design_jobs'] = original_goal['steric_design_jobs']
    raw = {**row(sample[0]['Synthesis']), **sample[0]}
    baseline = assess_candidates([raw], {})[0]
    pool = assess_candidates([raw], goal)
    assessment = pool[0]['candidate_assessment']
    assert assessment['recommendation_status'] == 'exploratory'
    assert assessment['selection_eligible']
    assert 'distinct_product_references' in assessment['unavailable_evidence']
    for k,v in baseline['candidate_assessment'].items():
        if k not in {'recommendation_status', 'unavailable_evidence'}:
            assert assessment[k] == v
    paths = write_assessment_artifacts(pool, pool, goal, tmp_path / 'artifacts/candidates', review=review)
    assert review == original
    with open(paths['recommended_shortlist_json']) as f:
        short = json.load(f)
    assert short['status'] == 'provisional' and short['review'] == review
    assert short['records'][0]['recommendation_order'] == 1
    assert short['product_reference_limit'] == scope.product_reference_limit(goal)
    with open(paths['recommended_shortlist_csv']) as f:
        item, = csv.DictReader(f)
    assert item['recommendation_status'] == 'exploratory'
    assert item['recommendation_review_status'] == status
    assert item['product_reference_limit'] == short['product_reference_limit']['message']
    for rationale in (True, False):
        md = render_shortlist_markdown(short, 1, include_rationale=rationale)
        assert 'selective reduction' in md and '# Recommended shortlist' not in md
        assert 'distinct_product_references' not in md
    data = project_run(tmp_path, goal=goal)
    assert data['panel_label'] == 'Exploratory panel'
    assert data['recommendation_review']['status'] == status
    html = recommendations_html(data)
    assert 'selective reduction' in html and 'Recommended ASOs' not in html
    assert 'Add recommended' not in html and 'recommended from' not in html
    assert 'Exploratory panel' in html
    controls = explorer_html(data)
    assert 'Exploratory panel only' in controls and 'Add exploratory panel' in controls
    assert 'Recommended ASOs only' not in controls and 'Add recommended' not in controls
    from aso_agents import report_presentation as presentation
    from aso_agents.readable_report import readable_markdown_html
    intro = "# Run Output Summary\n\nStatus.\n\n## Practical interpretation\nResults."
    text = presentation.append_shortlist_section(
        intro, Path(paths['recommended_shortlist_md']), tmp_path)
    notice = (presentation.EXPLORATORY_NOTICE if status == 'completed'
              else presentation.PROVISIONAL_NOTICE).strip('*')
    assert text.index(notice) < text.index('Status.')
    page = readable_markdown_html(text, tmp_path, explorer='<section>Selection view</section>')
    assert page.count(notice) == 1 and page.index(notice) < page.index('Selection view')
    assert 'selective reduction' in page


def test_recompute_after_correction_ignores_stale_saved_error(tmp_path):
    goal = shared()
    goal['splice_strategy_analysis_error'] = scope.product_reference_limit(goal)
    goal['isoform_transcripts']['changed']['exons_tx'][1]['end'] += 1
    rows = assess_candidates([row()], goal)
    paths = write_assessment_artifacts(rows, rows, goal, tmp_path, review={'status': 'completed'})
    with open(paths['recommended_shortlist_json']) as f:
        short = json.load(f)
    assert short['status'] == 'ready' and 'product_reference_limit' not in short
    with open(paths['recommended_shortlist_csv']) as f:
        assert 'product_reference_limit' not in next(csv.DictReader(f))
    assert 'Exploratory panel' not in render_shortlist_markdown(short, 1)


def test_never_replace_a_missing_list_or_minimum_shortfall(tmp_path):
    goal = shared()
    goal['candidate_minimum'] = 2
    rows = assess_candidates([row()], goal)
    for selected, expected in [([], 'no_recommended_candidates'), (rows, 'insufficient_eligible_candidates')]:
        paths = write_assessment_artifacts(rows, selected, goal, tmp_path, review={'status': 'completed'})
        with open(paths['recommended_shortlist_json']) as f:
            short = json.load(f)
        assert short['status'] == expected and len(short['records']) == len(selected)


@pytest.mark.parametrize('same', [True, False])
def test_resolution_returns_limit_before_any_design_or_review(tmp_path, monkeypatch, same):
    from aso_agents import pipeline_tools as pipeline
    goal = shared()
    goal['target_context'] = 'general human baseline'
    if not same:
        goal['isoform_transcripts']['changed']['exons_tx'][1]['end'] += 1
    saved = {'isoform_transcripts': goal['isoform_transcripts'], 'splice_site_plan': goal['splice_site_plan']}
    path = tmp_path/'state.json'
    state = dict(status='goal_schema_ready', phase='goal_schema_ready', request='Compare these products.',
                 run_dir=str(tmp_path), active_runner={'tool': 'tool_resolve_isoforms_and_sites'}, force_rerun_stages=[])
    path.write_text(json.dumps(state))
    context = {'payload': {}, 'structured_goal': goal, 'final_payload': {'structured_goal': goal}, 'request_envelope': {}}
    monkeypatch.setattr(pipeline_stage, '_prepare_execution_stage',
                        lambda **_: {'status': 'ok', 'state': state, 'run_dir': str(tmp_path)})
    monkeypatch.setattr(pipeline_runtime, 'provider_credentials_available', lambda: False)
    monkeypatch.setattr(pipeline_tiling, '_load_goal_context_from_run_dir', lambda _: context)
    monkeypatch.setattr(pipeline_checkpoints, '_save_goal_payload', lambda *_: None)
    monkeypatch.setattr(pipeline_checkpoints, '_maybe_rename_run_dir_with_gene', lambda **_: (
        str(tmp_path), context['payload'], goal, context['final_payload'], False, str(path)))
    monkeypatch.setattr(pipeline_runtime, '_goal_runtime_module',
                        lambda: SimpleNamespace(_resolve_isoform_transcripts=lambda *a, **kw: deepcopy(saved)))
    result = pipeline.tool_resolve_isoforms_and_sites(str(path))
    assert result['status'] == 'ok' and result['isoform_count'] == 2
    assert ('product_reference_limit' in result) is same
    if same:
        assert result['product_reference_limit'] == scope.product_reference_limit(goal)
    assert pipeline._load_state(str(path))['status'] == 'resolution_ready'
