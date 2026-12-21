"""Recommendation coverage describes the actual level of evidence review."""
from aso_agents.report_recommendations import recommendations_html
from test_report_recommendation_browser import recommendation_data


def test_query_review_distinguishes_survey_comparison_and_complete_evidence():
    data = recommendation_data(3)
    data['recommendation_review'].update(
        review_coverage={'indexed_molecule_count': 4057, 'matched_molecule_count': 100,
                         'compared_molecule_count': 64, 'fully_reviewed_molecule_count': 12},
        selection_process={'summary': 'Candidates were compared across recorded activity and target coverage.',
            'steps': [{'rationale': 'Retain activity predictions under the requested conditions.',
                       'matched_count': 100, 'unknown_count': 15},
                      {'rationale': '<script>unsafe()</script>'}]})
    rendered = recommendations_html(data)
    assert '3 recommended from 4,057 eligible ASOs.' in rendered
    assert '4,057 ASOs reviewed' not in rendered
    assert 'ASOs individually compared</dt><dd>64' in rendered
    assert 'ASOs reviewed using all available records</dt><dd>12' in rendered
    assert '100 ASOs matched; 15 ASOs had unavailable measurements.' in rendered
    assert 'How these ASOs were chosen' in rendered
    assert '&lt;script&gt;unsafe()&lt;/script&gt;' in rendered
    assert '<script>unsafe()' not in rendered


def test_legacy_and_provisional_receipts_keep_their_original_coverage_meaning():
    data = recommendation_data(3)
    assert '3 recommended from 3 ASOs reviewed.' in recommendations_html(data)
    data['recommendation_review'].update(status='unavailable',
        review_coverage={'indexed_molecule_count': 4057},
        selection_process={'summary': 'Unapproved proposal'})
    rendered = recommendations_html(data)
    assert 'Provisional panel' in rendered
    assert 'Unapproved proposal' not in rendered
    assert 'ASOs reviewed' not in rendered


def test_new_run_projection_carries_saved_review_coverage_into_html(tmp_path):
    import json
    from aso_agents.report_explorer_data import project_run
    from aso_agents.readable_report import basic_document
    from test_report_explorer import run_fixture
    run_fixture(tmp_path)
    path = tmp_path/'artifacts/candidates/recommended_shortlist.json'
    saved = json.loads(path.read_text())
    saved['review'] = {'status': 'completed', 'summary': 'A complementary research panel.',
        'review_strategy': 'query_guided',
        'review_coverage': {'indexed_molecule_count': 4057, 'matched_molecule_count': 100,
            'compared_molecule_count': 64, 'fully_reviewed_molecule_count': 12},
        'selection_process': {'summary': 'Compared recorded activity and binding positions.', 'steps': []}}
    path.write_text(json.dumps(saved))
    data = project_run(tmp_path)
    assert data['recommendation_review']['review_coverage'] == saved['review']['review_coverage']
    rendered = basic_document('Test', '# Results', candidate_data=data)
    assert '1 recommended from 4,057 eligible ASOs.' in rendered
    assert 'the reviewer compared 64 individually and examined the full available record for 12' in rendered
    assert 'ASOs individually compared</dt><dd>64' in rendered


def test_review_counts_and_shared_gaps_precede_the_first_recommendation():
    from aso_agents.report_assessment import render_shortlist_markdown

    review = {'status': 'completed', 'eligible_molecule_count': 6,
              'review_coverage': {'indexed_molecule_count': 6, 'compared_molecule_count': 5,
                                  'fully_reviewed_molecule_count': 3},
              'ranked_ids': list('abcdef'), 'compared_ids': list('abcde'),
              'fully_reviewed_ids': list('cde'), 'selected_ids': list('ce')}
    records = [{'recommendation_order': i, 'antisense_5to3': label,
                'assessment': {'unavailable_evidence': gaps}}
               for i, (label, gaps) in enumerate([
                   ('A', ['complete_off_target_screen', 'physical_sequence_motif_screen']),
                   ('G', ['complete_off_target_screen'])], 1)]
    text = render_shortlist_markdown({'review': review, 'records': records}, 6)
    summary = 'Of 6 eligible ASOs, the reviewer compared 5 individually and examined the full available record for 3.'
    shared = 'One check is missing across all 2 selected ASOs — complete off-target search.'
    assert summary in text and shared in text
    assert text.index(shared) < text.index('| Order')
    assert text.count('sequence motif check') == 1
    data = recommendation_data(2)
    data['recommendation_review'] = review
    assert summary in recommendations_html(data)
    records[1]['assessment'].clear()
    assert shared not in render_shortlist_markdown({'review': review, 'records': records}, 6)


def test_summary_never_infers_missing_counts_or_overstates_coverage():
    from aso_agents.report_assessment import review_coverage_summary

    counts = {'indexed_molecule_count': 8, 'compared_molecule_count': 6, 'fully_reviewed_molecule_count': 2}
    review = {'status': 'completed', 'review_coverage': counts}
    assert review_coverage_summary(review, 2)
    for changes in [
        {'status': 'pending'}, {'review_coverage': {}}, {'eligible_molecule_count': 7},
        {'review_coverage': {**counts, 'compared_molecule_count': False}},
        {'review_coverage': {**counts, 'fully_reviewed_molecule_count': 7}},
        {'reviewed_molecule_count': 8}, {'selected_ids': ['a', 'a']},
        {'fully_reviewed_ids': ['a', 'b'], 'selected_ids': ['a', 'c']},
    ]:
        assert not review_coverage_summary({**review, **changes}, 2)
    assert not review_coverage_summary(review, 3)


def test_saved_comparison_counts_overlap_once_in_markdown_and_browser(tmp_path):
    import json
    from aso_agents.report_assessment import render_shortlist_markdown
    from aso_agents.report_explorer_data import project_run
    from test_report_explorer import run_fixture

    run_fixture(tmp_path)
    path = tmp_path / 'artifacts/candidates/recommended_shortlist.json'
    saved = json.loads(path.read_text())
    survey = {'method': 'query_guided', 'indexed_ids': list('abcdefg'),
              'proposed_ids': list('abcd'), 'challenger_ids': list('de'),
              'compared_ids': list('def')}
    saved['review'] = {'status': 'completed', 'review_strategy': 'query_guided',
        'ranked_ids': list('abcdefg'), 'compared_ids': list('abcdef'),
        'fully_reviewed_ids': ['d'], 'selected_ids': ['d'],
        'review_levels': [{'exploration': survey}],
        'review_coverage': {'indexed_molecule_count': 7, 'compared_molecule_count': 6,
                            'fully_reviewed_molecule_count': 1},
        'selection_process': {'summary': 'Old count narrative', 'steps': []}}

    def views():
        path.write_text(json.dumps(saved))
        data = project_run(tmp_path)
        assert 'review_levels' not in data['recommendation_review']
        return render_shortlist_markdown(saved, 7), recommendations_html(data)

    for text in views():
        assert 'compared 6 individually' in text and 'ranking step considered 4 ASOs' in text
        assert 'two groups shared 1 ASO.' in text and 'examined 1 other ASO.' in text
        assert 'Old count narrative' not in text
    for invalid in (None, ['d', 'd'], ['d', 'z'], ['d', 1], ['c']):
        survey['challenger_ids'] = invalid
        for text in views():
            assert 'two groups shared' not in text and 'Old count narrative' not in text
            assert 'ranking step considered' not in text


def test_review_does_not_assume_zero_when_the_count_is_absent():
    data = recommendation_data(2)
    review = data['recommendation_review']
    del review['reviewed_molecule_count']
    for coverage in (None, {'indexed_molecule_count': None}, {'indexed_molecule_count': 1}):
        review['review_coverage'] = coverage
        assert 'recommended from' not in recommendations_html(data)
