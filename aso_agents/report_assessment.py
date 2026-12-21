"""Plain reading labels for the saved per-molecule assessment.

No assessment is rerun here. Unknown fields keep their recorded identifiers.
"""
from __future__ import annotations

from .report_candidate_view import MOTIF_LABELS


EVIDENCE_LABELS = {
    'physical_sequence_motif_screen': 'sequence motif check',
    'complete_off_target_screen': 'complete off-target search',
    'off_target_reference_identity': 'off-target reference identity',
    'attested_physical_chemistry': 'verified sugar and backbone chemistry',
    'target_RNA_accessibility': 'prediction of how exposed the target RNA site is',
    'splice_safeguard_measurements': 'predictions for the protected splice sites',
    'splice_safeguard_review': 'biological review of the splice safeguards',
    'distinct_product_references': 'a reference feature that distinguishes the requested RNA products',
}


def review_coverage_summary(review, panel_count):
    """Distinguish the search pool, individual comparisons and full record review."""
    coverage = review.get('review_coverage')
    if review.get('status') != 'completed' or not isinstance(coverage, dict):
        return ''
    indexed = coverage.get('indexed_molecule_count')
    compared = coverage.get('compared_molecule_count')
    detailed = coverage.get('fully_reviewed_molecule_count')
    if not all(type(count) is int for count in (panel_count, detailed, compared, indexed)):
        return ''
    if not 0 < panel_count <= detailed <= compared <= indexed:
        return ''
    for key, expected in [('eligible_molecule_count', indexed), ('reviewed_molecule_count', compared)]:
        if key in review and (type(review[key]) is not int or review[key] != expected):
            return ''
    # Older records have only aggregates. Where IDs exist, do not repeat
    # totals that disagree with the saved membership of a review stage.
    previous = None
    for key, count in [('ranked_ids', indexed), ('compared_ids', compared),
                       ('fully_reviewed_ids', detailed), ('selected_ids', panel_count)]:
        if key not in review:
            continue
        ids = review[key]
        if not isinstance(ids, list) or not all(isinstance(item, str) and item for item in ids):
            return ''
        members = set(ids)
        if len(ids) != count or len(members) != count or (previous is not None and not members <= previous):
            return ''
        previous = members
    unit = 'ASO' if indexed == 1 else 'ASOs'
    return (f'Of {indexed:,} eligible {unit}, the reviewer compared {compared:,} individually '
            f'and examined the full available record for {detailed:,}. '
            'These counts describe the review. Biological activity requires experimental evidence.')


def review_group_summary(review):
    """Recover the comparison groups from a saved query without changing the receipt."""
    levels = review.get('review_levels')
    if not isinstance(levels, list) or not levels or not isinstance(levels[0], dict):
        return ''
    survey = levels[0].get('exploration')
    if not isinstance(survey, dict) or survey.get('method') != 'query_guided':
        return ''
    compared = review.get('compared_ids')
    detailed = review.get('fully_reviewed_ids')
    groups = [survey.get(key) for key in ('indexed_ids', 'proposed_ids', 'challenger_ids', 'compared_ids')]
    for ids in [*groups, compared, detailed, review.get('ranked_ids')]:
        if (not isinstance(ids, list) or not all(isinstance(key, str) and key for key in ids)
                or len(ids) != len(set(ids))):
            return ''
    indexed, proposed, alternatives, inspected = map(set, groups)
    if (not set(detailed) <= set(compared) or indexed != set(review['ranked_ids'])
            or not alternatives <= inspected
            or not proposed <= indexed or not set(compared) <= indexed):
        return ''
    if survey.get('comparison_scope') == 'all_indexed':
        proposed = indexed
    if not proposed or (proposed | inspected | set(detailed)) != set(compared):
        return ''
    from .recommendation_status import comparison_scope
    return comparison_scope(survey, compared, detailed)


def shared_evidence_gaps(records):
    """Describe only named checks known to be missing from every selection."""
    if len(records) < 2:
        return ''
    shared = set(EVIDENCE_LABELS)
    for record in records:
        gaps = (record.get('assessment') or {}).get('unavailable_evidence')
        if not isinstance(gaps, list) or not all(isinstance(key, str) for key in gaps):
            return ''
        shared.intersection_update(gaps)
    labels = [label for key, label in EVIDENCE_LABELS.items() if key in shared]
    if not labels:
        return ''
    if len(labels) == 1:
        return f'One check is missing across all {len(records):,} selected ASOs — {labels[0]}.'
    return f'These checks are missing for all {len(records):,} selected ASOs — ' + ', '.join(labels) + '.'


def evidence_gaps(record):
    assessment = record.get('assessment') or {}
    missing = assessment.get('unavailable_evidence')
    if not isinstance(missing, list) or not all(isinstance(item, str) for item in missing):
        return 'Missing-check details unavailable'
    return '; '.join(EVIDENCE_LABELS.get(item, item) for item in missing) or 'None recorded'


def motif_notes(record):
    flags = record.get('motif_flags')
    if not isinstance(flags, list):
        return 'Motif results unavailable'
    assessed = {flag.get('rule_id'): flag for flag in ((record.get('assessment') or {}).get('motifs') or {}).get('flags') or []}
    notes = []
    for flag in flags:
        label = MOTIF_LABELS.get(flag, str(flag))
        applicability = (assessed.get(flag) or {}).get('applicability')
        if applicability in {'outside_studied_architecture', 'outside_studied_chemistry'}:
            label += '; this ASO uses a different chemistry'
        elif applicability == 'context_dependent':
            label += '; effect depends on chemistry and biological context'
        notes.append(label)
    return '; '.join(notes) or 'None flagged'


def prediction_note(record):
    assessment = record.get('assessment') or {}
    native = (assessment.get('native_prediction') or {}).get('directional_status')
    notes = {
        'opposing_predictions': 'Splicing predictions favor the opposite direction.',
        'no_directional_support': 'The recorded predictions give no support for the requested splicing change.',
        'mixed_or_partial_predictions': 'Splicing predictions give mixed or partial support.',
        'incomplete_prediction_evidence': 'Splicing predictions for this ASO are incomplete.',
    }
    parts = [notes[native]] if native in notes else []
    guards = (assessment.get('splice_safeguards') or {}).get('status')
    if guards == 'failed':
        reports = (assessment.get('splice_safeguards') or {}).get('reports') or record.get('safeguard_report') or []
        failed = [g for g in reports if g.get('passes') is False or g.get('status') in {'fail', 'failed'}]
        if failed and all(g.get('required') is False for g in failed):
            parts.append('A review-only splice check exceeded its recorded bounds.')
        elif any(g.get('required') is True for g in failed):
            parts.append('A required splice check exceeded its recorded bounds.')
        else:
            parts.append('Predicted changes at protected splice sites exceed the specified limits.')
    elif guards == 'unmeasured':
        parts.append('Predictions for protected splice sites are unavailable.')
    if any((report.get('review') or {}).get('status') == 'unavailable'
           for report in (assessment.get('splice_safeguards') or {}).get('reports') or []):
        parts.append('Safeguard review is incomplete; the recorded default checks were used.')
    return ' '.join(parts)


def _empty_shortlist(shortlist, pool_count, include_rationale):
    """Describe the saved outcome without implying there are rows to inspect."""
    lines = ['# Recommendation outcome' if include_rationale else '## Selection checks']
    review = shortlist.get('review') or {}
    if shortlist.get('status') == 'reference_conflict':
        if include_rationale:
            lines[0] = '# Check the transcript assignments'
        else:
            lines.append((shortlist.get('product_reference_limit') or {}).get('message') or review.get('summary', ''))
    if include_rationale:
        lines.extend(review[key] for key in ('summary', 'size_reason') if review.get(key))
    if not isinstance(shortlist.get('records'), list):
        lines.append('Shortlist records are unavailable.')
    elif shortlist.get('status') == 'awaiting_size_preference':
        lines.append('Choose a shortlist size to complete selection. The full assessed pool is available.')
    else:
        if shortlist.get('status') == 'reference_conflict':
            lines.append('No ASOs were selected.')
        elif include_rationale and type(pool_count) is int and pool_count > 0:
            unit = 'ASO' if pool_count == 1 else 'ASOs'
            lines.append(f'The assessed pool contained {pool_count} eligible {unit}. No ASOs were selected.')
        elif include_rationale and pool_count == 0 and type(pool_count) is int:
            lines.append('The assessed pool contained no eligible ASOs.')
        else:
            lines.append('No ASOs were selected.')
        shortfall = shortlist.get('minimum_count_shortfall')
        if type(shortfall) is int and shortfall > 0:
            unit = 'ASO' if shortfall == 1 else 'ASOs'
            lines.append(f'The requested minimum of {shortfall} {unit} was not met.')
    return '\n\n'.join(lines) + '\n'


def render_shortlist_markdown(shortlist, pool_molecule_count, *, include_rationale=True, goal=None):
    """Render the recorded order, missing checks and chemistry-scoped flags.

    Reports with recommendation cards can render checks alone by setting
    include_rationale=False. Both views retain the same evidence table.
    """
    records = shortlist.get('records') or []
    if not records:
        return _empty_shortlist(shortlist, pool_molecule_count, include_rationale)
    reviews = any(prediction_note(record) for record in records)
    guarded = any(record.get('safeguard_status') != 'not_requested' for record in records)
    headers = ['Order', 'ASO (5′→3′)', 'Status', 'Evidence gaps']
    if reviews:
        headers.append('Review note')
    if guarded:
        headers.append('Splice safeguards')
    headers += ['Off-target screen', 'Motif flags', 'Reference Tm (°C)', 'Reference ΔG (kcal/mol)']
    review = shortlist.get('review') or {}
    reviewed = review.get('status') in {None, 'completed'}
    from .report_exon_names import shortlist_exon_notes
    introduction = [line for note in shortlist_exon_notes(goal) for line in (note, '')]
    limit = shortlist.get('product_reference_limit')
    if limit:
        introduction += [limit['message'], '']
    coverage = review_coverage_summary(review, len(records))
    if include_rationale and coverage:
        introduction.extend([coverage, ''])
        if groups := review_group_summary(review):
            introduction.extend([groups, ''])
    if include_rationale and review.get('status') == 'completed':
        from .shortlist_report_sources import pool_comparison_view
        comparison, details = pool_comparison_view(shortlist)
        if comparison:
            introduction.extend([comparison, '', '<details><summary>Scores behind the comparison</summary>',
                                 '', details, '', '</details>', ''])
        gaps = shared_evidence_gaps(records)
        if gaps:
            introduction.extend([gaps, ''])
    if include_rationale and review.get('summary'):
        introduction += [review['summary'], '', review.get('size_reason') or '', '']
    for record in records:
        item = record.get('recommendation_review') or {}
        explanation = (record.get('provisional_order') or {}).get('explanation')
        if include_rationale and not reviewed and explanation:
            introduction += [f"## {record['recommendation_order']}. {record['antisense_5to3']}", '',
                             explanation, '']
        if include_rationale and item and reviewed:
            introduction += [f"## {record['recommendation_order']}. {record['antisense_5to3']}", '',
                item['why_chosen'], '']
            if item.get('report_comparison'):
                introduction += [item['report_comparison'], '']
            introduction += ['**Tradeoff:** ' + item['tradeoff'], '',
                '**Panel role:** ' + item['panel_role'], '']
            if item.get('report_checks'):
                introduction += ['**Recorded checks**', '', *('- ' + note for note in item['report_checks']), '']
            if item.get('rank_checks'):
                introduction += ['**Values behind the rankings**', '', *('- ' + note for note in item['rank_checks']), '']
    title = '# Provisional panel' if not reviewed else '# Exploratory panel' if limit else '# Recommended shortlist'
    scope = 'exploratory' if limit else 'recommended' if reviewed else 'provisional'
    lines = [title if include_rationale else '## Selection checks', '', *introduction,
        (f'{len(records)} distinct molecules selected; {pool_molecule_count} in the assessed eligible pool.'
         if include_rationale else f'Checks for {len(records)} {scope} ASO{"s" if len(records) != 1 else ""}.'), '',
        'This table gives the selection checks for the ASOs in panel order. Evidence gaps name the checks still missing.', '',
        'Off-targets are other sequences an ASO may also bind.' + (' Splice safeguards check whether predicted changes at protected splice sites stay within the specified limits.' if guarded else ''), '',
        'Motif flags identify short sequence patterns. Each flag names its study context; its relevance depends on the ASO chemistry.', '',
        '| ' + ' | '.join(headers) + ' |',
        '|' + '---|' * len(headers)]
    statuses = {'provisional': 'Some evidence unavailable', 'computational_candidate': 'Computational checks available',
                'exploratory': 'Prediction requires review'}
    guards = {'passed': 'Within the specified limits', 'failed': 'Outside the specified limits',
              'unmeasured': 'Measurements unavailable', 'not_requested': 'Outside this analysis',
              'monitoring_only': 'Changes recorded for context'}
    screens = {'complete_within_declared_scope': 'Completed', 'incomplete_or_unavailable': 'Incomplete or unavailable'}
    def cell(value):
        return str(value if value is not None else 'unavailable').replace('|', '\\|').replace('\n', ' ')
    for record in records:
        values = [record.get('recommendation_order'), record.get('antisense_5to3'),
                  statuses.get(record.get('recommendation_status'), record.get('recommendation_status')),
                  evidence_gaps(record)]
        if reviews:
            values.append(prediction_note(record) or 'No additional review note')
        if guarded:
            values.append(guards.get(record.get('safeguard_status'), record.get('safeguard_status')))
        values += [screens.get(record.get('off_target_status'), record.get('off_target_status')), motif_notes(record),
                   record.get('reference_tm_c'), record.get('reference_delta_g_kcal_mol')]
        lines.append('| ' + ' | '.join(cell(value) for value in values) + ' |')
    lines.extend(['', 'Tm (melting temperature) and ΔG (binding free energy) describe a perfectly matched, unmodified RNA/DNA duplex at 1 M sodium. These values provide a common sequence reference. The modified ASO’s affinity requires chemistry-specific measurements.'])
    if guarded:
        from .report_explorer_data import safeguard_summary
        details = []
        for record in records:
            for check in safeguard_summary(record, {})['details']:
                details.append(f"- ASO {record.get('recommendation_order')}: {check['text']}" +
                               (' ' + check['reason'] if check['reason'] else ''))
        if details:
            lines.extend(['', '<details><summary>Splice check bounds and simulations</summary>', '',
                          *details, '', '</details>'])
    if include_rationale:
        lines.extend(['', 'Selection applies the requested filters, then the design ranking, comparable off-target checks and relevant sequence motifs. Requested panel roles take priority. Full CSV/JSON records include the exact statuses, reference conditions and any predicted changes at unannotated splice sites.'])
    if shortlist.get('status') == 'awaiting_size_preference':
        lines.extend(['', 'Choose a shortlist size to complete selection. The full assessed pool is available.'])
    elif shortlist.get('minimum_count_shortfall'):
        lines.extend(['', f"The requested minimum is unmet by {shortlist['minimum_count_shortfall']} distinct molecules under the retained constraints."])
    return '\n'.join(lines) + '\n'
