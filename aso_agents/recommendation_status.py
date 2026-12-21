"""Share saved recommendation status across the terminal, GUI and report."""
from __future__ import annotations

import json
from pathlib import Path


def comparison_scope(exploration, compared, detailed):
    """Describe overlapping review groups using the recorded membership."""
    if exploration.get('comparison_scope') == 'all_indexed':
        return (f'After a concern about the first panel, the reviewer compared all {len(compared):,} '
                f'eligible ASOs and examined the full available records for {len(detailed):,}.')
    proposed = set(exploration['proposed_ids'])
    alternatives = set(exploration['challenger_ids'])
    shared = len(proposed & alternatives)
    text = f'The ranking step considered {len(proposed):,} ASOs.'
    if alternatives:
        text += (f' A separate check covered {len(alternatives):,} alternatives to the initial proposal. '
                 f'The two groups shared {shared:,} ASO{"s" if shared != 1 else ""}.')
    other = len(set(compared) - proposed - alternatives)
    if other:
        text += f' The review also examined {other:,} other ASO{"s" if other != 1 else ""}.'
    return text + ' Each ASO counts once in the comparison total.'


def draft_comparison(draft, provisional):
    """Compare distinct molecules in panel order without publishing unapproved entries or prose."""
    same = tuple(draft) == tuple(provisional)
    shared = len(set(draft).intersection(provisional))
    first = draft[0] == provisional[0]
    if same:
        note = 'The provisional list matches the unfinished draft in both membership and order.'
    else:
        note = ('The model’s draft ranked the same ASO first.' if first
                else 'The model’s draft ranked a different ASO first.')
        if len(draft) == len(provisional) == shared:
            note += ' The two lists contain the same ASOs in different orders.'
        elif not shared:
            note += ' The two lists have no ASOs in common.'
        else:
            note += f' The provisional list contains {shared} of the {len(draft)} ASOs in the draft.'
    return {'first_choice_matches': first, 'shared_count': shared, 'same_order': same}, note


def review_notice(review: dict, count: int | None = None) -> str:
    status = review.get('status')
    if status in {None, 'completed', 'no_eligible_candidates'}:
        return ''
    if status == 'reference_conflict':
        return ('No panel was ranked. Check the transcript assignments. The references do not distinguish '
                'the RNA to reduce from one requested for preservation. The report retains the assessed pool.')
    panel = (f' {count} provisional ASO{" is" if count == 1 else "s are"} available in the report.' if count else
             ' The report contains the available candidate evidence.')
    if status == 'skipped':
        return 'Recommendation review was skipped at your request.' + panel
    notice = 'Recommendation review remains incomplete.' + panel
    comparison = review.get('draft_comparison')
    if (count and status == 'unavailable' and isinstance(comparison, dict)
            and comparison.get('first_choice_matches') is False):
        notice += ' The unapproved draft ranked a different ASO first.'
    return notice


def unfulfilled_panel_notice(result: dict) -> str:
    """Explain an attested empty selection without masking a separate failure."""
    if result.get("status") not in ("fatal", "failed", "error"):
        return ""
    error = result.get("error")
    integrity = result.get("integrity")
    review = result.get("recommendation_review")
    if not all(isinstance(value, dict) for value in (error, integrity, review)):
        return ""
    delivery = integrity.get("design_delivery")
    if not isinstance(delivery, dict) or integrity.get("ok") is not False:
        return ""
    reason = ["requested_candidate_count_not_delivered"]
    if (
        error.get("kind") != "integrity_check_failed"
        or error.get("blocking_errors") != reason
        or integrity.get("blocking_errors") != reason
        or delivery.get("errors") != reason
        or delivery.get("status") != "unfulfilled"
        or review.get("status") != "no_eligible_candidates"
    ):
        return ""
    counts = (review.get("panel_count"), delivery.get("candidate_rows"),
              delivery.get("selected_panel_distinct_molecules"), delivery.get("complete_pool_distinct_molecules"))
    if not all(type(count) is int and count == 0 for count in counts):
        return ""
    message = "No ASOs met all selection requirements. The requested minimum was not met."
    if integrity.get("report_exists") is True:
        message += " Check the saved report for missing predictions and criteria that were not met."
    if error.get("message") and error.get("message") != message:
        return ""
    return message


def completion_review(run_dir, artifacts=None) -> dict:
    """Read a declared shortlist or its canonical/legacy run location."""
    from .run_layout import resolve_run_file
    declared = (artifacts or {}).get('recommended_shortlist_json')
    path = Path(declared) if declared else resolve_run_file(run_dir, 'recommended_shortlist.json') if run_dir else None
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {'status': 'unavailable', 'completion_notice': 'Recommendation results could not be read. Open the report for the saved analysis.'}
    if not isinstance(payload, dict):
        return {'status': 'unavailable', 'completion_notice': 'Recommendation results could not be read. Open the report for the saved analysis.'}
    review = payload.get('review') or {}
    if not isinstance(review, dict) or not review:
        return {}
    records = payload.get('records')
    count = len(records) if isinstance(records, list) else None
    return {**{key: review[key] for key in ('status', 'failure_code', 'draft_molecule_count', 'draft_comparison',
                'reviewed_molecule_count', 'eligible_molecule_count', 'compared_molecule_count') if key in review},
            'panel_count': count, 'completion_notice': review_notice(review, count)}
