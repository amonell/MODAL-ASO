"""Translate explicit transcript-preservation constraints into reference junctions."""
from copy import deepcopy
from .splice_safeguards import DEFAULT_GUARD_TOLERANCE


def partition_primary_routes(entries, protected_sites, *, label_for, direction_for):
    """Exclude direct suppression before review, without altering the full monitoring plan."""
    available, excluded, seen = [], [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        label, direction = label_for(entry), direction_for(entry)
        if not label or direction not in {'increase', 'decrease'} or (label, direction) in seen:
            continue
        seen.add((label, direction))
        if direction == 'decrease' and label in protected_sites:
            excluded.append({'label': label, 'direction': direction,
                             'reason': 'Direct suppression of an annotated junction used by an explicitly preserved transcript.',
                             'reference_evidence': protected_sites[label]})
        else:
            available.append(entry)
    return available, excluded


def preservation_conflict_message(count):
    subject = 'The proposed site belongs' if count == 1 else f'All {count} proposed sites belong'
    return (f'No site was selected for suppression. {subject} to transcripts you asked to preserve. '
            'Check the transcript assignments and whether the measured '
            'sites distinguish the requested RNA products.')


_OLD_NO_PRIORITIES = (
    'No proposed splice site had an eligible direction after review. '
    'No site was ranked. Check the requested change and the transcript assignments.'
)


def _later_ranking(goal, final):
    """An explicit final result supersedes a route carried forward from a previous plan."""
    for source in (final, goal):
        if not isinstance(source, dict):
            continue
        if source.get('strategy_routing_skipped'):
            return ''
        if 'strategy_routing' not in source:
            continue
        routing = source['strategy_routing']
        goals = routing.get('goals') if isinstance(routing, dict) else None
        if not isinstance(goals, list):
            return ''
        counts = [
            row.get('measurement_count', row.get('observed_support'))
            for row in goals
            if isinstance(row, dict) and type(row.get('rank')) is int and row['rank'] > 0
            and row.get('modality') in (None, '', 'steric')
        ]
        if not counts:
            return ''
        basis = ' by predicted splice response' if all(type(n) is int and n > 0 for n in counts) else ''
        return f' The later ranking compares candidate sets{basis}. It does not resolve the initial site choice.'
    return ''


def planning_notices(goal, final):
    """Map original planning alerts to report text, including alerts saved by earlier versions."""
    from .splice_priority_scope import no_priorities
    notices = {}
    for source in (goal, final):
        priority = source.get('splice_strategy_analysis_error') if isinstance(source, dict) else None
        if not isinstance(priority, dict) or priority.get('status') not in {'no_eligible_sites', 'invalid_priorities'}:
            continue
        raw = priority.get('message')
        if not isinstance(raw, str) or not raw.strip():
            continue
        text = raw.strip()
        if priority.get('error') == 'no_eligible_splice_priorities' and text == _OLD_NO_PRIORITIES:
            text = no_priorities([])['message']
        elif priority.get('error') in ('indistinguishable_product_references', 'no_eligible_splice_priorities'):
            text = text.replace('No site was ranked.', 'No site was ranked during planning.')
        else:
            notices[raw.strip()] = text
            continue
        notices[raw.strip()] = text + _later_ranking(goal, final)
    return notices


def routing_conflicts(goal, final, *, notices=None):
    """Show the same job-specific notices for a skipped plan and a partly usable one."""
    if notices is None:
        notices = planning_notices(goal, final)
    messages = list(dict.fromkeys(notices.values()))
    for source in (goal, final):
        if not isinstance(source, dict):
            continue
        routing = source.get('strategy_routing_skipped') or source.get('strategy_routing_plan')
        notes = routing.get('preservation_conflicts') if isinstance(routing, dict) else None
        if isinstance(notes, list):
            for message in notes:
                if isinstance(message, str) and message.strip() and message.strip() not in messages:
                    messages.append(message.strip())
    return messages


def required_routing_safeguards(safeguards, protected_labels, *, default_tolerance=DEFAULT_GUARD_TOLERANCE):
    """Complete both directions of explicit preservation without shrinking caps."""
    result = deepcopy(safeguards)
    for label in sorted(protected_labels):
        guard = next((g for g in result if g.get('label') == label), None)
        if guard is None:
            guard = {'label':label, 'max_abs_delta':default_tolerance}
            result.append(guard)
        elif guard.get('max_abs_delta') is None:
            for key in ('max_increase','max_decrease'):
                if guard.get(key) is None:
                    guard[key] = default_tolerance
        guard.update(required=True, note='Explicit transcript preservation; recorded perturbation cap is a computational screening default, not proven cellular neutrality.')
    return result


def include_preserved_exon_boundaries(goal, sites, *, window_bp):
    """Measure alternative boundaries of preserved exons in the targeted feature.

    A target's ordinal does not identify its counterpart in another isoform.
    Intersect the physical exon spans instead. Monitoring sites never enter the
    design/tiling plan and never become requests to change preserved abundance.
    """
    result = deepcopy(sites)
    protected = protected_junctions(goal)
    if not sites or not protected:
        return result
    catalog = {**(goal.get('all_transcripts_full') or {}), **(goal.get('isoform_transcripts') or {})}
    def chromosome(value):
        return str(value or '').removeprefix('chr')
    def strand(value):
        return '-' if str(value) in {'-', '-1'} else '+'
    spans, existing = [], set()
    for site in sites:
        acceptor, donor = site.get('acceptor') or {}, site.get('donor') or {}
        a, d = acceptor.get('position'), donor.get('position')
        if not isinstance(a, int) or not isinstance(d, int):
            continue
        chrom, sign = chromosome(acceptor.get('chrom')), strand(acceptor.get('strand'))
        if (chrom, sign) != (chromosome(donor.get('chrom')), strand(donor.get('strand'))):
            continue
        spans.append((chrom, sign, min(a, d), max(a, d)))
        kind = site.get('site_kind')
        if kind in {'acceptor', 'donor'}:
            existing.add((chrom, sign, kind, site[kind]['position']))
    for label, references in protected.items():
        for ref in references:
            chrom, sign = chromosome(ref['chrom']), strand(ref['strand'])
            key = (chrom, sign, ref['site'], ref['position'])
            if key in existing:
                continue
            entry = catalog[ref['isoform_label']]
            exon = next((e for e in entry.get('exons_tx') or [] if e.get('index') == ref['exon_index']), None)
            if not exon or not any(c == chrom and s == sign and exon['start'] <= hi and exon['end'] >= lo
                                   for c, s, lo, hi in spans):
                continue
            acceptor, donor = (exon['end'], exon['start']) if sign == '-' else (exon['start'], exon['end'])
            def window(position):
                return {'chrom': ref['chrom'], 'strand': sign, 'position': position,
                    'start': max(1, position-window_bp), 'end': position+window_bp, 'window_bp': window_bp}
            result.append({'label': label, 'display_label': label, 'canonical_label': label,
                'site_kind': ref['site'], 'exon_index': ref['exon_index'],
                'isoform_label': ref['isoform_label'], 'present_in': sorted({r['isoform_label'] for r in references}),
                'delta_direction': 'context', 'window_bp': window_bp,
                'monitoring_purpose': 'preservation', 'acceptor': window(acceptor), 'donor': window(donor),
                'preservation_reference_evidence': deepcopy(references)})
            existing.add(key)
    return result


def protected_junctions(goal):
    from .preservation_context import preservation_reference_context
    if not isinstance(goal, dict):
        return {}
    targets = [target for container in [goal, *(goal.get('design_programs') or [])] if isinstance(container, dict)
               for target in container.get('preservation_targets') or []
               if isinstance(target, dict) and target.get('action') == 'preserve']
    if not targets:
        return {}
    catalog = {**(goal.get('all_transcripts_full') or {}), **(goal.get('isoform_transcripts') or {})}
    references = preservation_reference_context({**goal, 'preservation_targets':targets}, catalog)
    result = {}
    for label, entry in catalog.items():
        metadata = entry.get('metadata') or {}
        matches = [reference['requested_target'] for reference in references
                   if reference['resolution_status'] == 'resolved' and label in reference['resolved_labels']]
        if not matches:
            continue
        strand = str(entry.get('strand') or metadata.get('strand'))
        if strand not in {'+', '-', '1', '-1'}:
            continue
        exons = sorted(entry.get('exons_tx') or [], key=lambda x:int(x.get('index') or 0))
        for index, exon in enumerate(exons):
            # Transcript-terminal boundaries are not splice junctions.
            sites = [('acceptor', exon.get('start') if strand in {'+', '1'} else exon.get('end'))] if index else []
            if index < len(exons)-1:
                sites.append(('donor', exon.get('end') if strand in {'+', '1'} else exon.get('start')))
            for site, position in sites:
                if not isinstance(position, int) or isinstance(position, bool):
                    continue
                key = f'{site}@{position}'
                result.setdefault(key, []).append({'isoform_label':label,'transcript_id':entry.get('transcript_id'),
                    'chrom':entry.get('chrom') or metadata.get('seq_region_name'), 'strand':strand,
                    'exon_index':exon.get('index'), 'site':site, 'position':position, 'preservation_targets':matches})
    return result
