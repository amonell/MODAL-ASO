"""Resolve protected references without turning preservation into upregulation."""
from copy import deepcopy


def product_goals(objectives, current, selected, pending):
    """Give a local transcript lookup the other requested outcomes, without assigning names by order."""
    actions = {}
    for item in objectives:
        if not isinstance(item, dict) or item.get('objective_scope') not in (
            'specific_transcript', 'specific_isoform'
        ):
            continue
        name = item.get('isoform_label')
        if not isinstance(name, str) or not name.strip():
            continue
        preserve = item.get('resolution_purpose') == 'preservation_reference'
        action = 'preserve' if preserve else item.get('desired_abundance')
        if action not in ('decrease', 'increase', 'preserve'):
            continue
        name = name.strip()
        if name in actions and actions[name] != action:
            return []
        actions[name] = action
    if current not in actions or len(set(actions.values())) < 2:
        return []
    proposals = {item['isoform_label']: item.get('suggested_transcript_id') for item in pending}
    comparisons = []
    for label, action in sorted(actions.items()):
        row = {'isoform_label': label, 'action': action}
        record = selected.get(label) or {}
        assigned = record.get('versioned_id') or record.get('transcript_id')
        if assigned:
            row['assigned_transcript'] = assigned
        elif proposals.get(label):
            row['proposed_transcript'] = proposals[label]
        comparisons.append(row)
    return comparisons


def shared_accession_labels(comparisons, current, identifier):
    """Flag a shared base ID without equating versions or requiring separate IDs."""
    def base(value):
        return str(value or '').strip().partition('.')[0].upper()

    accession = base(identifier)
    action = next((r['action'] for r in comparisons if r['isoform_label'] == current), None)
    if not action or not accession:
        return []
    return [
        row['isoform_label'] for row in comparisons
        if row['action'] != action
        and base(row.get('assigned_transcript') or row.get('proposed_transcript')) == accession
    ]


def preservation_resolution_objectives(goal):
    objectives = []
    gene = str(goal.get('gene_symbol') or '').casefold()
    seen = set()
    for target in goal.get('preservation_targets') or []:
        if not isinstance(target, dict) or target.get('action') != 'preserve':
            continue
        target_gene = str(target.get('gene_symbol') or '').casefold()
        if gene and target_gene and gene != target_gene:
            continue  # Another gene must not resolve against this gene's catalog.
        kind = target.get('preservation_target_type')
        if kind not in {'transcript', 'isoform'}:
            continue
        label = str(target.get('isoform_label') or target.get('transcript_id') or '').strip()
        if not label or label in seen:
            continue
        seen.add(label)
        item = {'isoform_label': label, 'objective_scope': 'specific_transcript' if kind == 'transcript' else 'specific_isoform',
                'role': 'beneficial', 'resolution_purpose': 'preservation_reference'}
        if target.get('transcript_id'):
            item['transcript_id'] = target['transcript_id']
        objectives.append(item)
    return objectives


def preservation_reference_context(goal, catalog):
    """Match only attested catalog aliases, preserving unresolved/version conflicts."""
    from .gapmer_selectivity import resolve_catalog_label
    references = []
    gene = str(goal.get('gene_symbol') or '').casefold()
    for target in goal.get('preservation_targets') or []:
        if not isinstance(target, dict):
            continue
        identities = [str(target[k]).casefold() for k in ('isoform_label', 'transcript_id') if target.get(k)]
        matches = []
        target_gene = str(target.get('gene_symbol') or '').casefold()
        same_gene = not (gene and target_gene and gene != target_gene)
        resolved = [resolve_catalog_label(identity, catalog, catalog) for identity in identities] if same_gene else []
        if resolved and None not in resolved and len(set(resolved)) == 1:
            matches = [resolved[0]]
        references.append({'requested_target': deepcopy(target), 'resolved_labels': matches,
                           'resolution_status': 'resolved' if len(matches) == 1 else 'unresolved',
                           'interpretation': 'Preservation is a constraint, not a request to increase abundance. Shared sequence/site geometry requires a comparative mechanism assessment; it does not prove activity or harm.'})
    return references


def preserved_catalog_labels(goal, catalog):
    return {label for ref in preservation_reference_context(goal, catalog)
            if ref['resolution_status'] == 'resolved' for label in ref['resolved_labels']}
