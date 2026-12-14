"""Keep every declared isoform outcome in the executable objective catalog."""
from copy import deepcopy

from .annotation_catalog import catalog_path


def _identities(record, goal):
    # A cohort/exon context is not one identified isoform. Its transcript ID
    # locates an event and can legitimately support opposing product outcomes.
    if record.get('objective_scope') in {'aggregate_class', 'default_exon_context'}:
        return set()
    aliases = {('identity', str(record.get(key)).strip().casefold()) for key in
            ('isoform_label', 'transcript_id')
            if record.get(key)}
    # Multiple products can share a catalog. Only their names and IDs distinguish them.
    if catalog_path(record, goal):
        return aliases
    # Filesystem paths are case-sensitive and are not transcript aliases.
    return aliases | {('artifact', str(record[key]).strip()) for key in
                      ('artifact_ref_path', 'snapgene_path') if record.get(key)}


def complete_isoform_outcomes(goal):
    """Reconcile typed outcomes without inferring direction from prose or filenames.

    A descriptive label on an explicitly typed isoform target is an unresolved
    isoform identity, not permission to drop that target. Its identity must
    still pass the ordinary transcript/artifact resolver before design.
    """
    objectives = deepcopy(goal.get('splice_isoform_objectives') or [])
    targets = deepcopy(goal.get('evaluation_targets') or [])
    changed = False
    gene = str(goal.get('gene_symbol') or '').casefold()
    for target in targets:
        if (not isinstance(target, dict) or target.get('target_type') not in {'isoform', 'transcript'}
                or target.get('objective_type') != 'primary_outcome'
                or target.get('desired_delta') not in {'increase', 'decrease'}):
            continue
        target_gene = str(target.get('gene_symbol') or '').casefold()
        if gene and target_gene and gene != target_gene:
            continue
        label = (target.get('isoform_label') or target.get('transcript_id')
                 or (target.get('reference_transcript_id') if target.get('target_type') == 'transcript' else None)
                 or target.get('label') or target.get('artifact_ref_path') or target.get('reference_transcript_id'))
        if not isinstance(label, str) or not label.strip():
            raise ValueError('declared_isoform_outcome_identity_missing')
        candidate = {'isoform_label': label.strip(),
                     'desired_abundance': target['desired_delta'],
                     'objective_scope': 'specific_isoform'}
        for key in ('transcript_id', 'artifact_ref_path'):
            if target.get(key):
                candidate[key] = target[key]
        if (not candidate.get('transcript_id') and target.get('reference_transcript_id')
                and target.get('target_type') == 'transcript'):
            candidate['transcript_id'] = target['reference_transcript_id']
        elif target.get('reference_transcript_id'):
            candidate['reference_accession'] = target['reference_transcript_id']
        if candidate.get('transcript_id') or candidate.get('artifact_ref_path'):
            candidate['objective_scope'] = 'specific_transcript'
        matches = [item for item in objectives if isinstance(item, dict)
                   and _identities(item, goal) & _identities(candidate, goal)]
        if not target.get('isoform_label'):
            target['isoform_label'] = ((matches[0].get('isoform_label') if len(matches) == 1 else None)
                                      or candidate['isoform_label'])
            changed = True
        if matches:
            for item in matches:
                if item.get('desired_abundance') != candidate['desired_abundance']:
                    raise ValueError('declared_isoform_outcome_direction_conflict: ' + label)
                for key in ('transcript_id', 'artifact_ref_path', 'reference_accession'):
                    if not candidate.get(key):
                        continue
                    if item.get(key) and item[key] != candidate[key]:
                        raise ValueError('declared_isoform_outcome_reference_conflict: ' + label)
                    if not item.get(key):
                        item[key] = candidate[key]
                        changed = True
            continue
        objectives.append(candidate)
        changed = True
    if changed:
        goal['splice_isoform_objectives'] = objectives
        goal['evaluation_targets'] = targets
    return changed
