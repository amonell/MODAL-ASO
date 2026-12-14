"""Pause consequential exon requests until their physical identity is known.

Uses typed goals and reference geometry. No request-text interpretation and no
implicit conversion of a biological exon name to transcript order.
"""
from copy import deepcopy

from .curated_exon_nomenclature import reference_context, reference_fingerprint


def _assembly(value):
    value = str(value or '').casefold().split('.p', 1)[0]
    return {'hg38': 'grch38', 'hg19': 'grch37', 'mm10': 'grcm38', 'mm39': 'grcm39'}.get(value, value)


def coordinate_exon(physical, entry):
    """Match a complete user-supplied exon in the selected reference space."""
    context = reference_context(entry)
    assembly = context['assembly']
    if not assembly and context['modified']:
        assembly = ((entry.get('metadata') or {}).get('base_reference_snapshot') or {}).get('assembly_name')
    if (str(physical.get('chrom') or '').removeprefix('chr') != str(context['chrom'] or '').removeprefix('chr')
            or physical.get('strand') not in (None, '.', context['strand'])
            or (physical.get('assembly') and _assembly(physical['assembly']) != _assembly(assembly))):
        return None
    if any(type(physical.get(key)) is not int for key in ('start', 'end')):
        return None
    matches = [exon for exon in entry.get('exons_tx') or []
               if (exon.get('start'), exon.get('end')) == (physical['start'], physical['end'])]
    return matches[0] if len(matches) == 1 else None


def _identity_key(item):
    return (item.get('reference_transcript_id') or item.get('requested_reference'),
            str(item['requested_exon_label']) if item.get('requested_exon_label') is not None
            else ('annotation_order', item.get('explicit_exon_index')))


def share_explicit_identities(items):
    """Share an answer across repeated declarations of the same scoped feature."""
    explicit = [deepcopy(item) for item in items if item['status'] in {
        'explicit_transcript_ordinal', 'explicit_feature_coordinates'}]
    for item in items:
        reference, feature = _identity_key(item)
        matches = [other for other in explicit if _identity_key(other)[1] == feature
                   and (reference is None or reference == _identity_key(other)[0]
                        or reference in (other.get('identity_reference_aliases') or []))
                   and (not other.get('program_id') or not item.get('program_id')
                        or other['program_id'] == item['program_id'])]
        coordinates = {(other['reference_transcript_id'], other['start'], other['end']) for other in matches}
        if len(coordinates) > 1:
            item.update(status='unresolved', biological_label_verified=False,
                        conflicting_locations=True, reason='The definitions identify different physical exons.')
            for key in ('start', 'end', 'resolved_transcript_ordinal'):
                item.pop(key, None)
        elif matches:
            other = matches[0]
            alternatives = item.get('numbering_alternatives') or []
            if alternatives:
                confirmed = [answer for answer in matches if
                             (answer.get('explicit_exon_coordinates') or not answer.get('numbering_evidence_quote'))
                             and (item.get('numbering_source_unavailable') or
                                  any((a['start'], a['end']) == (answer['start'], answer['end']) for a in alternatives))]
                if not confirmed:
                    continue
                other = confirmed[0]
                item.pop('identity_conflict', None)
            elif (item.get('identity_conflict') or item.get('explicit_exon_index') is not None
                  or item.get('explicit_exon_coordinates') is not None):
                continue
            for key in ('status', 'biological_label_verified', 'resolved_transcript_ordinal',
                        'reference_transcript_id', 'chrom', 'strand', 'start', 'end', 'coordinate_system'):
                item[key] = deepcopy(other[key])
            item['identity_answer_path'] = other['request_path']
            item.pop('reason', None)


class ExonIdentityClarification(ValueError):
    def __init__(self, goal, unresolved):
        self.features = deepcopy(unresolved)
        self.reason = 'Please confirm the exon location before continuing.'
        conflicts = {_identity_key(item) for item in unresolved if item.get('conflicting_locations')}
        outages = {_identity_key(item) for item in unresolved if item.get('numbering_source_unavailable')}
        context = []
        if conflicts:
            context.append('MODAL-ASO found conflicting locations for the same exon name.')
        if outages - conflicts:
            context.append('The public exon naming record was unavailable.')
        self.context = ' '.join(context) or 'MODAL-ASO could not match the exon name to a unique location on the reference.'
        self.questions = []
        seen = set()
        gene = goal.get('gene_symbol') or goal.get('gene_id') or 'the target gene'
        for item in sorted(unresolved, key=lambda feature: not feature.get('numbering_alternatives')):
            key = _identity_key(item)
            if key in seen:
                continue
            seen.add(key)
            label = item.get('requested_exon_label')
            reference = item.get('reference_transcript_id') or item.get('requested_reference')
            feature = f'exon {label}' if label is not None else f'transcript-order exon {item.get("explicit_exon_index")}'
            location = f' on {reference}' if reference else ''
            choices = item.get('numbering_alternatives') or []
            spans = [f"{item['chrom']}:{c['start']}–{c['end']} (ordinal {c['ordinal']})" for c in choices]
            if item.get('numbering_source_unavailable') and spans:
                self.questions.append(f"The public exon-naming source for {gene}{location} was unavailable. "
                                      f"Do you mean {feature} counted from the 5′ end at {spans[0]} "
                                      f"({item['assembly']}, 1-based inclusive), or a different physical exon? "
                                      f"Reply with “ordinal {choices[0]['ordinal']}” to confirm, or specify the ordinal "
                                      "or full span of the other exon.")
                continue
            if len(choices) == 2:
                self.questions.append(f'Which location do you intend for {feature} in {gene}{location} '
                                      f"({item['assembly']}, 1-based inclusive): the exon counted from the 5′ end, "
                                      f"{spans[0]}, or the exon with that curated biological name, {spans[1]}? "
                                      "Reply with the intended ordinal or complete interval.")
                continue
            if key in conflicts:
                explanation = f'MODAL-ASO assigned more than one location to {feature} in {gene}{location}.'
            elif key in outages:
                explanation = f'The public naming record for {feature} in {gene}{location} was unavailable.'
            else:
                explanation = f'MODAL-ASO could not confirm the location of {feature} in {gene}{location}.'
            self.questions.append(
                f'{explanation} Which exon do you intend? Give its number counted from the 5′ end '
                'of a specified transcript, or its complete genomic coordinates and genome assembly.')
        super().__init__('exon_identity_clarification_required: ' + self.reason)


def pending_ordinal_choice(error):
    """Record only the locations actually presented in a single numbered question."""
    if len(error.questions) != 1:
        return None
    rows = [item for item in error.features if item.get("numbering_alternatives")]
    if not rows:
        return None
    first = rows[0]
    if any(_identity_key(item) != _identity_key(first) or
           item["numbering_alternatives"] != first["numbering_alternatives"] for item in rows):
        return None
    return {"question": error.questions[0], "label": first["requested_exon_label"],
            "reference": first.get("reference_transcript_id"),
            "choices": deepcopy(first["numbering_alternatives"])}


def confirmed_ordinal_only(goal, prompt, history, request):
    """Allow resolution to reuse a reviewed goal for an exact external choice.

    Additional instructions, a changed reference or an unoffered position require
    full intake. The normal identity checks still run during resolution.
    """
    from .exon_nomenclature_context import selected_reference
    from .transcript_rules import numbering_instruction

    if not prompt or not history:
        return False
    current = history[-1]
    answer = str(current.get("answer") or "").strip()
    if (current.get("answer_source") != "external_user" or current.get("request_effect") != "augment"
            or current.get("question") != prompt["question"] or not answer):
        return False
    receipt = goal.get("transcript_rule_resolution") or {}
    original = receipt.get("numbering_instruction") or {}
    selected = receipt.get("selected_transcript_id")
    lock = goal.get("transcript_lock") or {}
    reference = prompt.get("reference")
    if (receipt.get("status") != "resolved" or not isinstance(receipt.get("rule"), str)
            or not selected or selected != goal.get("transcript_id")
            or lock.get("kind") != "explicit_id" or lock.get("value") != selected
            or not reference or original.get("transcript") != reference
            or (receipt.get("annotation") or {}).get("versioned_id") != reference
            or [str(x) for x in original.get("exons", [])] != [str(prompt["label"])]):
        return False
    text = "\n".join([request] + [item["answer"] for item in history
                      if item.get("answer_source") == "external_user" and isinstance(item.get("answer"), str)])
    instruction = numbering_instruction(receipt["rule"], text, reference) or {}
    confirmation = instruction.get("ordinal_confirmation") or {}
    if (instruction.get("quote") != original.get("quote") or confirmation.get("quote") != answer.removesuffix(".").strip()
            or instruction.get("exons") != original.get("exons")):
        return False
    _, entry = selected_reference(goal.get("isoform_transcripts") or {}, reference)
    if entry is None or reference_context(entry)["transcript_id"] != reference:
        return False
    ordinal = confirmation.get("ordinal")
    matches = [exon for exon in entry.get("exons_tx") or [] if exon.get("index") == ordinal]
    return len(matches) == 1 and any(choice.get("ordinal") == ordinal and
        all(choice.get(key) is not None and choice[key] == matches[0].get(key) for key in ("start", "end"))
        for choice in prompt["choices"])


def require_resolved_exon_identities(goal):
    """Gate design and review, preserving offline browsing of any exon chain."""
    from .exon_nomenclature_context import resolved_exon_requests, selected_reference
    items = resolved_exon_requests(goal)
    by_identity = {}
    for item in items:
        if item['status'] != 'unresolved':
            by_identity.setdefault(_identity_key(item), set()).add((item['start'], item['end']))
    for item in items:
        if len(by_identity.get(_identity_key(item), set())) > 1:
            item.update(status='unresolved', conflicting_locations=True,
                        reason='The same named exon has conflicting physical definitions.')
    unresolved = [item for item in items if item['status'] == 'unresolved']
    if unresolved:
        raise ExonIdentityClarification(goal, unresolved)
    # Store execution identities separately from public biological nomenclature.
    # Consumers that only receive a reference can use an explicitly answered
    # location without changing the user's original requested name.
    catalog = goal.get('isoform_transcripts') or {}
    for entry in catalog.values():
        if isinstance(entry, dict):
            entry.setdefault('metadata', {}).pop('execution_exon_identities', None)
    for item in items:
        _, entry = selected_reference(catalog, item.get('reference_transcript_id'))
        if entry is None:
            continue
        context = reference_context(entry)
        saved = {**deepcopy(item), 'reference_fingerprint': reference_fingerprint(
            context['transcript_id'], entry.get('exons_tx') or [], context)}
        entry.setdefault('metadata', {}).setdefault('execution_exon_identities', []).append(saved)


def execution_exon_identity(entry, label):
    """Read one unambiguous, still-current execution identity from a reference."""
    context = reference_context(entry)
    fingerprint = reference_fingerprint(context['transcript_id'], entry.get('exons_tx') or [], context)
    matches = [item for item in (entry.get('metadata') or {}).get('execution_exon_identities') or []
               if str(item.get('requested_exon_label')) == str(label)
               and item.get('reference_fingerprint') == fingerprint and item.get('status') != 'unresolved']
    return matches[0] if len({item.get('resolved_transcript_ordinal') for item in matches}) == 1 else None
