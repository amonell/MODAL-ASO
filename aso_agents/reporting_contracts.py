"""Explicit sequence roles and count units for generated-candidate reports.

These helpers never alter scientific measurements or manufacture a molecule from
an ambiguous source string. Legacy sequence fields retain their original bases.
"""
import re
from typing import Any, Dict


LOCATION_COUNT_RULE = (
    "A genomic locus is a location. One location can have several gene labels or none. "
    "The same gene can appear at several locations."
)


WEIGHTED_SCORE_RULE = (
    "Off_target_weighted_risk_score combines match counts. Off_target_expression_weighted_risk "
    "and its shorter name expression_weighted_risk summarize RNA expression for matching sequences. "
    "Keep the two scores separate even when the numbers agree. A match score cannot supply a missing "
    "expression value. Neither score measures harm."
)


RESTRICTED_ANSWER_FORMAT = (
    "Use the reader's requested language. For brief or plain-language answers, lead with the "
    "direct answer. Aim for 12 to 18 words per sentence in languages with spaces. Use fewer "
    "when possible. Keep one useful point per sentence. Prefer the requested distinction and "
    "the next check over a list of hypothetical causes. Do not restate the conclusion. "
    "Keep essential qualifications. Respect any explicit word or sentence limits. "
    "Use only measurement units supplied in the input or established by the calculation. "
    "Leave unlabeled quantities without a unit. Never assume points or percentages. "
    "When the reader asks for only a list, value, fraction or table, that format takes precedence "
    "over default prose and explanations. Return only the requested items in the specified order. "
    "Keep supporting inputs, arithmetic, nonmatching items and methods out of the visible answer "
    "unless requested or essential to avoid a misleading result. Preserve literal labels and leading zeros. "
    "Corrections to the data do not cancel the original format instructions.\n"
)


MISSING_RESULT_RULE = (
    "A blank or null field leaves the value unknown. A blank alone says nothing about whether "
    "the check ran. A status of skipped or not evaluated means that check was not performed. "
    "A check can finish and its result can still "
    "be missing from the report. Use the status and reason for that same check to determine whether "
    "it ran, failed or was skipped. If the record gives no cause, leave the cause open."
)


def report_field_definitions() -> Dict[str, str]:
    """Installed field meanings for the answer agent and the public output guide.

    Keep these independent of user input and of observations in a particular run.
    Return a fresh mapping so enriching one task cannot change a later answer.
    """
    return {
        "Missing and numeric values": (
            f"{MISSING_RESULT_RULE} A displayed zero can be a small value rounded for display. "
            "Check the unrounded value to tell whether it is exactly zero. For a measured field, a "
            "reported zero is a numeric result at the precision shown. The number alone cannot tell "
            "you whether the check finished. A skipped or unevaluated field remains unknown even if "
            "it displays a zero as a placeholder."
        ),
        "Off-target counts": (
            "A reported zero means the search recorded no qualifying hits in that category "
            "within the portion examined. The number alone leaves search completion unknown. "
            "Check off_target_search_status, off_target_count_status and off_target_mapping_capped. "
            "A partial or capped search can also report zero. Only a completed search covers "
            "the full stated scope. Check off_target_exact_count_unit before "
            f"comparing hits, loci or distinct genes. {LOCATION_COUNT_RULE}"
        ),
        "Weighted off-target scores": WEIGHTED_SCORE_RULE,
        "Search scope": (
            "The species and reference determine where the search looks. A genomic search misses spliced "
            "junctions. A transcript search covers its catalog. Off_target_mismatch_budget is the "
            "maximum number of mismatches allowed. When the maximum rises, exact matches still qualify "
            "and near matches can qualify too. In complete searches of the same reference with the "
            "same counting unit and all other settings fixed, the exact count stays the same. The total can stay the same too. "
            "It increases only when the wider search finds additional hits in the reported unit. "
            "A partial search or a reporting cap may leave out qualifying hits. "
            "A column for one mismatch counts only "
            "matches with exactly one difference. A total through one mismatch also includes exact "
            "matches. Check off_target_reference_coverage and the count unit. Counts alone cannot "
            "establish biological safety."
        ),
        "Sequence roles": (
            "Check sequence_role before interpreting a source string. target_binding_sequence "
            "describes the target site and synthesized_antisense_sequence describes the oligo, "
            "each written from 5′ to 3′. An unresolved role remains ambiguous."
        ),
        "Exon inclusion": (
            "PSI means percent spliced in. It describes the fraction of transcripts that include "
            "the exon among transcripts measured for that event. A change in percentage points "
            "is the difference between two percentages. A relative change uses the starting "
            "value as its denominator and is undefined when that value is zero."
        ),
        "Splice predictions": (
            "Read each predicted change with its transcript, site, prediction model and simulated "
            "perturbation. Deletion and masking can yield different estimates. A single site "
            "score cannot establish the measured change in exon inclusion."
        ),
        "Rank and evidence": (
            "Rank orders the evaluated alternatives within the reported comparison. Panel "
            "membership records selection. Neither establishes experimental activity. "
            "A prediction or an untested hypothesis still needs validation."
        ),
    }


def _plain_bases(value: Any) -> str:
    value = str(value or '').strip().upper().replace('U', 'T')
    return value if value and re.fullmatch('[ACGTN]+', value) else ''


def generated_sequence_fields(row: Dict[str, Any]) -> Dict[str, str]:
    annotations = row.get('source_annotations') or {}
    sequence = _plain_bases(row.get('Sequence') or row.get('sequence') or row.get('seq'))
    synthesis = _plain_bases(row.get('synthesized_antisense_sequence') or row.get('Synthesis') or row.get('chemistry_synthesis') or annotations.get('chemistry_synthesis') or annotations.get('Synthesis'))
    result = {'sequence_role': 'unverified_source_sequence', 'sequence_direction': "5prime_to_3prime"}
    if not sequence or not synthesis:
        return result
    complement = synthesis.translate(str.maketrans('ACGTN', 'TGCAN'))[::-1]
    if sequence == complement:
        result.update(sequence_role='transcript_oriented_target_binding_site', target_binding_sequence=sequence, synthesized_antisense_sequence=synthesis)
    elif sequence == synthesis:
        result.update(sequence_role='synthesized_antisense_oligo', target_binding_sequence=complement, synthesized_antisense_sequence=synthesis)
    else:
        result['sequence_role'] = 'inconsistent_with_synthesis'
    return result


def sequence_notes(row: Dict[str, Any]):
    fields = generated_sequence_fields(row)
    raw = row.get('Sequence') or row.get('sequence') or ''
    notes = [f"Source sequence ({fields['sequence_role']}, 5' to 3'): {raw}"]
    if fields.get('synthesized_antisense_sequence'):
        notes.append(f"Synthesized antisense ASO (5' to 3'): {fields['synthesized_antisense_sequence']}")
        notes.append(f"Transcript-oriented target binding site (5' to 3'): {fields['target_binding_sequence']}")
    return notes


def exact_count_unit(row: Dict[str, Any]) -> str:
    explicit = row.get('off_target_exact_count_unit')
    if explicit:
        return str(explicit)
    if 'Off_target_0mm_loci' in row or 'off_target_0mm_loci' in row:
        return 'loci'
    return 'source_defined_hits; do_not_interpret_as_distinct_genes'


def exact_gene_count(row: Dict[str, Any]):
    """Read or derive a distinct-gene count, keeping unknown searches unknown."""
    if str(row.get('off_target_count_status') or '').lower() in {'incomplete','unavailable','not_run','failed'}:
        return None
    for key in ('off_target_gene_count','Times_mapped_off_target_genes','times_mapped_off_target_genes','worst_species_off_target_gene_count'):
        value = row.get(key)
        if value is not None and value != '' and not isinstance(value, bool):
            try:
                return int(value)
            except (ValueError, TypeError):
                pass
    genes = row.get('Off_target_0mm_genes')
    if genes is None and isinstance(row.get('Off_target_genes_by_mismatch'),dict):
        genes = row['Off_target_genes_by_mismatch'].get('0mm')
    # An explicit mismatch-bin list is a measurement; no list is not zero.
    if isinstance(genes, list):
        return len({str(gene) for gene in genes if gene not in (None,'')})
    if row.get('off_target_exact_count_unit') == 'genes':
        value = row.get('Off_target_exact_count', row.get('off_target_exact_count'))
        try:
            return int(value) if value is not None else None
        except (ValueError, TypeError):
            pass
    return None


ISOFORM_SCORE_DEFINITION = ('isoform_uniqueness_score depends on its class: gene_wide is the fraction of the loaded catalog containing the site; '
    'without a beneficial set, a target-specific class is target matches / all matching isoforms; with a beneficial set it is target matches / (target matches + other matches + 4 * beneficial matches), using the saved role classifications. '
    'For a typed transcript group, target matches count every structurally resolved member, not just the numbering reference. '
    'Unclassified matches remain explicit and enter the denominator conservatively (weight 4 when they might be beneficial); this is a selectivity lower bound. '
    'target_group_coverage_fraction separately reports matched resolved target members / resolved target members in the sequence-backed catalog. '
    'Unresolved group identity makes selectivity unavailable. It is not pan-isoform coverage unless class=gene_wide. isoform_coverage_fraction separately reports matching isoforms / catalog size. '
    'Same-gene sharing supports broad knockdown but limits isoform-selective knockdown; neither metric measures experimental efficacy.')
