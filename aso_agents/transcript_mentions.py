"""Distinguish a transcript in variant notation from a separate reference choice."""
import re

_ACCESSION = r"\b(?:ENS[A-Z]*T\d+|(?:N[MR]|X[MR])_\d+)(?:\.\d+)?\b"
_MENTION = re.compile(_ACCESSION, re.I)
# This recognizes only the role of an accession. Coordinate parsing and
# verification remain the responsibility of the variant resolver.
_COORDINATE = re.compile(
    rf"(?P<accession>{_ACCESSION})(?:\s*\([\w.\-]+\))?\s*:\s*[cnr]\.\s*(?=[0-9*+?=(\[\-])", re.I
)


def without_coordinate_prefixes(text):
    return _COORDINATE.sub(" ", str(text or ""))


def annotation_reference(notation):
    match = _COORDINATE.match(str(notation or "").strip())
    return match["accession"] if match else ""


def gene_labeled_coordinate(goal, variant):
    """Separate a supplied gene label from one transcript-qualified coordinate.

    Keep the original notation intact. Never choose a transcript by gene or use
    a separate design lock as evidence for the coordinate reference.
    """
    prefix, separator, expression = str(variant.get("notation") or "").strip().partition(":")
    fields = prefix.split()
    expression = expression.strip()
    if (not separator or len(fields) != 2 or not _MENTION.fullmatch(fields[1])
            or ":" in expression or len(expression.split()) != 1):
        return None
    symbol, reference = fields
    query = f"{reference}:{expression}"
    if not annotation_reference(query):
        return None
    symbols = {str(row["gene_symbol"]).strip().casefold() for row in (goal, variant)
               if row.get("gene_symbol")}
    if symbols != {symbol.casefold()}:
        return "", {"status": "unresolved", "reason": "patient_variant_gene_label_unconfirmed"}
    supplied = [str(variant[key]).strip() for key in ("reference_accession", "transcript_id")
                if variant.get(key)]
    if not unique_reference([reference, *supplied]):
        return "", {"status": "unresolved", "reason": "patient_variant_transcript_mapping_unresolved"}
    return query, {"status": "resolved", "method": "separate_gene_label", "reference": reference}


def user_reference_mentioned(accession, text):
    """A bare user ID can resolve to a version. A different explicit version cannot."""
    candidate = accession.casefold()
    if not _MENTION.fullmatch(candidate):
        return candidate in str(text or "").casefold()
    base, _, version = candidate.partition(".")
    for item in _MENTION.finditer(without_coordinate_prefixes(text)):
        key, _, requested = item.group().casefold().partition(".")
        if key == base and (not requested or not version or version == requested):
            return True
    return False


def clear_coordinate_product_ids(goal, request):
    """Keep an annotation prefix out of a named product's transcript lookup.

    A product may be named without a transcript. A coordinate copied into
    that objective would short-circuit matching even without a global lock.
    Process only the model's named-product fields at intake. Concrete
    transcripts, structural references and previously confirmed choices
    have independent meanings.
    """
    objectives = goal.get("splice_isoform_objectives")
    if not isinstance(objectives, list) or not objectives:
        return
    text = str(request or "")
    coordinate_ids = " ".join(match["accession"] for match in _COORDINATE.finditer(text))
    if not coordinate_ids:
        return
    lock = goal.get("transcript_lock")
    if (
        isinstance(lock, dict)
        and lock.get("value")
        and lock.get("source")
        not in {
            "user_request",
            "explicit_request_text",
        }
    ):
        return
    confirmations = goal.get("isoform_transcript_confirmations")
    for objective in objectives:
        if not isinstance(objective, dict) or objective.get("objective_scope") != "specific_isoform":
            continue
        label = str(objective.get("isoform_label") or "").strip()
        if (
            not label
            or _MENTION.search(label)
            or any(
                objective.get(key) for key in ("junction_changes", "snapgene_path", "artifact_ref_path")
            )
        ):
            continue
        if isinstance(confirmations, list) and any(
            isinstance(choice, dict)
            and choice.get("isoform_label") == label
            and choice.get("transcript_id")
            for choice in confirmations
        ):
            continue
        for key in (
            "transcript_id",
            "ensembl_transcript_id",
            "target_transcript_id",
            "reference_accession",
            "transcript",
        ):
            value = str(objective.get(key) or "").strip()
            if (
                _MENTION.fullmatch(value)
                and user_reference_mentioned(value, coordinate_ids)
                and not user_reference_mentioned(value, text)
            ):
                objective.pop(key)


def unique_reference(accessions):
    """Never break a tie between explicitly different versions by their order in prose."""
    bases = {ref.partition(".")[0].casefold() for ref in accessions}
    versions = {ref.casefold() for ref in accessions if "." in ref}
    if len(bases) != 1 or len(versions) > 1:
        return None
    return next((ref for ref in accessions if "." in ref), accessions[0])


def matches_refseq_record(requested, record):
    """A present base identifier alone cannot attest a particular release."""
    base, _, version = requested.upper().partition(".")
    matching = []
    for field in ("display_id", "primary_id"):
        key, _, suffix = str(record.get(field) or "").strip().upper().partition(".")
        if key == base:
            matching.append(suffix)
    if not matching:
        return False
    versions = {v for v in [*matching, str(record.get("version") or "").strip()] if v}
    return not version or versions == {version}


def consequence_for_coordinate(reference, evidence):
    """Match an Ensembl coordinate to a returned consequence, recording the actual source ID."""
    base, _, version = reference.upper().partition(".")
    matched = evidence.get(base)
    if not matched:
        return {}
    reported = matched["transcript_id"]
    release = reported.partition(".")[2]
    if version and release and version != release:
        return {}
    return {
        "transcript_id": base,
        "requested_accession": reference,
        "returned_accession": reported,
        "method": "variant_coordinate_transcript",
        "version_verified": bool(version and release == version),
    }
