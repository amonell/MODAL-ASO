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
