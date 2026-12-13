"""Check a reference-only exon ordinal without changing the target transcript."""

from .evaluation_feature_identity import resolve_evaluation_target_identities, transcript_identifier
from .explicit_target_identity import chromosome, strand_symbol


def verified_reference_exon(target, catalog):
    """Return a unique catalog label and its checked geometry, or no match.

    Only a complete, unmodified annotation can verify an explicit ordinal.
    Never infer the ordinal from the nearest exon or an overlapping interval.
    """
    reference = target.get("reference_transcript_id")
    index = target.get("reference_exon_index")
    if (target.get("objective_type") != "identity_anchor"
            or not isinstance(reference, str) or not reference or "::" in reference
            or type(index) is not int or index < 1 or not isinstance(catalog, dict)
            or target.get("desired_delta") or target.get("synthetic_exon_created")
            or target.get("transcript_id") or target.get("requested_exon_label") is not None
            or target.get("exon_numbering_transcript_id")
            or target.get("exon_numbering_reference_transcript_id")):
        return None
    matches = []
    for label, entry in catalog.items():
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata") or {}
        if (entry.get("explicit_target_modified") or metadata.get("explicit_target_modified")
                or "::" in str(label) or transcript_identifier(entry) != reference):
            continue
        matches.append((label, entry))
    if len(matches) != 1:
        return None
    label, entry = matches[0]
    if any(target.get(key) not in (None, "", label)
           for key in ("isoform_label", "base_isoform_label", "original_isoform_label")):
        return None
    if target.get("exon_label") is not None and (
        type(target["exon_label"]) is not int or target["exon_label"] != index
    ):
        return None
    metadata = entry.get("metadata") or {}
    stem, dot, version = reference.rpartition(".")
    valid_ids = {reference}
    if dot and version.isdigit():
        valid_ids.add(stem)
        if metadata.get("version") is not None and str(metadata["version"]) != version:
            return None
    if any(value and value not in valid_ids for value in (
        entry.get("transcript_id"), entry.get("id"), metadata.get("id"), entry.get("versioned_id")
    )):
        return None
    strand = strand_symbol(target.get("strand"))
    chrom = chromosome(target.get("chrom"))
    if (not chrom or not strand or strand != strand_symbol(entry.get("strand"))
            or any(type(target.get(k)) is not int for k in ("start", "end"))
            or not 0 < target["start"] < target["end"]):
        return None
    same_span = [exon for exon in entry.get("exons_tx") or [] if isinstance(exon, dict)
                 and exon.get("start") == target["start"] and exon.get("end") == target["end"]]
    if len(same_span) != 1 or same_span[0].get("index") != index:
        return None
    exon = same_span[0]
    if (any(value is not None and chromosome(value) != chrom for value in (
            metadata.get("seq_region_name"), exon.get("seq_region_name"), exon.get("chrom")))
            or any(value is not None and strand_symbol(value) != strand for value in (
                metadata.get("strand"), exon.get("strand")))):
        return None
    request = {"exon_index": index, "reference_transcript_id": reference}
    resolved, = resolve_evaluation_target_identities([request], {label: entry}, None)
    identity = resolved["exon_identity_resolution"]
    if (identity["status"] != "explicit_transcript_ordinal"
            or chromosome(identity.get("chrom")) != chrom
            or any(identity.get(key) != target[key] for key in ("start", "end"))):
        return None
    return label, identity
