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
    if any(value and str(value) not in valid_ids for value in (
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


def _same_exon(record, target):
    return (isinstance(record, dict) and chromosome(record.get("chrom")) == chromosome(target.get("chrom"))
            and record.get("start") == target.get("start") and record.get("end") == target.get("end")
            and strand_symbol(record.get("strand")) == strand_symbol(target.get("strand")))


def _declared_program_exon(goal, program, abundance_directions):
    """Keep the product objective distinct from the ordinal that identifies it."""
    reference = program.get("transcript_id")
    kind = program.get("site_kind")
    index = program.get("exon_index")
    direction = program.get("desired_delta")
    if (kind not in ("acceptor", "donor") or program.get("target_type") != f"splice_{kind}"
            or not isinstance(reference, str) or not reference.rpartition(".")[2].isdigit()
            or "." not in reference or type(index) is not int or index <= 0
            or direction not in ("increase", "decrease") or abundance_directions != {direction}
            or program.get("reference_transcript_id") not in (None, reference)
            or program.get("exon_label") is not None or program.get("exon_labels")):
        return None

    # Explicit numbering and coordinates must trace to a single original
    # identity record. Neither a nearby site nor a manufactured model counts.
    anchors = [t for t in goal.get("evaluation_targets") or [] if isinstance(t, dict)
               and t.get("reference_transcript_id") == reference and t.get("exon_index") == index]
    if len(anchors) != 1:
        return None
    anchor, = anchors
    if (anchor.get("target_type") != "exon" or anchor.get("objective_type") != "identity_anchor"
            or type(anchor.get("exon_index")) is not int
            or anchor.get("desired_delta") or anchor.get("transcript_id") or anchor.get("isoform_label")
            or anchor.get("exon_label") is not None or anchor.get("exon_numbering_transcript_id")
            or anchor.get("exon_numbering_reference_transcript_id")
            or anchor.get("coordinate_system") not in (None, "1based_inclusive")):
        return None
    targets = [t for t in goal.get("explicit_splice_targets") or [] if _same_exon(t, anchor)]
    if len(targets) != 1:
        return None
    target, = targets
    if (target.get("source") != "evaluation_targets" or target.get("reference_exon_index") != index
            or target.get("reference_transcript_id") != reference
            or target.get("synthetic_exon_created") is not False):
        return None
    catalog = goal.get("isoform_transcripts")
    match = verified_reference_exon(target, catalog)
    if not match:
        return None
    label, identity = match
    if (not identity["splice_boundaries"].get(kind) or target.get("isoform_label") != label
            or target.get("base_isoform_label") != label or target.get("exon_label") != index
            or program.get("isoform_label") not in (None, "", label)):
        return None
    # An alias may be shared across versions. Match the objective itself
    # to this transcript instead of relying solely on the expanded aliases.
    outcomes = [obj for obj in goal.get("splice_isoform_objectives") or []
                if isinstance(obj, dict) and obj.get("objective_scope") == "specific_transcript"
                and (obj.get("transcript_id") == reference or obj.get("isoform_label") == label)]
    if not outcomes or any(
        obj.get("transcript_id") != reference or obj.get("isoform_label") not in (None, "", label)
        or obj.get("desired_abundance") != direction for obj in outcomes
    ):
        return None
    return label, identity


def verified_program_reference_site(goal, program, entries, abundance_directions):
    """Join a typed program to a checked location without inferring a direction.

    A request can identify an exon and independently specify an outcome for
    one transcript. A context row alone supplies neither a choice of boundary
    nor a direction. Require both from the program, with a matching product
    objective, and keep the original row unchanged.
    """
    from .preservation import protected_junctions
    from .splice_reference_scope import measurement_site_exon_membership

    match = _declared_program_exon(goal, program, abundance_directions)
    if not match:
        return None
    label, identity = match
    catalog = goal["isoform_transcripts"]
    reference, index = program["transcript_id"], program["exon_index"]
    kind, direction = program["site_kind"], program["desired_delta"]
    positive = identity["strand"] == "+"
    position = identity["start" if (kind == "acceptor") == positive else "end"]
    if (program.get("position") not in (None, position)
            or program.get("strand") not in (None, identity["strand"])
            or (program.get("chrom") and chromosome(program["chrom"]) != chromosome(identity["chrom"]))):
        return None

    def at_boundary(row):
        return (isinstance(row, dict) and row.get("site") == kind and row.get("position") == position
                and chromosome(row.get("chrom")) == chromosome(identity["chrom"])
                and row.get("strand") == identity["strand"])

    planned = [row for row in goal.get("splice_site_plan") or [] if at_boundary(row)]
    available = [row for row in entries if at_boundary(row)]
    if len(planned) != 1 or len(available) != 1:
        return None
    plan, = planned
    entry, = available
    if (len(catalog) < 2 or plan.get("anatomical_presence_status") != "reference_geometry_checked"
            or plan.get("explicit_target_role") != "primary" or plan.get("preservation_only_context")
            or measurement_site_exon_membership(plan, catalog) != {label: index}
            or f"{kind}@{position}" in protected_junctions(goal)):
        return None
    for row in (plan, entry):
        absent = row.get("absent_in")
        if (row.get("source") != "explicit_splice_target" or row.get("conflict_between_objectives")
                or row.get("explicit_start") != identity["start"] or row.get("explicit_end") != identity["end"]
                or row.get("present_in") != [label] or row.get("exon_indices") != {label: index}
                or row.get("delta_direction") != "context" or row.get("delta_per_isoform") != {label: "context"}
                or row.get("covers_all_isoforms") is not False or row.get("uniqueness") != "unique"
                or not isinstance(absent, list) or not all(isinstance(value, str) for value in absent)
                or set(absent) != set(catalog) - {label}):
            return None
    proof = {"reference_transcript_id": reference, "exon_index": index, "site": kind,
             "position": position, "strand": identity["strand"], "chrom": identity["chrom"],
             "source": "verified_reference_exon", "direction_source": "design_program",
             "desired_delta": direction, "reference_role": "identity_anchor"}
    return {**entry, "reference_exon_binding": proof}
