"""Explain which splice reference was used and what led to that choice."""
import re

from .transcript_metadata import reference_annotation_flags


class RequestedTranscriptUnavailable(ValueError):
    """An explicit reference needs correction before a different record can be used."""


_ACCESSION = re.compile(r"(?:ENS[A-Z]*T\d+|[NX][MR]_\d+)(?:\.\d+)?", re.I)


def locked_accession(goal):
    """Respect a separate version without rewriting the supplied lock."""
    lock = goal.get("transcript_lock")
    if not isinstance(lock, dict) or lock.get("kind") == "verbal_rule":
        return ""
    raw = lock.get("value") or lock.get("transcript_id") or lock.get("reference_accession")
    identifier = str(raw or "").strip()
    if not _ACCESSION.fullmatch(identifier):
        return ""
    version = lock.get("version")
    if version is not None:
        if (
            type(version) is not int
            or version < 1
            or ("." in identifier and not identifier.endswith(f".{version}"))
        ):
            raise RequestedTranscriptUnavailable(
                f"The requested transcript {identifier} and its version field need a consistent version."
            )
        identifier = f"{identifier.partition('.')[0]}.{version}"
    return identifier.upper()


_AUTOMATIC_ORIGINS = {
    "automatic_splice_reference": "",
    "automatic_description_match": "The transcript matcher linked the requested description to this record.",
    "automatic_mane_select": "The reference list marked it as MANE Select.",
    "automatic_canonical": "The reference list marked it as canonical and listed no MANE Select entry.",
    "automatic_listed_length": "It had the largest reported length in the reference list.",
}


def remember_automatic_reference(goal, identifier, origin=None):
    """Keep the selected reference stable without recording a user instruction."""
    goal["transcript_policy"] = "agent_choice"
    goal["transcript_lock"] = {
        "kind": "explicit_id",
        "value": identifier,
        "source": origin if isinstance(origin, str) and origin in _AUTOMATIC_ORIGINS else "automatic_splice_reference",
        "note": "MODAL-ASO selected the transcript for splice evaluation.",
    }


def automatic_reference(goal):
    """Identify an internal reference pin, including older saved splice runs."""
    lock = goal.get("transcript_lock")
    if not isinstance(lock, dict):
        return ""
    source = lock.get("source")
    legacy = (not source and lock.get("kind") == "explicit_id"
              and lock.get("note") == "Transcript resolved for atomic splice evaluation.")
    if not legacy and (not isinstance(source, str) or source not in _AUTOMATIC_ORIGINS):
        return ""
    try:
        return locked_accession(goal)
    except RequestedTranscriptUnavailable:
        # A report cannot establish the origin of a conflicting identifier.
        # The resolver still verifies the requested version independently.
        return ""


def automatic_choice_record(goal):
    return {"method": "reference_selected", "selection_basis": "automatic_reference",
            "origin": goal["transcript_lock"].get("source")}


def structure_matches_choice(structure, entry, requested):
    """Check the fetched record independently of the lookup used to find it."""
    reference = str(entry["id"]).strip().upper()
    stable = reference.partition(".")[0]
    # A cross-reference has its own version separate from the returned
    # transcript version. Never apply the former to the latter.
    required = {reference, str(entry.get("versioned_id") or reference).upper()}
    if requested.startswith("ENS"):
        required.add(requested)
    observed = {
        str(structure[k]).strip().upper()
        for k in ("id", "transcript_id", "versioned_id")
        if structure.get(k)
    }
    if any(s.partition(".")[0] != stable for s in required | observed):
        return False

    def versions(identifiers, record):
        values = {s.partition(".")[2] for s in identifiers if "." in s}
        if record.get("version") is not None:
            values.add(str(record["version"]))
        return values

    known = versions(observed, structure)
    expected = versions(required, entry)
    if len(known | expected) > 1:
        return False
    if requested.startswith("ENS") and not observed:
        return False
    if requested.startswith("ENS") and "." in requested:
        return known == {requested.partition(".")[2]}
    return True


def provisional_listing_match(transcripts, requested):
    """The structure may carry the version even when a single listing row does not."""
    if "." not in requested:
        return None
    stable = requested.partition(".")[0]
    possible = [t for t in transcripts if str(t.get("id") or "").upper().partition(".")[0] == stable]
    if len(possible) != 1:
        return None
    (entry,) = possible
    if "." in entry["id"] or entry.get("version") is not None or entry.get("versioned_id"):
        return None
    return entry


def unique_accession_match(matches, method):
    """Preserve all distinct matches rather than letting row order assign a transcript."""
    if not matches:
        return None
    if len(matches) > 1:
        return {
            "transcript_id": None,
            "transcript_ids": sorted(matches),
            "method": method,
            "ambiguous": True,
            "confidence": "ambiguous",
            "rationale": "Several transcripts match the requested accession.",
        }
    return next(iter(matches.values()))


def candidate_accession_match(accession, candidates):
    requested = accession.upper()
    matches = {}
    for tx in candidates:
        if not isinstance(tx, dict):
            continue
        tid = str(tx.get("id") or tx.get("transcript_id") or "").strip()
        if not tid:
            continue
        for raw in tx.values():
            for item in raw if isinstance(raw, list) else [raw]:
                if not isinstance(item, str):
                    continue
                value = item.strip().upper()
                if value != requested and ("." in requested or value.partition(".")[0] != requested):
                    continue
                if value != requested and not value.partition(".")[2].isdigit():
                    continue
                matches[tid] = {
                    "transcript_id": tid,
                    "method": "candidate_metadata_xref",
                    "confidence": "high",
                    "matched_accession": value,
                    "rationale": f"The candidate record lists accession {value}.",
                }
    return unique_accession_match(matches, "candidate_metadata_xref")


def cross_reference_matches(result, requested):
    """A base-name fallback or ambiguous mapping cannot attest an explicit version."""
    if not isinstance(result, dict) or result.get("ambiguous"):
        return False
    identifiers = [
        str(result[key]).strip().upper()
        for key in ("requested_accession", "matched_accession")
        if result.get(key)
    ]
    if any(
        value != requested and ("." in requested or value.partition(".")[0] != requested)
        for value in identifiers
    ):
        return False
    if "." in requested and result.get("method") in (
        "local_gencode_refseq_xref",
        "candidate_metadata_xref",
        "ensembl_xref",
    ):
        return requested in identifiers
    return True


def existing_choice(entries, requested):
    """An existing multi-transcript catalog cannot silently override a locked request by row order."""
    from .gapmer_selectivity import resolve_catalog_label

    label = resolve_catalog_label(requested, entries, entries)
    entry = entries.get(label) or {}
    if not entry.get("exons_tx"):
        raise RequestedTranscriptUnavailable(
            f"The saved transcript records do not verify {requested} and its exon structure."
        )
    return label


def genomic_span(entry):
    length = entry.get("length")
    if (
        type(length) is int
        or isinstance(length, str)
        and length.isdigit()
        and length.isascii()
        and len(length) < 19
    ):
        return max(0, int(length))
    return 0


def default_basis(entry):
    flags = reference_annotation_flags(entry)
    if flags["is_mane_select"]:
        return "mane_select"
    if flags["is_canonical"]:
        return "canonical"
    if genomic_span(entry):
        return "genomic_span"
    return "catalog_order"


_RULE_FIELDS = {
    "is_canonical": "canonical status",
    "is_mane_select": "MANE Select status",
    "is_mane_plus_clinical": "MANE Plus Clinical status",
    "biotype": "transcript type",
    "display_name": "transcript name",
    "refseq_product_name": "RefSeq product name",
    "protein_length_aa": "protein length",
    "cdna_length": "spliced transcript length",
    "coding_bp_length": "coding sequence length",
}


def rule_choice(goal, identifier):
    """A resolved description and a literal accession can share the same ID lock."""
    lock = goal.get("transcript_lock")
    if not isinstance(lock, dict) or lock.get("source") != "resolved_user_rule":
        return None
    locked = lock.get("value")
    if (not isinstance(locked, str) or not isinstance(identifier, str)
            or not _ACCESSION.fullmatch(identifier) or locked.partition(".")[0] != identifier.partition(".")[0]):
        return None
    rule = goal.get("transcript_rule_resolution")
    rule = rule if isinstance(rule, dict) else {}
    annotation = rule.get("annotation") or {}
    plan = rule.get("plan") or {}
    recorded = annotation.get("versioned_id") if isinstance(annotation, dict) else None
    fields = plan.get("filters") if isinstance(plan, dict) else None
    consistent = (
        rule.get("status") == "resolved" and rule.get("rule") and rule["rule"] == lock.get("original_rule")
        and rule.get("selected_transcript_id") == locked.partition(".")[0]
        and all(value == recorded for value in (locked, identifier) if "." in value)
        and isinstance(fields, dict) and not plan.get("unresolved_reason")
        and (not recorded or isinstance(recorded, str) and recorded.partition(".")[0] == identifier.partition(".")[0])
    )
    info = {"method": "resolved_user_rule", "confidence": "user_locked",
            "selection_basis": "requested_description" if consistent else "unverified_rule"}
    if consistent:
        info["checked_fields"] = [key for key in _RULE_FIELDS
                                  if fields.get(key) is not None or key == plan.get("order_by")]
    info["rationale"] = choice_text(identifier, info)
    return info


def reported_choice(goal, entry):
    """Use the original rule when reading earlier files. Keep the saved entry untouched."""
    info = entry.get("match_info") if isinstance(entry.get("match_info"), dict) else {}
    metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
    name = entry.get("versioned_id") or metadata.get("versioned_id") or entry.get("transcript_id") or entry.get("id")
    if info.get("method") in (None, "user_provided_transcript_id", "transcript_lock", "resolved_user_rule"):
        info = rule_choice(goal, name) or info
    saved = automatic_reference(goal)
    if saved and isinstance(name, str) and _ACCESSION.fullmatch(name):
        if ((name.upper() == saved or name.upper().partition(".")[0] == saved)
                and info.get("selection_basis") in (None, "supplied_id")):
            info = automatic_choice_record(goal)
        elif info.get("selection_basis") == "supplied_id" and info.get("requested_accession") == saved:
            # Conflicting saved records cannot establish why this entry was used.
            info = {"selection_basis": "unverified_rule"}
        elif info.get("selection_basis") == "supplied_cross_reference" and info.get("requested_accession") == saved:
            info = {**info, "selection_basis": "automatic_cross_reference"}
    return name, info


def choice_text(identifier, info):
    """Only render known rule names and identifiers, never raw lookup or provider errors."""

    def safe(value):
        return isinstance(value, str) and re.fullmatch(r"[\w.-]+", value, re.ASCII)

    if not safe(identifier):
        return ""
    basis = info.get("selection_basis")
    first = info.get("initial_transcript")
    requested = info.get("requested_accession")
    if basis == "automatic_reference":
        origin = info.get("origin")
        detail = _AUTOMATIC_ORIGINS.get(origin, "") if isinstance(origin, str) else ""
        return f"MODAL-ASO selected transcript {identifier} automatically for this evaluation. {detail}".strip()
    if basis == "automatic_cross_reference" and safe(requested):
        return f"MODAL-ASO selected {requested} automatically. The reference linked it to transcript {identifier}."
    if basis == "requested_description":
        checked = info.get("checked_fields")
        fields = [value for key, value in _RULE_FIELDS.items() if isinstance(checked, list) and key in checked]
        line = f"MODAL-ASO matched the requested description to transcript {identifier}."
        if fields:
            criteria = ", ".join(fields[:-1]) + " and " + fields[-1] if len(fields) > 1 else fields[0]
            line += f" It checked {criteria} in the reference records."
        return line
    if basis == "unverified_rule":
        return f"MODAL-ASO used transcript {identifier}. The saved records do not verify how it matched the request."
    if basis == "supplied_id":
        if not safe(requested):
            return ""
        if requested == identifier:
            return f"The request specified transcript {requested}."
        return f"The request specified transcript {requested}. The reference supplied {identifier}."
    if basis == "supplied_cross_reference":
        return (
            f"The requested accession {requested} mapped to transcript {identifier}."
            if safe(requested)
            else ""
        )
    if basis == "available_alternative" and safe(first):
        return (
            f"The software could not verify the exon structure for {first}. "
            f"It used {identifier}, the next available transcript in the reference list."
        )
    reasons = {
        "mane_select": "the reference list marked it as MANE Select",
        "canonical": "the reference list marked it as canonical and no eligible MANE Select entry was listed",
        "genomic_span": "it had the longest genomic span among eligible entries and none had a MANE Select or canonical flag",
        "catalog_order": "it was the first eligible entry and the list lacked usable priority flags and lengths",
    }
    if isinstance(basis, str) and basis in reasons:
        return f"The software chose transcript {identifier} because {reasons[basis]}."
    return ""


def choice_summary(goal):
    entries = goal.get("isoform_transcripts")
    if not isinstance(entries, dict):
        entries = {}
    lines = []
    used_default = False
    selected = automatic_reference(goal)
    if not entries and selected:
        lines.append(choice_text(selected, automatic_choice_record(goal)))
        used_default = True
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        name, info = reported_choice(goal, entry)
        line = choice_text(name, info)
        if line and line not in lines:
            lines.append(line)
            used_default |= info.get("selection_basis") not in {
                "supplied_id",
                "supplied_cross_reference",
            }
    if used_default:
        lines.append(
            "This choice does not establish which transcript is most abundant in the tissue of interest."
        )
    return lines
