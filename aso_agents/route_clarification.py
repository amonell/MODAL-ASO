"""Describe failed plan checks to the caller without changing any mapping."""
from collections import Counter


def _text(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def context_only_scope(entries, identities):
    """Describe explicit roles on a blocked proposal without admitting any site."""
    names = {}
    count = 0
    for entry in entries:
        mapping = entry.get("delta_per_isoform") if isinstance(entry, dict) else None
        if not isinstance(mapping, dict):
            continue
        matched = False
        for label, role in mapping.items():
            if not isinstance(label, str) or label.strip().casefold() not in identities:
                continue
            if _text(role).casefold() != "context":
                return {}
            names.setdefault(label.strip().casefold(), _text(label))
            matched = True
        count += matched
    if not count:
        return {}
    result = {"context_only_sites": count}
    if len(names) == 1:
        result["context_label"] = next(iter(names.values()))
    return result


def _only_context(record):
    matched, total = record.get("context_only_sites"), record.get("sites_considered")
    return (record.get("mapping_issue") == "no_matching_entry" and type(matched) is int
            and type(total) is int and 0 < matched <= total)


def _question(title, record):
    issue = record.get("mapping_issue")
    if issue == "conflicting_directions":
        return (f"The plan for {title} specifies both an increase and a decrease for the same RNA product. "
                "Which change should apply to this product?")
    if issue == "no_matching_site_type":
        kind = _text(record.get("site_kind"))
        return (f"The proposed site type for {title} ({kind}) did not match the available sites for this RNA product. "
                "Which reference or correction should we use to check that choice?")
    count = record.get("sites_considered")
    if _only_context(record):
        linked = record["context_only_sites"]
        label = _text(record.get("context_label")) or "the RNA product"
        number = "the one site" if count == 1 else f"{linked} of {count} sites"
        if count > 1 and linked == count:
            number = f"all {count} sites"
        where = "this site" if linked == 1 else "these sites"
        return (f"The plan for {title} lists {label} at {number} for reference only. "
                f"It gives no direction of change for this RNA at {where}. "
                f"Should we keep {where} for reference, or revise the plan?")
    if issue == "no_matching_entry" and type(count) is int and count > 0:
        subject = "The one site we checked did not match" if count == 1 else f"We checked {count} sites. None matched"
        return (f"{subject} the RNA product and change proposed for {title}. "
                "Is there a reference that supports this link, or should we revise the proposal?")
    return (f"We could not verify the proposed site for {title}. "
            "Which reference or correction should we use to check it?")


def describe_mapping_problem(unresolved, collisions):
    """Ask about each affected proposal and distinguish absent support from a shared site."""
    labels = Counter(_text(row.get("label")) for row in unresolved)
    questions = []
    for index, row in enumerate(unresolved, 1):
        label = _text(row.get("label"))
        identifier = _text(row.get("program_id")) or f"proposal {index}"
        title = label if label and labels[label] == 1 else identifier
        questions.append(_question(title, row))
    for index, pair in enumerate(collisions, 1):
        left = _text(pair.get("left_label")) or _text(pair.get("left_program_id"))
        right = _text(pair.get("right_label")) or _text(pair.get("right_program_id"))
        if left == right:
            left = _text(pair.get("left_program_id"))
            right = _text(pair.get("right_program_id"))
        if not left or left == right:
            left = f"the first proposal in pair {index}"
        if not right:
            right = f"the second proposal in pair {index}"
        questions.append(
            f"The plan assigns {left} and {right} to the same site or set of sites for opposite changes. "
            "Which site belongs to each proposal?"
        )
    reasons = []
    if any(_only_context(row) for row in unresolved):
        reasons.append("The plan marks a link between a site and an RNA product for reference only. "
                       "We need to confirm its role before proceeding.")
    if any(not _only_context(row) for row in unresolved):
        reasons.append("We could not verify a proposed link between a splice site and an RNA product.")
    if collisions:
        reasons.append("The plan assigns opposite changes to the same sites for different RNA products.")
    return {
        "questions": questions,
        "reason": " ".join(reasons),
        "context": "We checked the proposed plan against the available reference records.",
        "why_this_matters": " ".join(reasons),
        "recommendation": "Confirm or correct the affected part of the plan. You can include a reference for the mapping.",
    }
