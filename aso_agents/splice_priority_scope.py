"""Bound splice priorities to the resolved products and the eligible site list."""
from .explicit_target_identity import chromosome, strand_symbol


def _structure(entry):
    """Require an exact, oriented, multi-exon record before diagnosing a duplicate."""
    if not isinstance(entry, dict):
        return None
    exons = entry.get("exons_tx")
    if not isinstance(exons, list) or len(exons) < 2:
        return None
    metadata = entry.get("metadata") or {}
    if not isinstance(metadata, dict):
        return None
    identity = (entry.get("transcript_id"), chromosome(entry.get("chrom")), strand_symbol(entry.get("strand")))
    if not all(identity):
        return None
    bounds = []
    for exon in exons:
        if not isinstance(exon, dict):
            return None
        start, end = exon.get("start"), exon.get("end")
        if type(start) is not int or type(end) is not int or start <= 0 or end < start:
            return None
        bounds.append((start, end))
    return (identity, tuple(bounds), metadata.get("assembly_name"), metadata.get("version"),
            entry.get("versioned_id") or metadata.get("versioned_id"))


def unresolved_product_pair(goal, catalog, plan, decrease, increase, preserved):
    """Detect when every requested decrease duplicates a protected reference.

    Products built from the same parent may have different boundaries. Only
    block this planning pass if the structures really coincide, *all* proposed
    actions are already forbidden, and there is no other declared event.
    """
    if not goal or not decrease or increase or not preserved or not plan:
        return None
    if goal.get("explicit_splice_targets") or goal.get("gene_wide_exons"):
        return None
    from .preservation import protected_junctions
    protected = protected_junctions({**goal, "isoform_transcripts": catalog})
    conflicts = []
    for target in sorted(set(decrease)):
        identity = _structure(catalog.get(target))
        if identity is None:
            return None
        matches = [name for name in sorted(preserved) if _structure(catalog.get(name)) == identity]
        if not matches:
            return None
        conflicts.append({"requested_product": target, "protected_products": matches,
                          "shared_transcript_id": identity[4] or identity[0][0]})
    blocked = set()
    for site in plan:
        if not isinstance(site, dict) or site.get("delta_direction") != "decrease":
            return None
        label = f"{site.get('site')}@{site.get('position')}"
        protections = protected.get(label, [])
        if not any(chromosome(record["chrom"]) == chromosome(site.get("chrom"))
                   and strand_symbol(record["strand"]) == strand_symbol(site.get("strand"))
                   and record["isoform_label"] in preserved for record in protections):
            return None
        blocked.add(label)
    descriptions = [
        f"{item['requested_product']} (reduce) and {', '.join(item['protected_products'])} "
        f"(preserve) use the same reference {item['shared_transcript_id']} and the same exon boundaries."
        for item in conflicts
    ]
    return {
        "error": "indistinguishable_product_references",
        "status": "no_eligible_sites",
        "reference_conflicts": conflicts,
        "excluded_suppression_sites": sorted(blocked),
        "message": " ".join([
            *descriptions,
            "Every proposed decrease affects a site marked for preservation. No site was ranked during planning.",
            "Check which transcript or splice change distinguishes the requested RNA from the protected RNA.",
        ]),
    }


def product_reference_limit(goal):
    """Recheck the current references before treating a review as a recommendation.

    Some saved plans never ran site prioritization. A stored error can also be
    obsolete after a reference edit. Only apply a panel-wide warning when the
    same contradiction covers every requested product and every program.
    """
    if not isinstance(goal, dict) or goal.get("intent") != "splice_modulation" or goal.get("splice_event"):
        return None
    catalog = goal.get("isoform_transcripts")
    plan = goal.get("splice_site_plan")
    objectives = goal.get("splice_isoform_objectives")
    if not (isinstance(catalog, dict) and catalog and isinstance(plan, list) and plan
            and isinstance(objectives, list) and objectives and goal.get("preservation_targets")):
        return None
    targets = set()
    for item in objectives:
        if (not isinstance(item, dict) or item.get("desired_abundance") != "decrease"
                or item.get("objective_scope", "specific_isoform") != "specific_isoform"
                or not isinstance(item.get("isoform_label"), str) or item["isoform_label"] not in catalog
                or item.get("junction_changes")):
            return None
        targets.add(item["isoform_label"])
    for program in goal.get("design_programs") or []:
        if (not isinstance(program, dict) or program.get("modality") != "steric"
                or program.get("intent", goal["intent"]) != "splice_modulation"
                or program.get("target_type", "isoform") != "isoform"
                or not isinstance(program.get("isoform_label"), str) or program["isoform_label"] not in targets
                or program.get("splice_event") or program.get("explicit_splice_targets")):
            return None
    from .preservation_context import preserved_catalog_labels
    conflict = unresolved_product_pair(goal, catalog, plan, targets, [], preserved_catalog_labels(goal, catalog))
    if not conflict:
        return None
    return {"error": conflict["error"], "reference_conflicts": conflict["reference_conflicts"],
            "message": ("The RNA to reduce and an RNA to preserve have the same transcript and exon boundaries "
                        "in the current references. Every proposed decrease concerns a shared site. "
                        "These scores cannot establish selective reduction. Check the transcript assignments "
                        "or identify the splice event that distinguishes the two products.")}


def no_priorities(trace):
    return {
        "error": "no_eligible_splice_priorities",
        "status": "no_eligible_sites",
        "message": (
            "The initial review could not prioritize a splice site for the requested change. "
            "Check the transcript assignments and the intended direction of change."
        ),
        "agent_trace": trace,
    }


def eligible_priorities(candidates, protected):
    """Preserve monitoring records even when they cannot be primary actions."""
    eligible = []
    for entry in candidates:
        if entry.get("preservation_only_context"):
            continue
        label = entry.get("canonical_label") or entry.get("label_hint")
        if label in protected:
            directions = allowed_directions(entry)
            if "increase" not in directions:
                continue
            entry = {**entry, "permitted_priority_directions": ["increase"]}
        eligible.append(entry)
    return eligible


def allowed_directions(entry):
    """A recommendation may be missing. A resolved decision must be respected."""
    if entry.get("permitted_priority_directions"):
        return set(entry["permitted_priority_directions"])
    direction = entry.get("decision_direction")
    if direction in {"decrease", "increase"}:
        return {direction}
    recommended = {item.get("direction") for item in entry.get("recommended_directions") or []
                   if isinstance(item, dict) and item.get("direction") in {"decrease", "increase"}}
    if recommended:
        return recommended
    proposed = entry.get("delta_direction")
    if proposed in {"increase", "decrease"}:
        return {proposed}
    return {"increase", "decrease"}


def priority_errors(rows, permitted, *, ranking):
    """Validate the host-defined set first and the identified subset on ranking."""
    if not isinstance(rows, list) or not rows:
        return ["Supply the nonempty list of eligible priorities."]
    seen, issues = set(), []
    for number, row in enumerate(rows, 1):
        items = row.get("bundle") if ranking and isinstance(row, dict) else [row]
        if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
            issues.append(f"Entry {number} needs exactly one reference site.")
            continue
        label, direction = items[0].get("label"), items[0].get("desired_direction")
        if not isinstance(label, str) or label not in permitted:
            issues.append(f"Entry {number} is outside the eligible site list.")
            continue
        if ranking and label in seen:
            issues.append(f"Entry {number} duplicates a site already ranked.")
        if not isinstance(direction, str) or direction not in permitted[label]:
            issues.append(f"Entry {number} has a direction outside the permitted choices for {label}.")
        seen.add(label)
    missing = sorted(set(permitted) - seen)
    if missing:
        issues.append("Missing eligible sites: " + ", ".join(missing))
    return issues
