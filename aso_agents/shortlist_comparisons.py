"""Check a reported rank against its subject while keeping the finding on the draft field."""

from __future__ import annotations

import re

from .shortlist_evidence import citation, fact_value
from .splice_recommendations import finite_number


def _indexed_source(records, index, id_key, subject):
    try:
        n = int(index)
        return n >= 0 and str(n) == index and records[n][id_key] == subject
    except (IndexError, KeyError, TypeError, ValueError):
        return False


def _normalize_path(pointer, subject, outline, observations):
    """Resolve a displayed list index only when it names the subject of the comparison."""
    if pointer == "panel_order":
        return "/panel_order"
    parts = pointer.split("/")
    if len(parts) == 4 and parts[1] == "complete_panel" and parts[3] == "panel_order":
        if not _indexed_source(outline, parts[2], "id", subject):
            raise ValueError("The panel-order pointer must name the claimed candidate.")
        return "/panel_order"
    if len(parts) == 4 and parts[1] == "binding_geometry":
        if parts[2] != subject:
            raise ValueError("The binding geometry pointer must name the claimed candidate.")
        return "/binding_geometry/" + parts[3]
    if len(parts) == 6 and parts[1] == "coordinate_observations" and parts[3] == "observations":
        if not _indexed_source(observations, parts[2], "candidate_id", subject):
            raise ValueError("The coordinate pointer must name the subject of the comparison.")
        return "/coordinate_observations/" + "/".join(parts[4:])
    return pointer


def _cited(recommendation, subject, path):
    for ref in recommendation.get("comparison_evidence", []):
        if ref["candidate_id"] != subject:
            continue
        if ref["path"] == path:
            return True
        # An array citation can support a particular numerical bin.
        parent, sep, index = path.rpartition("/")
        if sep and parent == ref["path"] and index.isascii() and index.isdigit():
            return True
    return False


def check_numeric_claim(
    claim,
    *,
    recommendations,
    outline,
    observations,
    panel_orders,
    binding_geometry,
    allowed,
    expand_reference,
    number_at,
    comparable_coordinates,
):
    """Return a correction for unsupported arithmetic. Raise on an invalid audit record.

    candidate_id always owns the draft sentence. A source_candidate_id identifies
    who is ranked. Earlier reviewers had only a single ID, so their claims remain
    about the owner. Never infer the subject from which choice would pass.
    """
    owner = claim["candidate_id"]
    subject = claim.get("source_candidate_id", owner)
    pointer = _normalize_path(expand_reference(claim["path"]), subject, outline, observations)
    scope = claim["scope_ids"]
    if pointer == "/panel_order":
        supplied = panel_orders
    elif pointer.startswith("/binding_geometry/"):
        supplied = binding_geometry
    else:
        supplied = allowed
    if owner not in recommendations or subject not in scope or any(key not in supplied for key in scope):
        raise ValueError(
            "Numerical comparisons must name a reviewed field, the ranked subject and supplied scope IDs."
        )

    if subject != owner:
        displayed = pointer == "/panel_order" or pointer.startswith(
            ("/binding_geometry/", "/coordinate_observations/")
        )
        if not (displayed and subject in panel_orders) and not _cited(
            recommendations[owner], subject, pointer
        ):
            raise ValueError(
                "Use the other candidate's cited metric in comparison_evidence for a cross-candidate rank."
            )
    claim["path"] = pointer
    numbers = {key: number_at(key, pointer) for key in scope}
    if None in numbers.values() or not comparable_coordinates(scope, pointer):
        return (
            f"{claim['field']} compares {pointer}, but comparable numerical values are unavailable "
            "for the stated group. Describe the recorded values and the specific evidence gap directly."
        )
    rank, _ = _rank(numbers, subject, claim["order"])
    if rank == claim["claimed_rank"]:
        return None
    return (
        f"{claim['field']} claims numerical rank {claim['claimed_rank']} for {subject}, "
        f"but the saved values give rank {rank} in {claim['order']} order for {pointer}. "
        "Correct the comparison or describe the recorded value directly."
    )


def _rank(numbers, subject, order):
    if order.startswith("absolute_"):
        numbers = {key: abs(value) for key, value in numbers.items()}
    value = numbers[subject]
    ascending = order.endswith("ascending")
    rank = 1 + sum(n < value if ascending else n > value for n in numbers.values())
    return rank, sum(n == value for n in numbers.values()) > 1


def _metric(pointer):
    if "/selected_effect_evidence/" in pointer:
        group = "Site prediction"
    elif "/exon_objective_evidence/" in pointer:
        group = "Exon prediction"
    else:
        group = ""
    parts = pointer.split("/")
    name = parts[-2] if parts[-1].isdecimal() else parts[-1]
    # A raw input header may contain Markdown, an identifier or instructions.
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,64}", name):
        return "Recorded value"
    if name == "expression_weighted_risk":
        return "Weighted expression of matching RNAs"
    label = name.replace("_", " ")
    if parts[-1].isdecimal():
        label += " (index " + parts[-1] + ")"
    return group + ", " + label if group else label[:1].upper() + label[1:]


def _source_fields(entry, pointer):
    """Include a selected site's own label and direction when present."""
    yield pointer, ""
    match = re.fullmatch(r"(/contexts/[0-9]+/selected_effect_evidence/[0-9]+)/prediction/.*", pointer)
    if match:
        root = match[1]
        label = entry["facts"].get(root + "/label")
        if isinstance(label, str) and re.fullmatch(r"(?:donor|acceptor)@[1-9][0-9]{0,11}", label):
            yield root + "/label", label.replace("@", " at ")
        if entry["facts"].get(root + "/prediction/direction") in ("increase", "decrease"):
            yield root + "/prediction/direction", entry["facts"][root + "/prediction/direction"]


def _rank_note(claim, catalog, panel_orders, cite):
    """Show the checked group, including any alternatives outside the final panel."""
    scope = claim["scope_ids"]
    subject = claim.get("source_candidate_id", claim["candidate_id"])
    pointer, order = claim["path"], claim["order"]
    numbers, names, details = {}, {}, {}
    for key in scope:
        entry = catalog[key]
        numbers[key] = finite_number(fact_value(entry, pointer))
        if numbers[key] is None:
            raise ValueError("Missing value in an audited rank")
        context = int(pointer.split("/")[2])
        names[key] = f"ASO {panel_orders[key]}" if key in panel_orders else f"row {entry['row_indices'][context]}"
        detail = []
        for source, text in _source_fields(entry, pointer):
            cite(key, source)
            if text:
                detail.append(text)
        details[key] = (" (" + ", ".join(detail) + ")") if detail else ""
    rank, tied = _rank(numbers, subject, order)
    if rank != claim["claimed_rank"]:
        raise ValueError("Recorded values no longer support the audited rank")
    highest = order.endswith("descending")
    direction = ("highest" if highest else "lowest") + (" magnitude" if order.startswith("absolute_") else "")
    action = "tied for rank" if tied else "ranked"
    unit = " These row numbers are zero-based indices in the assessment file." if names.keys() - panel_orders.keys() else ""
    shown = {k: format(n, ".5g") for k, n in numbers.items()}
    if len(set(shown.values())) < len(set(numbers.values())):
        shown = {k: str(n) for k, n in numbers.items()}
    values = ", ".join(f"{names[k]}{details[k]} = {shown[k]}" for k in scope)
    return (f"{_metric(pointer)}. {names[subject]} {action} {rank} of {len(scope)} "
            f"among the entries shown here, {direction} first. {values}." + unit)


def cited_recommendation(item, claims, catalog, panel_orders):
    """Materialize the sources of every verified rank after the final independent review."""
    owner = item["candidate_id"]
    paths = dict.fromkeys(item["evidence_paths"])
    compared = dict.fromkeys((ref["candidate_id"], ref["path"]) for ref in item["comparison_evidence"])

    def cite(key, pointer):
        container = paths if key == owner else compared
        def ref(path):
            return path if key == owner else (key, path)
        parent, _, index = pointer.rpartition("/")
        if index.isascii() and index.isdigit() and ref(parent) in container:
            return
        container[ref(pointer)] = None

    # Order, geometry and derived offsets have no raw assessment-row pointer.
    notes = dict.fromkeys(_rank_note(c, catalog, panel_orders, cite) for c in claims
                          if c["candidate_id"] == owner and c["path"].startswith("/contexts/"))
    return {**item, "evidence_paths": list(paths),
            "evidence": [citation(catalog[owner], p) for p in paths],
            "comparison_evidence": [citation(catalog[k], p) for k, p in compared],
            **({"rank_checks": list(notes)} if notes else {})}
