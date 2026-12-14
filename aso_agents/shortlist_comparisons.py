"""Check a reported rank against its subject while keeping the finding on the draft field."""

from __future__ import annotations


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
    if claim["order"].startswith("absolute_"):
        numbers = {key: abs(value) for key, value in numbers.items()}
    value = numbers[subject]
    ascending = claim["order"].endswith("ascending")
    rank = 1 + sum(n < value if ascending else n > value for n in numbers.values())
    if rank == claim["claimed_rank"]:
        return None
    return (
        f"{claim['field']} claims numerical rank {claim['claimed_rank']} for {subject}, "
        f"but the saved values give rank {rank} in {claim['order']} order for {pointer}. "
        "Correct the comparison or describe the recorded value directly."
    )
