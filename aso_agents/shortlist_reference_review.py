"""Describe an empty selection and distinguish reference conflicts from review decisions."""
from .shortlist_evidence import molecule_id
from .splice_priority_scope import product_reference_limit


class ReferenceConflict(Exception):
    """A proposed subset was declined and the entire pool has a separate input problem."""

    def __init__(self, limit, compared_ids, *, detailed_ids=()):
        self.limit = limit
        self.compared_ids = list(compared_ids)
        self.detailed_ids = list(detailed_ids)
        super().__init__(limit["message"])


def check_empty_comparison(goal, context, eligible, projection, levels, *, earlier_ids=None):
    """Require independent coverage of the conflict. An empty subset alone proves nothing."""
    if not context.get("product_reference_limit") or len(levels) != 1:
        return
    if (
        goal.get("shortlist_size_preference") == "all_eligible"
        or goal.get("candidate_role_selection") is not None
        or goal.get("candidate_panel_objectives")
    ):
        return
    limit = product_reference_limit(goal)
    if not limit or limit != context["product_reference_limit"]:
        return
    (level,) = levels
    if level.get("method") != "final_selection" or len(level.get("reviews", [])) != 1:
        return
    (answer,) = level["reviews"]
    compared = level.get("input_ids") or []
    if (
        not compared
        or len(compared) != len(projection)
        or set(compared) != set(projection)
        or answer.get("reviewed_count") != len(compared)
        or answer.get("suggested_size") != 0
        or answer.get("preferred_ids") != []
        or answer.get("nominated_ids") != []
    ):
        return
    available = {molecule_id(row) for row in eligible}
    if not set(compared) < available:
        return
    if earlier_ids is not None and not set(earlier_ids) <= available:
        return
    programs = goal.get("design_programs") or []
    if any(not isinstance(program.get("program_id") or "", str) for program in programs):
        return
    program_ids = {program.get("program_id") for program in programs}
    for row in eligible:
        assessment = row.get("candidate_assessment") or {}
        gaps = assessment.get("unavailable_evidence")
        if (
            assessment.get("recommendation_status") != "exploratory"
            or not isinstance(gaps, list)
            or "distinct_product_references" not in gaps
        ):
            return
        sources = (row, row.get("source_annotations") or {})
        if any(
            not isinstance(src, dict) or not isinstance(src.get("program_id") or "", str)
            for src in sources
        ):
            return
        ids = {src["program_id"] for src in sources if src.get("program_id")}
        if ids - program_ids or len(ids) > 1 or (not ids and len(programs) > 1):
            return
    if earlier_ids is not None:
        combined = dict.fromkeys([*earlier_ids, *compared])
        raise ReferenceConflict(limit, combined, detailed_ids=compared)
    raise ReferenceConflict(limit, compared)


def empty_selection(selection, *, requested_minimum=None, reason="review_found_no_supported_research_panel"):
    """Keep the input counts and constraints when review rejects every proposal."""
    # Preserve the eligibility counts and requested constraints, without copying
    # any earlier selections or the status of a nested allocation.
    def counts(original):
        fields = (
            "group_label",
            "label",
            "group_scope",
            "selection_scope",
            "count_unit",
            "global_candidate_limit",
            "candidate_limit",
            "candidate_minimum",
            "minimum",
            "eligible_count",
            "eligible_pool_path",
            "hard_nonoverlap",
            "minimum_genomic_gap_nt",
            "spacing_coordinate_space",
            "spacing_definition",
            "source_eligibility_preserved",
            "evidence_scope",
        )
        info = {key: original[key] for key in fields if key in original}
        info.update(status="unfulfilled", selected_count=0, reason=reason)
        if "eligible_count" in info:
            info["unselected_count"] = info["eligible_count"]
        if "selected_binding_records" in original:
            info["selected_binding_records"] = 0
        # A cap alone does not require filling every available slot.
        minimum = info.get("minimum")
        if minimum is None:
            minimum = info.get("candidate_minimum")
        if minimum is not None:
            info["shortfall_count"] = minimum
        return info

    # Some selectors record the maximum only. Keep an explicit minimum
    # from the request at the panel level without applying it to each group.
    if type(requested_minimum) is int and requested_minimum >= 0:
        selection = {**selection, "candidate_minimum": requested_minimum}
    constraints = counts(selection)
    if "groups" in selection:
        constraints["groups"] = [counts(group) for group in selection["groups"] or []]
        constraints["group_count"] = len(constraints["groups"])
    requested = selection.get("requested_physical_classes")
    if isinstance(requested, list):
        constraints.update(requested_physical_classes=list(requested), covered_physical_classes=[],
                           uncovered_physical_classes=list(requested))
    return constraints


def unresolved_review(conflict, eligible_count, selection, configuration, pool_hash, *, requested_minimum=None):
    """Do not publish the reserve order or carry its successful selection into the result."""
    compared = len(conflict.compared_ids)
    detailed = len(conflict.detailed_ids)
    if detailed:
        outcome = (f"After inspecting the detailed evidence for {detailed:,} finalists, "
                   "the model proposed none. The same reference conflict affects every "
                   "eligible ASO. The remaining records did not undergo detailed review.")
    else:
        outcome = ("The model proposed none. The reference conflict affects the entire "
                   "pool, so the software stopped before detailed review.")
    constraints = empty_selection(selection, reason=conflict.limit["error"], requested_minimum=requested_minimum)
    return {
        "summary": (
            f"{conflict.limit['message']} The model compared {compared:,} of "
            f"{eligible_count:,} eligible ASOs. {outcome} All candidate scores remain available."
        ),
        "product_reference_limit": conflict.limit,
        "eligible_molecule_count": eligible_count,
        "compared_molecule_count": compared,
        "compared_ids": conflict.compared_ids,
        "reviewed_molecule_count": detailed,
        "fully_reviewed_ids": conflict.detailed_ids,
        "selection_constraints": constraints,
        "reviewer": configuration,
        "pool_sha256": pool_hash,
    }
