"""Review a feasible final count without choosing replacement sources or members."""
from copy import deepcopy

from .shortlist_evidence import digest


INSTRUCTIONS = """
The last query ran out of rows because some entries were already selected.
count_revision gives the original request and the number actually reached.
The proposed comparison includes every distinct result from the requested
offset. It changes only the final cumulative total. The earlier summary is
from the original request. Check the ordered members and all their origins.
Approve only if this exact smaller comparison still serves the stated goal
and keeps the intended coverage. If you approve, set approved_total to the
distinct count and supply a revised summary with its uncertainty. If you
decline, set approved_total to zero, explain why and leave summary empty.
This decision does not change the requested size of the final report.
"""


def alternative(response, counts):
    """Offer the full remaining slice only. Earlier targets must already be met."""
    parts = response["additional_query_slices"]
    if (counts["slice_number"] != len(parts) or counts["reached"] <= counts["previous"]
            or counts["repeats"] <= 0 or counts["requested"] <= counts["reached"]):
        return None
    proposed = deepcopy(response)
    proposed["additional_query_slices"][-1]["fill_to_distinct"] = counts["reached"]
    return proposed


def confirm(proposed, counts, origins, queries, goal, directory, configuration):
    """The model must approve the exact realized membership and its revised count."""
    from .shortlist_exploration import REVIEW_REASON, obj
    from .shortlist_review import InvalidReviewResponse, _call

    members = list(origins)
    count = len(members)
    if count != counts["reached"]:
        raise ValueError("The proposed count differs from the realized membership.")
    preview = {
        "goal": goal, "phase": "challenge", "decision": proposed, "queries": queries,
        "ordered_members": members, "member_origins": list(origins.values()),
        "distinct_count": count, "count_revision": counts,
        "introduced_by_overlap_repair": [], "changed_member_evidence": None,
    }
    schema = obj({"approve": {"type": "boolean"}, "reason": REVIEW_REASON,
                  "approved_total": {"type": "integer", "enum": [0, count]},
                  "summary": {"type": "string"}})

    def check(value):
        if not value["reason"].strip():
            return ["Give a reason for your decision."]
        if value["approve"]:
            if value["approved_total"] != count or not value["summary"].strip():
                return [f"Approval requires the count {count} and an updated summary."]
        elif value["approved_total"] or value["summary"].strip():
            return ["To decline, use zero for approved_total and leave summary empty."]
        return []

    try:
        decision = _call("membership_confirmation", preview, schema, check, directory, configuration)
    except InvalidReviewResponse:
        # A malformed approval cannot replace the final correction. Technical
        # interruptions still propagate through the ordinary recovery path.
        decision = None
    return {**counts, "decision": decision, "ordered_members_sha256": digest(members),
            "preview_sha256": digest(preview)}


def approval_matches(state):
    """Bind any count approval to its recorded decision, member order and summary."""
    if "approved_count_sha256" not in state:
        return True
    try:
        review = state["attempts"][-1]["count_review"]
        decision = review["decision"]
        return (
            state["approved_count_sha256"] == digest(review)
            and review["ordered_members_sha256"] == state["approved_membership_sha256"]
            and decision["approve"] is True
            and decision["approved_total"] == review["reached"]
            == state["response"]["additional_query_slices"][-1]["fill_to_distinct"]
            and decision["summary"] == state["response"]["summary"]
        )
    except (KeyError, IndexError, TypeError):
        return False
