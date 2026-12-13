"""Track exactly which scored rows have measurements at each site.

For an automatic directional proposal repeated over disjoint rows, the
reviewer may confirm the same policy for an explicit list of primary sites.
The list is lossless. Any exception requires individual review.
"""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


class MeasurementCoverage:
    def __init__(self):
        self.labels = set()
        self.rows = defaultdict(set)

    def add(self, index, metrics, *, skipped=False):
        for item in metrics:
            label = item.get("label")
            if not label:
                continue
            self.labels.add(label)
            # A partial measurement or a measured zero is enough to require
            # separate consideration. A label with no score is not a reading.
            if not skipped and any(
                type(x) in (int, float) and math.isfinite(x)
                for x in (item.get("delta_deletion"), item.get("delta_replacement"))
            ):
                self.rows[label].add(index)

    @classmethod
    def from_table(cls, path):
        from .saved_table import scan
        from .splice_strategy_router_agent import _parse_site_metrics

        result = cls()

        def visit(index, row):
            result.add(
                index,
                _parse_site_metrics(row),
                skipped=str(row.get("splice_eval_status") or "").startswith("skipped"),
            )

        scan(Path(path), visit)
        return result

    def disjoint(self, first, second):
        left, right = self.rows.get(first), self.rows.get(second)
        return bool(left and right and left.isdisjoint(right))


_VARYING = ("label", "position", "exon_indices")


def _proposal(case, coverage):
    if (
        case["proposal_reason"] != "reciprocal_directional_guard"
        or case["proposed_policy"] not in ("limit_decrease", "limit_increase")
        or case["locked"]
        or case["required"]
        or case["paired_exon"]
        or case["explicit_bounds"]
        or not case["physical_identity_available"]
        or not coverage.disjoint(case["primary_label"], case["candidate_label"])
    ):
        return None
    for site in (case["primary"], case["candidate"]):
        scope = site.get("reference_scope")
        kind = site.get("site") or site.get("site_kind")
        if (
            site.get("objective_membership_complete") is not True
            or not isinstance(scope, dict)
            or not scope.get("compared_transcript_ids")
            or scope.get("unresolved_transcript_ids")
            or site.get("monitoring_purpose") == "preservation"
            or site.get("label") != f"{kind}@{site.get('position')}"
            or (site.get("decision_direction") or site.get("delta_direction"))
            not in ("increase", "decrease")
            or site.get("preserved_isoforms")
            or site.get("conflict_between_objectives")
            or site.get("unresolved_objective_transcript_ids")
        ):
            return None
    primary = case["primary"]
    if (
        primary.get("label") != case["primary_label"]
        or type(primary.get("position")) is not int
        or case["candidate"].get("label") != case["candidate_label"]
    ):
        return None
    common = {k: v for k, v in case.items() if k not in ("case_id", "primary", "primary_label")}
    common["shared_primary_fields"] = {k: v for k, v in primary.items() if k not in _VARYING}
    entry = {k: primary[k] for k in _VARYING if k in primary}
    entry["case_id"] = case["case_id"]
    return common, entry


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def grouped_proposals(cases, coverage, context, limit):
    """Keep all jointly measured, locked, paired or ambiguous checks separate."""
    if not coverage or len(cases) < 4:
        return []
    groups = {}
    for case in cases:
        pair = _proposal(case, coverage)
        if not pair:
            continue
        common, entry = pair
        groups.setdefault(_key(common), {**common, "primary_sites": []})["primary_sites"].append(entry)
    result = []

    def emit(group):
        items = group["primary_sites"]
        if len(items) < 4 or len({m["label"] for m in items}) != len(items):
            return
        group_id = "group-" + hashlib.sha256(_key(group).encode()).hexdigest()[:24]
        packet = {**group, "case_id": group_id}
        if len(json.dumps({"context": context, "cases": [packet]})) > limit:
            middle = len(items) // 2
            emit({**group, "primary_sites": items[:middle]})
            emit({**group, "primary_sites": items[middle:]})
        else:
            result.append(deepcopy(packet))

    for group in groups.values():
        emit(group)
    return result


def expand_confirmation(proposal, decision):
    """Each application retains its original ID and the common decision's ID."""
    if (
        decision.get("covers_all_primary_sites") is not True
        or decision.get("case_id") != proposal["case_id"]
        or decision.get("candidate_label") != proposal["candidate_label"]
        or decision.get("policy") != proposal["proposed_policy"]
    ):
        return {}
    return {
        site["case_id"]: {
            **decision,
            "case_id": site["case_id"],
            "shared_review_id": proposal["case_id"],
            "joint_measurement_status": "no_common_row",
        }
        for site in proposal["primary_sites"]
    }


def shared_review_summary(audit):
    """Expose review scope without copying full site lists into the report."""
    review = audit.get("model_review") if isinstance(audit, dict) else None
    shared = review.get("shared_policy_review") if isinstance(review, dict) else None
    if not isinstance(shared, dict) or not shared.get("groups"):
        return {}
    return {
        "shared_policy_review": {
            "confirmed_groups": shared["confirmed_groups"],
            "confirmed_pairs": shared["confirmed_pairs"],
            "case_count": review["case_count"],
            "reviewed_count": review["reviewed_count"],
        }
    }
