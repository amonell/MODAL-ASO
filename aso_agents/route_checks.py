"""Account for a single pass through a splice route before any fallback or cap."""
from collections import Counter
from math import isfinite


# Mutually exclusive outcomes. A row that cannot pass due to missing evidence
# is different from one with a recorded violation, even when both are excluded.
OUTCOMES = (
    "shared_excluded",
    "primary_missing",
    "primary_below",
    "missing_only",
    "failed_only",
    "both",
    "eligible",
)


class RouteChecks:
    def __init__(self):
        self.counts = Counter()
        self.missing = Counter()
        self.exceeded = Counter()

    def primary_rejected(self, deletion, replacement):
        measured = any(value is not None and isfinite(value) for value in (deletion, replacement))
        self.counts["primary_below" if measured else "primary_missing"] += 1

    def check_required(self, reports):
        """Apply the existing fail-closed rule, recording which required checks blocked the row."""
        missing, exceeded = set(), set()
        for report in reports:
            if not report.get("required"):
                continue
            if report["passes"] is False:
                exceeded.add(report["label"])
            if report["passes"] is None or report["measurement_count"] < 2:
                missing.add(report["label"])
        self.missing.update(missing)
        self.exceeded.update(exceeded)
        if missing and exceeded:
            self.counts["both"] += 1
        elif missing:
            self.counts["missing_only"] += 1
        elif exceeded:
            self.counts["failed_only"] += 1
        else:
            self.counts["eligible"] += 1
        return not missing and not exceeded

    def result(self):
        counts = {key: self.counts[key] for key in OUTCOMES}
        return {
            **counts,
            "examined": sum(counts.values()),
            "primary_pass": sum(counts[k] for k in ("missing_only", "failed_only", "both", "eligible")),
            "required_sites_missing": dict(sorted(self.missing.items())),
            "required_sites_exceeded": dict(sorted(self.exceeded.items())),
        }


def checked_counts(route):
    """Validate the saved partition before quoting counts in a report."""
    data = route.get("threshold_checks")
    if (
        not isinstance(data, dict)
        or type(route.get("threshold_pass_count")) is not int
        or ("total_available" in route and type(route["total_available"]) is not int)
    ):
        return None
    if any(
        type(data.get(key)) is not int or data[key] < 0
        for key in (*OUTCOMES, "examined", "primary_pass")
    ):
        return None
    if (
        sum(data[key] for key in OUTCOMES) != data["examined"]
        or sum(data[k] for k in ("missing_only", "failed_only", "both", "eligible"))
        != data["primary_pass"]
        or data["eligible"] != route.get("threshold_pass_count")
        or data["examined"] != route.get("total_available", data["examined"])
    ):
        return None
    return data


def empty_route_reason(route):
    """Describe completed zero-yield routes without counting shared ASOs twice."""
    if route.get("count") != 0 or type(route.get("count")) is not int:
        return ""
    data = checked_counts(route)
    if not data or data["eligible"] or not data["examined"]:
        return ""
    passed = data["primary_pass"]

    def rows(key):
        n = data[key]
        return f"{n:,} row" + ("" if n == 1 else "s")

    summary = [
        f"Of {data['examined']:,} candidate rows, {passed:,} met the requested splice effect threshold."
        if data["examined"] > 1
        else "The only candidate met the requested splice effect threshold."
        if passed
        else "The single candidate did not pass the splice selection checks."
    ]
    if data["shared_excluded"]:
        summary.append(f"The shared-site check excluded {rows('shared_excluded')} before that test.")
    if data["primary_missing"]:
        summary.append(
            f"For {rows('primary_missing')}, the predictor returned no value for a required effect."
        )
    if data["primary_below"]:
        summary.append(
            f"The predicted change fell short of the requested effect in {rows('primary_below')}."
        )
    if passed:
        summary.append(
            "None passed all required preservation checks."
            if passed > 1
            else "The candidate that met the effect threshold did not pass all preservation checks."
        )
    if data["missing_only"]:
        summary.append(
            f"For {rows('missing_only')}, at least one required prediction was missing "
            "and no recorded change exceeded a preservation limit."
        )
    if data["failed_only"]:
        summary.append(
            f"For {rows('failed_only')}, the predictor showed a change outside a required limit."
        )
    if data["both"]:
        summary.append(
            f"For {rows('both')}, at least one prediction exceeded a limit and at least one was missing."
        )
    return " ".join(summary)


def no_panel_reason(summary):
    """Use the detailed counts for one complete route and keep multiple routes separate."""
    goals = summary.get("goals", []) if isinstance(summary, dict) else []
    if len(goals) == 1 and (reason := empty_route_reason(goals[0])):
        return reason
    if any(empty_route_reason(goal) for goal in goals):
        return (
            "No splice route produced an eligible panel. The report distinguishes missing predictions "
            "from changes predicted to exceed the requested limits."
        )
    return "The splice analysis returned no candidates that met all selection requirements."
