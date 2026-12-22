"""Keep the number of predictions distinct from support for a specified change."""

from .splice_recommendations import finite_number

_CONFLICT = "Invalid or conflicting prediction counts. Effects are unavailable."


def _count(value):
    n = finite_number(value)
    return int(n) if n is not None and n >= 0 and n.is_integer() else None


def _magnitude(value):
    n = finite_number(value)
    return n if n is not None and n >= 0 else None


def measurements(entry):
    """Read either saved count name. Never fill a directional quantity with an unsigned one."""
    supplied = [entry.get(k) for k in ("measurement_count", "observed_support")
                if entry.get(k) not in (None, "")]
    counts = {_count(v) for v in supplied}
    total = next(iter(counts)) if len(counts) == 1 else None
    result = {"measurement_count": total, "observed_support": total,
              "candidate_count_assessed": _count(entry.get("candidate_count_assessed"))}
    rows = result["candidate_count_assessed"]
    if (supplied and total is None) or (total is not None and rows is not None and total > rows):
        result.update(measurement_count=None, observed_support=None)
        result["measurement_notice"] = _CONFLICT
        return result
    if total == 0:
        result["measurement_notice"] = "No recorded prediction at this site."
        return result
    sides = ("directional", "opposite")
    support_counts = {f"observed_{side}_support": _count(entry.get(f"observed_{side}_support")) for side in sides}
    if entry.get("measurement_notice") == _CONFLICT or (
            total and sum(n or 0 for n in support_counts.values()) > total):
        result["measurement_notice"] = _CONFLICT
        return result
    for side in sides:
        key = f"observed_{side}_support"
        support = support_counts[key]
        if support is None and entry.get(key) not in (None, ""):
            continue
        result[key] = support
        delta = f"observed_{side}_max_delta"
        peak = _magnitude(entry.get(delta))
        # Older files sometimes have a positive count in one direction only.
        # A zero without a measurement count is not evidence for a flat response.
        if total or support:
            if support is None or peak is None or (support > 0) == (peak > 0):
                result[delta] = peak
    if total:
        result["observed_max_abs_delta"] = _magnitude(entry.get("observed_max_abs_delta"))
        result["observed_mean_effect"] = finite_number(entry.get("observed_mean_effect"))
    return result


def measured_fields(entry):
    """For short JSON reports, keep real zeros and leave absent values out."""
    values = measurements(entry)
    # Preserve the existing input order in the message sent to the ranker.
    keys = ("observed_max_abs_delta", "observed_directional_max_delta", "observed_opposite_max_delta",
            "observed_mean_effect", "observed_support", "measurement_count", "candidate_count_assessed",
            "observed_directional_support", "observed_opposite_support", "measurement_notice")
    return {key: values[key] for key in keys if values.get(key) is not None}


def directional_evidence(entry):
    """Automatic additions require evidence specific to the planned direction."""
    values = measurements(entry)
    peak = values.get("observed_directional_max_delta")
    support = values.get("observed_directional_support")
    if peak and support:
        return peak, support
    return None


def review_note(entry):
    """Keep an explicit review request visible even where no predictions were saved."""
    values = measurements(entry)
    if values.get("measurement_notice"):
        return values["measurement_notice"]
    total = values["measurement_count"]
    supporting = values.get("observed_directional_support")
    if not total or supporting is None:
        return "The number of predictions supporting the planned change is unavailable."
    return f"{supporting:,} of {total:,} recorded predictions supported the planned direction of change."


def measurement_summary(entry):
    """State what the recorded counts refer to in the single-approach viewer."""
    values = measurements(entry)
    if values.get("measurement_notice"):
        return values["measurement_notice"]
    total = values["measurement_count"]
    if not total:
        return ""
    rows = values["candidate_count_assessed"]
    text = f"Predictions recorded for {total:,}" + (f" of {rows:,}" if rows is not None else "")
    text += " input row." if (rows if rows is not None else total) == 1 else " input rows."
    toward = values.get("observed_directional_support")
    if toward is not None:
        text += f" Of these, {toward:,} supported the planned change."
    a = values.get("observed_directional_max_delta")
    b = values.get("observed_opposite_max_delta")
    if a is not None and b is not None:
        text += f" The largest predicted changes were {a:.4g} in the planned direction and {b:.4g} in the opposite direction."
    return text


def route_report_fields(goal, *, include_details):
    """Keep the shared fields in report order, including measured zeroes."""
    from .route_attribution import DECISION_FIELDS

    fields = (
        'rank', 'goal_label', 'primary_effect', 'rationale', 'ranking_confidence',
        'ranking_option_count', 'ranking_evidence_basis', 'ranking_model', *DECISION_FIELDS,
        'routing_selection_source', 'count', 'threshold_used', 'output_path', 'csv_path',
        'excel_path', 'job_id', 'job_label', 'job_output_dir', 'job_summary_path', 'notes',
        'csv_error', 'selection_mode', 'threshold_pass_count', 'threshold_checks',
        'fallback_selection_used', 'fallback_positive_count', 'warning',
    )
    if not include_details:
        detail_fields = {
            'ranking_option_count', 'ranking_evidence_basis', 'job_output_dir', 'job_summary_path',
            'csv_error', 'threshold_checks',
        }
        fields = (key for key in fields if key not in detail_fields)
    compact = {key: goal[key] for key in fields if goal.get(key) not in (None, "", [], {})}
    compact.update(measured_fields(goal))
    return compact
