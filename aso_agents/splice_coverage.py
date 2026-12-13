"""Bind splice predictions to their original tile and count actual observations."""
import json

from .splice_prediction_records import METRICS, numeric_prediction


def align_results(rows, results):
    """Backend row indices are one-based. Legacy, complete vectors retain order."""
    if results and all(isinstance(r, dict) and 'row_index' not in r for r in results):
        if len(rows) != len(results):
            raise ValueError("splice_eval_ambiguous_row_alignment")
        return results
    indexed = {}
    for result in results:
        index = result.get('row_index') if isinstance(result, dict) else None
        if type(index) is not int or not 1 <= index <= len(rows) or index in indexed:
            raise ValueError("splice_eval_invalid_row_index")
        indexed[index] = result
    return [indexed.get(index, {'splice_eval_status': 'skipped_no_backend_result',
                                'splice_eval_skip_reason': 'backend_returned_no_result_for_input_row'})
            for index in range(1, len(rows) + 1)]


def measured_site(site):
    """Direction labels, absent observations and stored placeholders are not scores."""
    return (isinstance(site, dict)
            and site.get("evaluation_status") in (None, "", "evaluated")
            and any(numeric_prediction(site.get(key)) for key in METRICS))


def measured_row(row):
    status = str(row.get("splice_eval_status") or "").strip().lower()
    if status.startswith("skipped") or status in {"error", "failed", "unavailable"}:
        return False
    for key in ("delta_inclusion_deletion", "delta_inclusion_replacement"):
        if numeric_prediction(row.get(key)):
            return True
    sites = row.get("splice_site_deltas")
    if isinstance(sites, str):
        try:
            sites = json.loads(sites)
        except ValueError:
            sites = None
    if isinstance(sites, list) and sites:
        # An explicit absence in the original record takes precedence over
        # rounded display columns retained by older spreadsheet exports.
        return any(measured_site(site) for site in sites)
    if not row.get("delta_names"):
        return False
    from .splice_strategy_router_agent import _parse_site_metrics
    return any(numeric_prediction(metric[key]) for metric in _parse_site_metrics(row)
               for key in ("delta_deletion", "delta_replacement"))


def recorded_delta(row):
    """Handle older exports containing only numeric text without a site label."""
    if row.get("splice_site_deltas") or row.get("delta_names") or row.get("splice_eval_status"):
        return measured_row(row)
    from .splice_recommendations import finite_number
    for key in ("delta_inclusion_deletion", "delta_inclusion_replacement",
                "delta_deletion", "delta_replacement", "shared_context_delta"):
        value = row.get(key)
        values = value.split(",") if isinstance(value, str) else value if isinstance(value, list) else [value]
        if any(finite_number(item) is not None for item in values):
            return True
    return False
