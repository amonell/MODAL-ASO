"""Bind splice predictions to their original tile and count actual observations."""
from .splice_prediction_records import numeric_prediction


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


def measured_row(row):
    if str(row.get("splice_eval_status") or "").startswith("skipped"):
        return False
    for key in ("delta_inclusion_deletion", "delta_inclusion_replacement"):
        if numeric_prediction(row.get(key)):
            return True
    for site in row.get("splice_site_deltas") or []:
        if isinstance(site, dict) and site.get("evaluation_status") != "outside_evaluated_window":
            if any(numeric_prediction(value) for key, value in site.items() if key.startswith("delta_")):
                return True
    if row.get("delta_names"):
        from .splice_strategy_router_agent import _parse_site_metrics
        return any(numeric_prediction(metric[key]) for metric in _parse_site_metrics(row)
                   for key in ("delta_deletion", "delta_replacement"))
    return False
