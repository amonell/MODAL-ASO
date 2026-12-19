"""Keep the scope of a check beside its result after source-page review."""
import json
import re

_CONTEXT = r"/contexts/(?:0|[1-9][0-9]*)"
_SITE = re.compile(_CONTEXT + r"(?:/(?:safeguard_report|candidate_assessment/splice_safeguards/reports"
                   r"|source_annotations/primary_targets)/(?:0|[1-9][0-9]*))?")
_EFFECT = re.compile(_CONTEXT + r"/selected_effect_evidence/(?:0|[1-9][0-9]*)")
_EFFECT_FIELDS = {"label", "prediction/direction", "prediction/values", "prediction/state",
                  "prediction/expected_count", "prediction/observed_count"}
_MEASURES = {"values", "delta_deletion", "delta_replacement", "max_abs_delta", "max_increase",
             "max_decrease", "direction", "passes_threshold"}
_ROW = re.compile(_CONTEXT + r"(?:/source_annotations)?")
_SEARCH = re.compile(_CONTEXT + r"/candidate_assessment/off_target")
_INVENTORY = re.compile(_CONTEXT + r"/(?:source_annotations/)?repeat_inventory_evidence")
_SCAN = re.compile(_CONTEXT + r"/(?:candidate_assessment/|source_annotations/)?cryptic_splice_evidence(?:/.*)?")
_COVERAGE = {"repeat_risk_class", "repeat_risk_reason", "repeat_inventory_status",
             "off_target_positions_truncated", "off_target_position_preview_limit"}
_SITE_FLAGS = {"conflict_between_objectives", "shared_with_beneficial", "unbounded_directions"}
_IDENTIFIERS = {"site_label", "route_label", "label", "site_kind", "position", "selected_site_kind",
                "selected_site_position", "selected_site_chrom", "selected_site_strand"}
_CHECK = _SITE_FLAGS | _IDENTIFIERS | {"required", "passes", "status", "assessment_scope", "route_interpretation",
                                      "measurement_count", "monitoring_purpose"}
_SCORES = {"off_target_weighted_risk_score", "off_target_expression_weighted_risk", "off_target_0mm_genes"}
_COUNTS = {"status", "search_status", "unit", "counts_by_mismatch", "mismatch_budget",
           "incomplete_reasons", "expression_weighted_risk"}

GUIDE = (
    "comparison_context records which checks accompanied the page nominations at their original paths. "
    "Keep each selected site and each monitored site separate. A shared site can pass the configured "
    "bounds. A pass says nothing about unbounded directions or preservation of a whole transcript. "
    "site_changes lists original paths, signed observations and limits by candidate in source_page_reviews. "
    "Use the original source paths for these facts. The selected site's "
    "two prediction values refer to deletion and replacement in order. A donor or acceptor score "
    "does not measure exon inclusion. Report opposing signs and keep missing scores unmeasured. "
    "Off_target_weighted_risk_score weights sequence matches. Only a separate expression field reports "
    "expression weighting. Exact gene labels and counts of matching locations can differ. Resolve "
    "disagreements using the original records. Leave conflicting values unresolved. "
    "search_limits separates repeat assessment and the displayed positions from search counts. "
    "splice_scans gives the recorded scope and results for each perturbation. A predicted gain "
    "in a scan is a flag for review. It cannot establish use of a new junction. "
    "see_source_pages means the complete group could not be repeated here. Use any displayed excerpt "
    "only within its stated scope. An absent field gives no result."
)


def comparison_context(facts, selected):
    """Return the nominated evidence plus complete groups of traceable source fields.

    Keep both representations when the raw and normalized records differ.
    The existing page comparison budget bounds each supplemental group.
    Oversized groups cannot displace a nomination or favor just one site.
    """
    from .shortlist_paging import COMPARISON_CHARACTERS

    sites, matches, screens = set(), {}, set()
    effects, measured = set(), set()
    limits, scans = {}, {}
    for path, value in facts.items():
        record, _, field = path.rpartition("/")
        if field == "label" and _EFFECT.fullmatch(record):
            effects.add(record)
        elif field in _MEASURES and _SITE.fullmatch(record) and not _ROW.fullmatch(record):
            measured.add(record)
        if (field in _COVERAGE and _ROW.fullmatch(record)) or _INVENTORY.fullmatch(record):
            limits[path] = value
        elif _SCAN.fullmatch(record):
            scans[path] = value
        elif field in _SITE_FLAGS and _SITE.fullmatch(record):
            sites.add(record)
        elif field.lower() in _SCORES and _ROW.fullmatch(record):
            matches[path] = value
        elif field == "0mm" and record.endswith("/source_annotations/Off_target_genes_by_mismatch"):
            if _ROW.fullmatch(record.rsplit("/", 1)[0]):
                matches[path] = value
        elif field in _COUNTS and _SEARCH.fullmatch(record):
            screens.add(record)
    if not any((sites, matches, screens, limits, scans, effects, measured)):
        return selected, {}, {}

    def group(roots, fields):
        return {key: facts[key] for root in sorted(roots) for name in sorted(fields)
                if (key := root + "/" + name) in facts}

    matches.update(group(screens, _COUNTS))
    changes = group(effects, _EFFECT_FIELDS)
    changes.update(group(measured, _MEASURES | {"label", "site_label", "measurement_count", "status"}))
    result, coverage = dict(selected), {}
    for name, fields in (("site_checks", group(sites, _CHECK)), ("match_checks", matches),
                         ("search_limits", limits), ("splice_scans", scans), ("site_changes", changes)):
        if not fields:
            continue
        # Never replace a nominated slice with a full value or vice versa.
        if (len(json.dumps(fields, ensure_ascii=False, separators=(",", ":"))) > COMPARISON_CHARACTERS
                or any(k in selected and selected[k] is not v and
                       json.dumps(selected[k], sort_keys=True) != json.dumps(v, sort_keys=True)
                       for k, v in fields.items())):
            coverage[name] = "see_source_pages"
            continue
        coverage[name] = "included"
        if name == "site_changes":
            # Keep the display separate. A new column would reassign the
            # writer's citation IDs and change which cells are available.
            continue
        for key, value in fields.items():
            result.setdefault(key, value)
    return result, coverage, changes if coverage.get("site_changes") == "included" else {}
