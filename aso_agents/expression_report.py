"""Display recorded expression coverage without inferring selection or risk."""
from __future__ import annotations

import re
from collections.abc import Iterator


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _result(container, key: str) -> dict:
    results = _mapping(_mapping(container).get(key))
    return _mapping(_mapping(results.get("initial_filtering")).get("off_target_expression"))


def expression_records(goal, final) -> Iterator[tuple[str, dict]]:
    """Use the final receipt for each branch, falling back to the saved goal."""
    for key, label in (("tiling_results", "Steric"), ("gapmer_tiling_results", "Gapmer")):
        record = _result(final, key) or _result(goal, key)
        if not record:
            continue
        # Steric and gapmer results use different keys. A complete mapping
        # step can still leave expression unavailable in just one species.
        details = _mapping(record.get("expression_by_species")) or _mapping(record.get("by_species"))
        statuses = _mapping(record.get("status_by_species"))
        if not (details or statuses) or record.get("error"):
            yield label, record
        for species in dict.fromkeys([*details, *statuses]):
            name = str(species).strip()
            if not re.fullmatch(r"[\w .-]{1,80}", name):
                name = "unspecified species"
            item = _mapping(details.get(species))
            status = statuses.get(species)
            if status in ("expression_failed", "mapping_failed", "unavailable"):
                item = {**item, "status": status}
            elif not item:
                item = {"status": status}
            yield f"{label} ({name})", item


def expression_warning(scope: str, record: dict) -> str | None:
    """Return only a recorded limitation. Never copy a raw service exception."""
    error = str(record.get("error") or "").partition(":")[0].strip()
    status = record.get("status")
    if error or status in ("unavailable", "expression_failed", "mapping_failed", "failed", "partial"):
        if error == "off_target_expression_timeout":
            reason = " because the lookup timed out"
        elif error == "census_query_failed":
            reason = " because the CELLxGENE Census query failed"
        elif error == "cellxgene_census_not_available":
            reason = " because the CELLxGENE Census client was unavailable"
        elif status == "mapping_failed":
            reason = " because the preceding mapping step failed"
        else:
            reason = ""
        state = "incomplete" if status == "partial" else "unavailable"
        text = f"{scope} off-target expression was {state}{reason}."
    else:
        rows, measured = record.get("rows_processed"), record.get("rows_with_expression")
        if not (type(rows) is int and type(measured) is int and 0 <= measured < rows):
            return None
        text = f"{scope} off-target expression was recorded for {measured} of {rows} processed rows."
    return text + " Missing expression values do not indicate zero expression."


def expression_warnings(goal, final) -> list[str]:
    return [warning for scope, record in expression_records(goal, final)
            if (warning := expression_warning(scope, record))]


def with_expression_coverage(markdown: str, goal, final) -> str:
    """Keep limitations in the run summary, ahead of any attached panel."""
    if not markdown.strip():
        return markdown
    limits = [note for note in expression_warnings(goal, final) if note not in markdown]
    if not limits:
        return markdown
    return markdown + "\n\n## Off-target expression coverage\n\n" + "\n".join("- " + note for note in limits)
