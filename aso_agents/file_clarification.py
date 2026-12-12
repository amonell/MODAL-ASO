"""Separate a request for an inaccessible input from questions about its contents."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import re


# These fields can describe a submitted source. Output choices and other
# user decisions remain actionable even when the source cannot be inspected.
_SOURCE_FIELDS = frozenset({
    "evaluation_context_missing", "provided_asos_missing", "context.species",
    "context.structured_goal.species", "context.structured_goal.species_targets",
})


def compact_validation(summary):
    """Give the reviewer source availability without copying unrelated task context."""
    pending = {item["task_id"]: item["unavailable_input_paths"]
               for item in summary.get("clarification_queue") or [] if item.get("unavailable_input_paths")}
    tasks = {}
    fields = ("task_type", "status", "issues", "repairable_issues", "questions", "reason")
    entries = summary.get("tasks")
    if isinstance(entries, dict):
        for key, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            row = {field: deepcopy(entry.get(field)) for field in fields}
            if pending:
                row["depends_on"] = list(entry.get("depends_on") or [])
            if key in pending:
                row["unavailable_input_paths"] = list(pending[key])
            tasks[str(key)] = row
    return {
        "blocked_task_ids": deepcopy(summary.get("blocked_task_ids") or []),
        "orphan_blocked_task_ids": deepcopy(summary.get("orphan_blocked_task_ids") or []),
        "tasks": tasks,
    }


def _mentions(text, path):
    return re.search(r"(?<![\w./-])" + re.escape(path) + r"(?![\w/-]|\.\w)", text)


def deferred_source_questions(validation, request, retained, additional):
    """Return the indices of reviewer additions to revisit after file intake.

    The reviewer's original questions and the task graph stay intact. Only a
    confirmed request for every unavailable source can defer metadata. When a
    separate task could need the same field, leave all questions in place.
    """
    if not retained or not additional or validation.get("orphan_blocked_task_ids"):
        return set()
    tasks = validation.get("tasks", {})
    waiting = {key for key, row in tasks.items() if row.get("unavailable_input_paths")
               and row["status"] == "blocked" and row["issues"] == ["artifact_refs_unavailable"]
               and not row["repairable_issues"]}
    if not waiting:
        return set()
    for key, row in tasks.items():
        if key in waiting:
            continue
        deps = row.get("depends_on")
        if not (row["task_type"] == "build_composite_report" and row["status"] == "runnable"
                and deps and set(deps) <= waiting):
            return set()

    paths = {path for key in waiting for path in tasks[key]["unavailable_input_paths"]}
    counts = Counter(Path(path).name for path in paths)
    asked = "\n".join(retained)
    for path in paths:
        name = Path(path).name
        if not name or not _mentions(request, path):
            return set()
        if not _mentions(asked, path) and not (counts[name] == 1 and _mentions(asked, name)):
            return set()
    return {i for i, question in enumerate(additional) if question["missing_field"] in _SOURCE_FIELDS}
