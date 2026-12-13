"""Locate literal feature names in the caller's own words for review.

A mention can also be a negation. A missing match can reflect an abbreviation.
Neither is a decision about what the user intends or what the evidence supports.
"""

import re


def _fold(text):
    return " ".join(text.casefold().split()) if isinstance(text, str) else ""


def _rows(node, field, pointer):
    rows = node.get(field) if isinstance(node, dict) else None
    if isinstance(rows, list):
        for i, row in enumerate(rows):
            if isinstance(row, dict):
                yield row, f"{pointer}/{field}/{i}"


def _names(node, pointer):
    if isinstance(node, dict):
        value = _fold(node.get("feature_name"))
        if value:
            yield f"{pointer}/feature_name", value


def _goal_names(goal, pointer):
    """Limit matches to proposed fields, excluding arbitrary data rows and attachments."""
    def rows():
        yield from _rows(goal, "region_constraints", pointer)
        yield from _rows(goal, "evaluation_targets", pointer)
        for program, root in _rows(goal, "design_programs", pointer):
            yield from _rows(program, "region_constraints", root)

    for entry, path in rows():
        yield from _names(entry, path)
        yield from _names(entry.get("splice_relative_window"), path + "/splice_relative_window")


def _mentions(names, words):
    names = list(names)
    if not names:
        return {}
    sources = [(key, _fold(text)) for key, text in words]
    result = {}
    matches = {}
    for pointer, name in names:
        if name not in matches:
            pattern = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)")
            matches[name] = [key for key, text in sources if pattern.search(text)]
        result[pointer] = list(matches[name])
    return result


def draft_mentions(audit):
    """Restrict the display to the current design task and its editable scope."""
    tasks = audit["current_request_envelope"].get("tasks") or []
    scopes = audit.get("semantic_scope_pointers") or []

    def names():
        for location in audit["design_goal_locations"]:
            task = tasks[location["task_index"]]
            if not isinstance(task.get("context"), dict):
                continue
            goal = task["context"].get("structured_goal")
            for path, name in _goal_names(goal, location["json_pointer"]):
                if not scopes or any(path == scope or path.startswith(scope + "/") for scope in scopes):
                    yield path, name

    return _mentions(names(), (
        (source["evidence_id"], source.get("text")) for source in audit["evidence_sources"]
        if isinstance(source, dict) and source.get("kind") in {"user_request", "clarification_answer"}
        and source.get("evidence_id") and source.get("answer_source") != "controller"
    ))


def review_mentions(request, replies, records):
    words = [("request", request)]
    words.extend((f"clarification.{i}.answer", reply["answer"]) for i, reply in enumerate(replies))
    names = (item for i, row in enumerate(records)
             for item in _names(row.get("requested_target"), f"/materialization_records/{i}/requested_target"))
    return _mentions(names, words)


def feature_question_context(payload, review):
    """Explain the origin of plan labels without claiming the user chose them."""
    context = "We could not verify that the proposed location matches the intended feature."
    affected = review.get("contradiction_record_indexes") or []
    mentions = payload.get("feature_name_mentions") or {}
    for i in range(len(payload.get("materialization_records") or [])):
        if i not in affected:
            continue
        pointer = f"/materialization_records/{i}/requested_target/feature_name"
        if mentions.get(pointer) == []:
            return (
                context + " We did not find the exact name from the plan in your request or "
                "replies. It may be an alias or come from an input file."
            )
    return context
