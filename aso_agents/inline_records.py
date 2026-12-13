"""Recover a question about a labeled record pasted in the request.

A planner can turn a citation into an input file. Repair only an unambiguous
reference in a single, self-contained reading task. The ordinary semantic
review still checks the resulting task against the entire original request.
"""

import re
from pathlib import Path

_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}")
_ONLY = re.compile(
    r"(?:^|[.?!;,]\s*)(?:please\s+)?(?:use|using|from|based on|consult|consider|read)\s+only\s+"
    r"(?:the\s+)?(?:following|pasted|inline|supplied|provided|these|this)\s+"
    r"(?:reference\s+|evidence\s+)?(?:packets?|records?|rows?|notes?|table|excerpts?|evidence)\b",
    re.I,
)
# Exclude explicit restrictions from the search for additional operations.
_EXCLUSIONS = re.compile(
    r"(?:^|[.;!?])\s*no\s+[\w ,\-]{1,200}\s+(?:is|are)\s+"
    r"(?:requested|needed|required|allowed)(?=\s*(?:[.;!?]|$))",
    re.I,
)
_OPERATIONS = re.compile(
    r"\b(?:files?|folders?|directories|directory|artifacts?|attachments?|attached|uploads?|uploaded|"
    r"downloads?|paths?|local|disk|workbooks?|spreadsheets?|workspaces?|sheets?|reports?|"
    r"read from|open|load|previous run|earlier run|run|execute|execution|tools?|scripts?|code|python|"
    r"export\w*|save|write to|generate|create|plot|chart|rank\w*|sort\w*|filter\w*|"
    r"recalculate|calculate|compute|calculations?|design\w*|search|browse|csv|tsv|xlsx|json)\b"
    r"|(?<!\w)/|[\\~]|\w\.[a-z]{2,}\b",
    re.I,
)


def _records(text):
    """Accept a trailing block of labeled pipe or tab delimited records."""
    question, rows, folded = [], {}, set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        sep = "|" if "|" in line else "\t"
        cells = [value.strip() for value in line.strip("|").split(sep)]
        if len(cells) < 2 or not _KEY.fullmatch(cells[0]) or not any(cells[1:]):
            if rows:
                # A second instruction, partial row, or ambiguous block.
                return "", {}
            question.append(line)
            continue
        key = cells[0]
        if key.casefold() in folded:
            return "", {}
        folded.add(key.casefold())
        rows[key] = cells[1:]
    return " ".join(question), rows


def _has_file(path, resolve):
    try:
        return any(p.exists() or p.is_symlink() for p in (Path(path), resolve(path)))
    except (OSError, ValueError, RuntimeError):
        return True


def _record_ref(ref, rows, mentioned, resolve):
    if not isinstance(ref, dict) or set(ref) - {"artifact_type", "path", "label", "required"}:
        return False
    if ref.get("artifact_type") not in (
        "record",
        "inline_record",
        "packet_record",
        "reference_record",
        "reference_packet_record",
    ):
        return False
    raw = str(ref.get("path") or "").strip()
    key, separator, field = raw.partition("|")
    key = key.strip()
    if key not in mentioned:
        return False
    # Some planners copy a source label with the key. Accept only that exact
    # pair, with further content in the same row, never a free-form path.
    field = field.strip()
    if separator and (
        len(rows[key]) < 2
        or not field
        or field != rows[key][0]
        or field.startswith(("/", ".", "~"))
        or "\\" in field
        or ("/" in field and ":" not in field.split("/")[0])
        or ".." in field.split("/")
        or len(raw) > 240
        or _has_file(raw, resolve)
    ):
        return False
    return True


def normalize_inline_question(envelope, request_text, resolve):
    """Correct a private copy before validation. Leave ambiguous requests alone."""
    tasks = envelope.get("tasks")
    if (
        not isinstance(tasks, list)
        or len(tasks) != 1
        or not isinstance(tasks[0], dict)
        or envelope.get("request_mode") != "single_task"
        or envelope.get("workflow_name") != "analyze_artifact"
        or envelope.get("response_mode") != "answer"
        or not isinstance(request_text, str)
        or str(envelope.get("request_text") or "").strip() != request_text.strip()
        or any(
            envelope.get(k)
            for k in (
                "default_context",
                "task_dependencies",
                "blocked_tasks",
                "artifact_refs",
                "web_retrieval",
                "structured_goal",
                "provided_aso_files",
            )
        )
    ):
        return
    task = tasks[0]
    context = task.get("context")
    if (
        task.get("task_type") != "analyze_artifact"
        or task.get("depends_on")
        or task.get("artifact_refs")
        or not isinstance(context, dict)
        or set(context) - {"artifact_refs", "artifact_operation"}
        or context.get("artifact_operation") not in ("read_records", "rank_candidates")
    ):
        return
    for output in envelope.get("final_outputs") or []:
        if (
            not isinstance(output, dict)
            or set(output) - {"kind", "task_id", "label"}
            or _OPERATIONS.search(" ".join(str(output.get(k) or "") for k in ("kind", "label")))
        ):
            return
    question, rows = _records(request_text)
    if (
        not rows
        or not _ONLY.search(question)
        or "/" in question
        or _OPERATIONS.search(_EXCLUSIONS.sub(" ", question))
    ):
        return
    mentioned = rows.keys() & set(re.findall(r"[\w-]+", question))
    if not mentioned or any(_has_file(key, resolve) for key in mentioned):
        return
    refs = context.get("artifact_refs", [])
    if not isinstance(refs, list) or not all(_record_ref(ref, rows, mentioned, resolve) for ref in refs):
        return
    if not refs:
        # Without a typed pointer, require an ID rather than an accidental
        # match to a word in the question or a table header.
        if context["artifact_operation"] != "read_records" or not any(
            any(c.isdigit() for c in key) and any(c.isalpha() for c in key) for key in mentioned
        ):
            return

    task["task_type"] = envelope["workflow_name"] = "answer_question"
    task["context"] = {}
    envelope["requires_execution"] = False
    classes = envelope.get("request_classifications") or []
    envelope["request_classifications"] = list(
        dict.fromkeys(
            ["answer_question" if c == "analyze_artifact" else c for c in classes] + ["answer_question"]
        )
    )
    noun = "record" if len(mentioned) == 1 else "records"
    note = f"The request supplies the text of {noun} " + ", ".join(sorted(mentioned)) + "."
    envelope["assumptions"] = [*(envelope.get("assumptions") or []), note]


_ABSENT = re.compile(
    r"\b(?:no (?:declared )?(?:input|record|text|source|file)\b|"
    r"not (?:found|present|located|available)|(?:could not|cannot|unable to) (?:find|locate))",
    re.I,
)


def missing_marker_is_present(outcome, manifest, request):
    """Did a program quote a missing record prefix that is literally present?

    A mention of an ID alone says nothing about whether the requested data are
    present. Require an exact key and source field plus a nonempty third field.
    Never infer a calculation, an answer to a choice, or external file contents.
    """
    if (
        not isinstance(manifest, dict)
        or manifest.get("artifact_refs")
        or manifest.get("provided_input_files")
        or manifest.get("clarification_history")
        or not isinstance(request, str)
        or not request
        or manifest.get("request_text") != request
    ):
        return False
    reason = str(outcome.get("reason") or "")
    if not _ABSENT.search(reason):
        return False
    question, rows = _records(request)
    if not rows or not _ONLY.search(question):
        return False
    for quoted in re.findall(r"""["'“]([^\n"“”']{1,240})["'”]""", reason):
        fields = [v.strip() for v in re.split(r"[|\t]", quoted)]
        if len(fields) != 2 or not all(fields):
            continue
        key, source = fields
        actual = rows.get(key, [])
        if (
            actual
            and actual[0] == source
            and any(actual[1:])
            and quoted in request
            and key in re.findall(r"[\w-]+", question)
        ):
            return True
    return False
