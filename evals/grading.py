"""Grade the delivered files, the controller's terminal state and the recorded answer."""

from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from zipfile import BadZipFile

from aso_agents.artifact_io import file_sha256, json_sha256
from aso_agents.provider_recovery import BATCH_SPENDING_STOPS
from aso_agents.review_limits import REASONS as REVIEW_PAUSE_REASONS
from aso_agents.run_layout import resolve_run_file
from consistency_sandbox.compare_runs import local_output, read_object
from .suite import delivery, input_names, render


def under(path, directory):
    if path is None or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"Evidence outside the attempt: {path}")
    return path


def normalized_row(row, numeric):
    values = []
    for value, is_numeric in zip(row, numeric, strict=True):
        if value is None or value == "":
            values.append(None)
        elif is_numeric:
            if isinstance(value, bool):
                raise ValueError("Expected a number, observed a boolean")
            number = Decimal(str(value).strip())
            if not number.is_finite():
                raise ValueError(f"Non-finite value {value!r}")
            values.append(number)
        else:
            values.append(str(value).strip())
    return tuple(values)


def delivered_rows(path, columns):
    if path.suffix == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            tables = []
            for sheet in workbook:
                if sheet.sheet_state != "visible":
                    continue
                iterator = sheet.values
                header = next(iterator, ())
                if Counter(header) == Counter(columns):
                    tables.append((header, list(iterator)))
            if len(tables) != 1:
                raise ValueError(f"Expected one visible sheet with columns {columns}, found {len(tables)}")
            header, rows = tables[0]
        finally:
            workbook.close()
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            rows = list(reader)
    if Counter(header) != Counter(columns):
        raise ValueError(f"Expected columns {columns}, observed {list(header)}")
    if any(len(row) != len(header) for row in rows):
        raise ValueError("A delivered row has the wrong number of cells")
    order = [header.index(column) for column in columns]
    return [[row[i] for i in order] for row in rows]


def numeric_columns(gold):
    return [any(type(row[i]) in (float, int) for row in gold["rows"]) for i in range(len(gold["columns"]))]


def check_table(path, gold):
    expected = gold["rows"]
    rows = delivered_rows(path, gold["columns"])
    numeric = numeric_columns(gold)
    actual_rows = Counter(normalized_row(row, numeric) for row in rows)
    expected_rows = Counter(normalized_row(row, numeric) for row in expected)
    if actual_rows == expected_rows:
        return []
    return [
        f"Missing rows: {dict(expected_rows - actual_rows)}",
        f"Unexpected rows: {dict(actual_rows - expected_rows)}",
    ]


def check_text(text, gold, *, source_name=None):
    clean = text.replace("*", "").replace("`", "").replace("\u00a0", " ")
    variants = [clean]
    if source_name:
        # A label may cite its sole input just before the value. Keep the
        # original as evidence, and check contradictions in both forms.
        qualifier = rf"[ \t]+(?i:in|from)[ \t]+(?:inputs/)?{re.escape(source_name)}(?=[ \t]*[:=])"
        plain = re.sub(qualifier, "", clean)
        if plain != clean:
            variants.append(plain)

    def matches(pattern):
        return any(re.search(pattern, variant, re.I) for variant in variants)

    issues = [
        f"Missing expected answer evidence: {p}" for p in gold["require"] if not matches(p)
    ]
    return issues + [
        f"Contradictory answer evidence: {p}" for p in gold.get("reject", []) if matches(p)
    ]


def answer_parts(run, report, source):
    """Use the delivered report for completeness and check a distinct summary too."""
    body = report.read_text(encoding="utf-8")
    answer = resolve_run_file(run, "answer_question.json")
    if answer and answer.is_file():
        content = read_object(source(answer))
        summary = content.get("answer_summary")
        if summary is not None and not isinstance(summary, str):
            raise ValueError("Answer summary must be text")
        if summary and summary.strip() not in body:
            return body, summary
    return body, ""


def answer_text(run, report, source):
    body, summary = answer_parts(run, report, source)
    return f"Answer summary\n{summary}\n\nDelivered report\n{body}" if summary else body


def program_matches(program, expected):
    for field, value in expected.items():
        observed = program.get(field)
        # The goal contract permits both strings and integers for exon names.
        # Compare their literal spellings without rounding or stripping suffixes.
        if field == "exon_label" and type(value) in (str, int) and type(observed) in (str, int):
            if str(observed) == str(value):
                continue
        if type(observed) is not type(value) or observed != value:
            return False
    return True


def check_confirmed_exon(goal, gold):
    """Compare the delivered scope to the user's recorded choice, without a reference lookup."""
    from aso_agents.exon_nomenclature_context import resolved_exon_requests

    expected = gold.get("confirmed_exon")
    if not expected:
        return []
    rule = goal.get("transcript_rule_resolution") or {}
    numbering = rule.get("numbering_instruction") or {}
    answer = numbering.get("ordinal_confirmation") or {}
    if (numbering.get("transcript") != expected["transcript"]
            or answer.get("ordinal") != expected["ordinal"] or not answer.get("quote")):
        return ["Missing or inconsistent record of the confirmed transcript position"]
    features = [r for r in resolved_exon_requests(goal)
                if program_matches({"exon_label": r.get("requested_exon_label")},
                                   {"exon_label": gold["program"]["exon_label"]})]
    if not any(r["request_path"].startswith("/design_programs/") for r in features):
        return ["Missing the confirmed exon in the design program"]
    for group in ("design_programs", "evaluation_targets", "splice_isoform_objectives"):
        for node in goal.get(group) or []:
            if (program_matches(node, {"exon_label": gold["program"]["exon_label"]})
                    and node.get("exon_index") is not None and node["exon_index"] != expected["ordinal"]):
                return ["A saved target still carries a different transcript position"]
    for item in features:
        if (item.get("reference_transcript_id") != expected["transcript"]
                or item.get("resolved_transcript_ordinal") != expected["ordinal"]
                or any(item.get(k) != expected[k] for k in ("chrom", "start", "end"))):
            return ["A resolved feature does not match the confirmed exon interval"]
    return []


def check_confirmed_review(run, report, gold, source):
    """Audit the target that reached the splice reviewer and the delivered location."""
    expected = gold.get("confirmed_exon")
    if not expected:
        return []
    ordinal, transcript = expected["ordinal"], expected["transcript"]
    interval = f"{expected['chrom']}:{expected['start']}-{expected['end']}"
    text = report.read_text(encoding="utf-8").replace("–", "-")
    issues = []
    if not any(f"ordinal {ordinal} on {transcript} " in line and interval + "," in line
               for line in text.splitlines() if "user confirmed transcript" in line):
        issues.append("The report did not identify the confirmed ordinal, transcript and physical interval together")
    found = False
    for path in sorted((run / "artifacts" / "design").glob("**/strategy_router_debug/deterministic_plan.atomic.json")):
        record = read_object(source(under(path, run)))
        review = (record.get("safeguard_selection_audit") or {}).get("model_review") or {}
        context = review.get("context") or {}
        for objective in context.get("exon_objectives") or []:
            identity = objective.get("identity") or {}
            if not program_matches({"exon_label": identity.get("requested_exon_label")},
                                   {"exon_label": gold["program"]["exon_label"]}):
                continue
            found = True
            if (objective.get("status") != "resolved"
                    or identity.get("resolved_transcript_ordinal") != ordinal
                    or identity.get("reference_transcript_id") != transcript
                    or any(identity.get(k) != expected[k] for k in ("chrom", "start", "end"))):
                issues.append("Splice review used an unresolved or different exon from the user-confirmed feature")
    if not found:
        issues.append("Missing splice review evidence for the confirmed exon")
    return issues


def native_sources(run, panel):
    from .panel_evidence import verified_sources

    path = under(resolve_run_file(run, "candidate_assessments.json"), run)
    return verified_sources(path, panel)


def check_native(run, gold):
    from aso_molecule import validate_molecule_record

    goal = read_object(under(resolve_run_file(run, "structured_goal.json"), run))
    panel = read_object(under(resolve_run_file(run, "recommended_shortlist.json"), run))
    issues = [
        f"Expected {field}={value!r}, observed {goal.get(field)!r}"
        for field, value in gold["goal"].items()
        if goal.get(field) != value
    ]
    issues.extend(check_confirmed_exon(goal, gold))
    programs = goal.get("design_programs") or []
    if not any(program_matches(p, gold["program"]) for p in programs):
        issues.append(f"No program met the requested scope {gold['program']}")
    if (panel.get("review") or {}).get("status") != "completed":
        issues.append("Independent shortlist review did not complete")
    records = panel.get("records")
    if (
        not isinstance(records, list)
        or len(records) != gold["panel_count"]
        or panel.get("count") != len(records)
    ):
        return issues + [f"Expected {gold['panel_count']} reviewed records"]
    identities = set()
    chemistry = {"moe_ps": ("steric-hindrance", "PS"), "pmo": ("steric-pmo", "PHOSPHORODIAMIDATE")}
    architecture, backbone = chemistry[gold["chemistry"]]
    for index, row in enumerate(records, 1):
        try:
            molecule = validate_molecule_record(row.get("molecule_specification"))
            sequence = molecule["antisense_5to3"]
            key = row.get("molecule_identity")
            if (
                row.get("recommendation_order") != index
                or not isinstance(key, list)
                or len(key) != 2
                or key[0] != sequence
                or not key[1]
            ):
                issues.append(f"Recommendation {index} has a missing or inconsistent identity or order")
            if (
                len(sequence) != gold["program"]["length"]
                or molecule["architecture"] != architecture
                or set(molecule["linkages_5to3"]) != {backbone}
                or row.get("antisense_5to3") != sequence
            ):
                issues.append(f"Recommendation {index} violates the length or chemistry contract")
            identities.add(molecule["physical_molecule_sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"Recommendation {index} has no valid molecule record: {exc}")
    if len(identities) != len(records):
        issues.append("Reviewed identities are missing or repeated")
    if not issues:
        try:
            native_sources(run, panel)
        except (OSError, ValueError) as exc:
            issues.append(f"Unverified shortlist citations: {exc}")
    return issues


def grade_attempt(case, directory, hashes):
    """Directory contains only one attempt. Regrade from the native evidence each time."""
    directory = directory.resolve()
    workspace = directory / "work"
    evidence = []
    issues = []
    inputs_verified = False

    def source(path):
        path = under(path, directory)
        if not path.is_file():
            raise ValueError(f"Missing evidence: {path.relative_to(directory)}")
        evidence.append(path.relative_to(directory).as_posix())
        return path

    capture_file = directory / "capture.json"
    if not capture_file.is_file():
        return {
            "status": "missing",
            "issues": ["No finished attempt"],
            "evidence": [],
            "inputs_verified": False,
        }
    try:
        capture = read_object(source(capture_file))
        if capture.get("case") != case["id"] or capture.get("mode") != "live":
            raise ValueError("Capture does not identify this live case")
        original = Path(capture["workspace_at_start"])
        if source(directory / "prompt.txt").read_text(encoding="utf-8") != render(
            case["request"], case, original
        ):
            issues.append("Prompt differs from the versioned request")
        for name in input_names(case):
            path = under(workspace / "inputs" / name, directory)
            if name in case.get("missing", []):
                if path.exists():
                    issues.append(f"The absent input {name} appeared during the attempt")
            elif file_sha256(source(path)) != hashes[name]:
                issues.append(f"Fixture changed: {name}")
        inputs_verified = not issues
        if inputs_verified and capture.get("timed_out") is True:
            if capture.get("result_on_timeout") or (directory / "result.json").exists():
                return {
                    "status": "error",
                    "issues": ["Trial reached its wall time after writing result.json. "
                               "Inspect the saved answer and exit record before proceeding."],
                    "evidence": evidence, "inputs_verified": True,
                }
            return {
                "status": "interrupted", "reason": "trial_timeout",
                "issues": ["Trial reached its configured wall time"],
                "evidence": evidence, "inputs_verified": True,
            }
        if inputs_verified and capture.get("exit_code") == 75 and capture.get("interruption_sha256"):
            result = read_object(source(directory / "result.json"))
            detail = result.get("interruption")
            review_pause = (isinstance(detail, dict) and detail.get("kind") == "review_pause"
                            and isinstance(detail.get("reason"), str)
                            and detail["reason"] in REVIEW_PAUSE_REASONS)
            if (result.get("status") != "interrupted" or not isinstance(detail, dict)
                    or (not review_pause and detail.get("kind") != "provider_interruption")
                    or not isinstance(detail.get("reason"), str)
                    or not re.fullmatch(r"[a-z_]{1,64}", detail["reason"])
                    or json_sha256(result) != capture["interruption_sha256"]):
                raise ValueError("Unverified provider interruption receipt")
            return {
                "status": "interrupted", "reason": detail["reason"],
                "pause_batch": detail.get("pause_batch") is True or detail["reason"] in BATCH_SPENDING_STOPS,
                "issues": [("Review paused (" if review_pause else "Provider interruption (") + detail["reason"] + ")"],
                "evidence": evidence, "inputs_verified": True,
            }
        if capture.get("timed_out") or type(capture.get("exit_code")) is not int or capture["exit_code"] != 0:
            return {
                "status": "error",
                "issues": issues
                + [f"Process exit {capture.get('exit_code')}, timeout={capture.get('timed_out')}"],
                "evidence": evidence,
                "inputs_verified": inputs_verified,
            }
        result = read_object(source(directory / "result.json"))
        status = result.get("status")
        gold = case["gold"]
        if status not in ({"needs_user_input"} if gold["type"] == "pause" else {"completed", "run_complete"}):
            issues.append(f"Unexpected terminal status: {status!r}")
        else:
            if "reply" in case:
                log = source(directory / "clarifications.jsonl").read_text(encoding="utf-8")
                turns = [json.loads(line) for line in log.splitlines() if line.strip()]
                expected = render(case["reply"]["text"], case, original)
                if not any(
                    t.get("reply") == expected
                    and len(t.get("questions", [])) == 1
                    and re.search(case["reply"]["match"], t["questions"][0], re.I)
                    for t in turns
                ):
                    issues.append("The expected clarification exchange was not observed")
            if gold["type"] == "pause":
                questions = result.get("pending_questions")
                if not isinstance(questions, list) or not all(isinstance(q, str) for q in questions):
                    raise ValueError("Missing pending questions")
                issues.extend(check_text("\n".join(questions), gold))
            else:
                run = under(local_output(directory / "output", result.get("run_dir")), directory / "output")
                report = source(run / "report.md")
                if not report.stat().st_size:
                    issues.append("Delivered report is empty")
                if gold["type"] == "table":
                    issues.extend(check_table(source(delivery(case, workspace)), gold))
                elif gold["type"] == "native":
                    for name in ("structured_goal.json", "recommended_shortlist.json"):
                        source(resolve_run_file(run, name))
                    issues.extend(check_native(run, gold))
                    issues.extend(check_confirmed_review(run, report, gold, source))
                else:
                    text, summary = answer_parts(run, report, source)
                    # A verbatim echo of the request is not answer evidence.
                    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
                    names = input_names(case)
                    source_name = names[0] if len(names) == 1 and not case.get("missing") else None
                    issues.extend(check_text(text.replace(prompt, ""), gold, source_name=source_name))
                    if summary:
                        # A short abstract can omit detail but cannot contradict the report.
                        issues.extend(check_text(summary.replace(prompt, ""), {**gold, "require": []},
                                                 source_name=source_name))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        InvalidOperation,
        BadZipFile,
        csv.Error,
    ) as exc:
        issues.append(str(exc))
    return {
        "status": "fail" if issues else "pass",
        "issues": issues,
        "evidence": evidence,
        "inputs_verified": inputs_verified,
    }
