"""Compare saved consistency batches by prompt, controller decisions and reviewed shortlist."""

import argparse
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
import json
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aso_agents.artifact_io import file_sha256, json_sha256
from aso_agents.run_layout import resolve_run_file


def read_object(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def local_output(output, recorded_path):
    """Rebase native paths under this repeat, including captures copied from another machine."""
    if not isinstance(recorded_path, str) or not recorded_path:
        return None
    path = PurePosixPath(recorded_path.replace("\\", "/"))
    parts = path.parts
    if not parts or ".." in parts:
        return None
    if "output" in parts:
        parts = parts[len(parts) - parts[::-1].index("output"):]
    elif path.is_absolute() or ":" in parts[0]:
        return None
    candidate = output.joinpath(*parts).resolve()
    return candidate if candidate.is_relative_to(output.resolve()) else None


def read_attempt(batch, case, repeat):
    directory = batch / case / f"repeat_{repeat:02d}"
    warnings = []
    row = {"case": case, "repeat": repeat, "directory": str(directory), "warnings": warnings,
           "input_sha256": None, "outcome": None, "completed": False, "tool_history": None,
           "clarifications": None, "program_choices": None, "review_status": None, "panel": None, "sources": {}}

    def artifact(path):
        if path is None or not path.is_file() or not path.resolve().is_relative_to(directory):
            return {}
        row["sources"][path.name] = str(path.relative_to(directory))
        try:
            return read_object(path)
        except (OSError, ValueError) as exc:
            warnings.append(f"{path.name}: {exc}")
            return {}

    prompt_paths = [directory / "prompt.txt"]
    if case == "mef2c":
        prompt_paths.append(directory / "reply.txt")
    if all(path.is_file() for path in prompt_paths):
        row["input_sha256"] = json_sha256([file_sha256(path) for path in prompt_paths])
    else:
        warnings.append("Input snapshot missing")

    capture = artifact(directory / "capture.json")
    result = artifact(directory / "result.json")
    status = capture.get("status")
    if not capture:
        warnings.append("No readable final capture receipt")
    elif (capture.get("case"), capture.get("repeat")) != (case, repeat):
        warnings.append("Capture identity differs from batch plan")
    elif type(capture.get("exit_code")) is not int:
        warnings.append("Missing process exit code")
    elif status and status != result.get("status"):
        warnings.append("Capture and result statuses differ or result is missing")
    elif status in ("run_complete", "completed") and capture["exit_code"] == 0:
        row.update(outcome="completed", completed=True)
    elif capture["exit_code"] != 0 and (not status or status in ("run_complete", "completed")):
        row["outcome"] = "process_error"
    elif isinstance(status, str) and status:
        row["outcome"] = status

    log = directory / "clarifications.jsonl"
    if log.is_file():
        try:
            entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
            if any(not isinstance(item, dict) or "reply" not in item for item in entries):
                raise ValueError("missing clarification reply field")
            row["clarifications"] = ["answered" if item["reply"] is not None else "paused" for item in entries]
            row["sources"][log.name] = log.name
        except (OSError, ValueError) as exc:
            warnings.append(f"{log.name}: {exc}")
    elif row["outcome"] is not None:
        row["clarifications"] = []

    output = directory / "output"
    state = artifact(local_output(output, result.get("state_path")))
    history = state.get("tool_history")
    if isinstance(history, list) and all(isinstance(item, dict) and isinstance(item.get("tool"), str)
                                         for item in history):
        row["tool_history"] = [[item["tool"], item.get("status")] for item in history]
    if result and row["tool_history"] is None:
        warnings.append("Tool history unavailable")

    run = local_output(output, result.get("run_dir"))
    goal = artifact(resolve_run_file(run, "structured_goal.json")) if run else {}
    programs = goal.get("design_programs")
    if isinstance(programs, list) and all(isinstance(p, dict) and isinstance(p.get("modality"), str)
                                          and isinstance(p.get("intent"), str) for p in programs):
        row["program_choices"] = sorted([p["modality"], p["intent"]] for p in programs)
    if not row["completed"]:
        return row
    path = resolve_run_file(run, "recommended_shortlist.json") if run else None
    if path is None and isinstance(result.get("artifacts"), dict):
        path = local_output(output, result["artifacts"].get("recommended_shortlist_json"))
    shortlist = artifact(path)
    review = shortlist.get("review") or {}
    row["review_status"] = review.get("status") if isinstance(review, dict) else None
    if row["review_status"] is None:
        warnings.append("Shortlist review status unavailable")
    elif row["review_status"] in ("completed", "no_eligible_candidates"):
        records = shortlist.get("records")
        if isinstance(records, list):
            members = [item.get("molecule_identity") if isinstance(item, dict) else None for item in records]
            if all(isinstance(key, list) and len(key) == 2 and isinstance(key[0], str)
                   and key[0] and key[0] != "unverified" for key in members):
                row["panel"] = [json_sha256(key) for key in members]
        if row["panel"] is None:
            warnings.append("Reviewed shortlist has missing molecule identities")
    return row


def load_batch(path):
    manifest = read_object(path / "batch.json")
    batch_id = manifest.get("batch_id")
    plan = manifest.get("plan")
    if not isinstance(batch_id, str) or not batch_id or not isinstance(plan, list) or not plan:
        raise ValueError(f"{path}: expected batch_id and a nonempty plan")
    attempts, seen = [], set()
    for entry in plan:
        if (not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str)
                or not entry[0].isidentifier()
                or type(entry[1]) is not int or entry[1] < 1 or tuple(entry) in seen):
            raise ValueError(f"{path}: invalid or repeated plan entry {entry!r}")
        seen.add(tuple(entry))
        attempts.append(read_attempt(path, *entry))
    cases = {}
    for case in sorted({row["case"] for row in attempts}):
        rows = [row for row in attempts if row["case"] == case]
        cases[case] = {"planned": len(rows), "completed": sum(row["completed"] for row in rows),
                       "outcomes": dict(Counter(row["outcome"] or "unobserved" for row in rows))}
    return {key: manifest.get(key) for key in ("batch_id", "controller_model", "model_environment",
            "git_revision", "git_status", "run_flags", "data_dir", "python_version")} | {
            "cases": cases, "attempts": attempts}


def compare_case(left, right, case):
    first = [row for row in left["attempts"] if row["case"] == case]
    second = [row for row in right["attempts"] if row["case"] == case]
    pairs = combinations(first, 2) if left is right else product(first, second)
    metrics = {key: {"agree": 0, "pairs": 0} for key in (
        "outcome", "clarifications", "tool_history", "program_choices", "review_status", "panel_membership", "panel_order")}
    counts = Counter()
    for a, b in pairs:
        counts["planned"] += 1
        if not (a["input_sha256"] and b["input_sha256"]):
            counts["missing_input"] += 1
            continue
        if a["input_sha256"] != b["input_sha256"]:
            counts["different_input"] += 1
            continue
        for key, tally in metrics.items():
            source = "panel" if key in ("panel_membership", "panel_order") else key
            x, y = a[source], b[source]
            if x is None or y is None:
                continue
            tally["pairs"] += 1
            tally["agree"] += set(x) == set(y) if key == "panel_membership" else x == y
    for tally in metrics.values():
        tally["unavailable_pairs"] = counts["planned"] - counts["missing_input"] - counts["different_input"] - tally["pairs"]
        tally["fraction"] = tally["agree"] / tally["pairs"] if tally["pairs"] else None
    return {"case": case, "batches": [left["batch_id"], right["batch_id"]], "planned_pairs": counts["planned"],
            "missing_input_pairs": counts["missing_input"], "different_input_pairs": counts["different_input"],
            "agreement": metrics}


def compare(paths):
    batches = [load_batch(path.resolve()) for path in paths]
    if len({b["batch_id"] for b in batches}) != len(batches):
        raise ValueError("Supply each batch ID only once")
    comparisons = [compare_case(left, right, case) for left, right in combinations_with_replacement(batches, 2)
                   for case in sorted(left["cases"].keys() & right["cases"].keys())]
    return {"schema_version": 1, "batches": batches, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", type=Path, nargs="+", help="Capture directories containing batch.json")
    parser.add_argument("--json", action="store_true", help="Emit per-attempt evidence and exact denominators")
    args = parser.parse_args()
    try:
        report = compare(args.batches)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    if args.json:
        print(json.dumps(report, indent=2))
        return
    for batch in report["batches"]:
        model = batch["controller_model"] or batch["model_environment"] or "unrecorded defaults"
        print(f"{batch['batch_id']}  {model}")
        for case, counts in batch["cases"].items():
            print(f"  {case}  {counts['completed']}/{counts['planned']} completed  {counts['outcomes']}")
    for item in report["comparisons"]:
        print(f"{item['case']}  {' / '.join(item['batches'])}  ({item['planned_pairs']} planned pairs)")
        for metric, count in item["agreement"].items():
            print(f"  {metric:18} {count['agree']}/{count['pairs']}" if count["pairs"] else f"  {metric:18} unavailable")
        if item["missing_input_pairs"] or item["different_input_pairs"]:
            print(f"  Excluded input pairs: {item['missing_input_pairs']} missing, {item['different_input_pairs']} different")


if __name__ == "__main__":
    main()
