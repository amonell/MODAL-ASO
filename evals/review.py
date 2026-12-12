"""Blinded Codex reviews and versioned reference-output promotion."""

from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from aso_agents.artifact_io import file_sha256, json_sha256, write_json
from aso_agents.asset_store import file_lock
from aso_agents.run_layout import resolve_run_file
from consistency_sandbox.compare_runs import local_output, read_object
from .grading import answer_text, delivered_rows, normalized_row, numeric_columns, under
from .suite import ROOT, delivery, input_names


def canonical_table(rows, gold):
    numeric = numeric_columns(gold)

    def serialize(row):
        return [
            format(v.normalize(), "f") if isinstance(v, Decimal) else v for v in normalized_row(row, numeric)
        ]

    return {"columns": gold["columns"], "rows": sorted((serialize(row) for row in rows), key=json.dumps)}


def incumbent(case):
    path = ROOT / "gold" / (case["id"] + ".json")
    if path.is_file():
        record = read_object(path)
        if (
            record.get("case") != case["id"]
            or record.get("output_sha256") != json_sha256(record["output"])
            or record.get("contract_sha256") != json_sha256(case["gold"])
        ):
            raise ValueError(f"{path}: reference or contract digest mismatch")
        review = record.get("judgment")
        if review:
            verdict = review["verdict"]
            validate_verdict(verdict, evidence_sources(case))
            if (
                not review.get("judge_model")
                or sorted(review["labels"]) != ["candidate", "incumbent"]
                or verdict["winner"] not in ("A", "B")
                or review["labels"]["AB".index(verdict["winner"])] != "candidate"
                or review.get("candidate_sha256") != record["output_sha256"]
            ):
                raise ValueError(f"{path}: the stored output did not win its review")
        elif not (record.get("source") or {}).get("artifact_sha256"):
            raise ValueError(f"{path}: missing initial source or winning review")
        return record["output"]
    gold = case["gold"]
    if gold["type"] == "table":
        return canonical_table(gold["rows"], gold)
    if gold["type"] == "native":
        return {"output_contract": gold}
    return {"text": gold["example"]}


_LOCAL_REFERENCE = re.compile(
    r"(?<![\w:/])(?:[A-Za-z]:[\\/]|/(?!/))"
    r"(?:[^`\r\n/\\<>:\"|?*]+[/\\])*"
    r"(?P<filename>[^`\r\n/\\<>:\"|?*]+\.(?:fa|fasta|fna|gtf|gff3?)(?:\.gz)?)(?=[`\s)\]\",;]|\.(?:\s|$)|$)",
    re.I,
)


def portable_reference_paths(text):
    """Keep reference identity and release information without local installation paths."""
    return _LOCAL_REFERENCE.sub(lambda match: "references/" + match["filename"], text)


def output_snapshot(case, attempt):
    """Read the user-facing deliverable only after the deterministic grader passes."""
    gold = case["gold"]
    result = read_object(attempt / "result.json")
    capture = read_object(attempt / "capture.json")
    if gold["type"] == "table":
        rows = delivered_rows(under(delivery(case, attempt / "work"), attempt), gold["columns"])
        return canonical_table(rows, gold)
    if gold["type"] == "pause":
        text = "\n".join(result["pending_questions"])
    else:
        run = under(local_output(attempt / "output", result["run_dir"]), attempt / "output")
        report = under(run / "report.md", run)
        if gold["type"] == "native":
            panel = read_object(under(resolve_run_file(run, "recommended_shortlist.json"), run))
            rows = [
                {
                    "member_sha256": json_sha256(row["molecule_identity"]),
                    "order": row["recommendation_order"],
                    "reason": row.get("reason"),
                    "tradeoff": row.get("tradeoff"),
                }
                for row in panel["records"]
            ]
            text = report.read_text(encoding="utf-8")
        else:
            text = answer_text(run, report, lambda p: under(p, run))
    original = Path(capture["workspace_at_start"])
    replacements = [
        (str(original / "inputs") + "/", "inputs/"),
        (str(original) + "/", "work/"),
        (str(original.parent) + "/", "attempt/"),
    ]
    if gold["type"] != "pause":
        replacements.insert(0, (str(result["run_dir"]), "run"))
        replacements.insert(1, (run.name, "run") if run.name.startswith("goal_") else (str(run), "run"))

    def clean(value):
        if isinstance(value, str):
            for old, new in replacements:
                value = value.replace(old, new)
            return portable_reference_paths(value.strip())
        return value

    snapshot = {"text": clean(text)}
    if gold["type"] == "native":
        snapshot["reviewed_panel"] = [{key: clean(v) for key, v in row.items()} for row in rows]
    return snapshot


def rubric_hash():
    return json_sha256([file_sha256(ROOT / name) for name in ("JUDGING.md", "verdict.schema.json")])


def pair_key(case, fingerprint, left, right):
    return json_sha256([case["id"], fingerprint, rubric_hash(), json_sha256(left), json_sha256(right)])


def validate_verdict(verdict, allowed):
    if (
        verdict.get("winner") not in {"A", "B", "tie", "inconclusive"}
        or not str(verdict.get("reason") or "").strip()
    ):
        raise ValueError("Codex returned an incomplete verdict")
    evidence = verdict.get("evidence")
    if not isinstance(evidence, list) or not all(
        isinstance(e, dict)
        and e.get("source") in allowed
        and isinstance(e.get("detail"), str)
        and e["detail"].strip()
        for e in evidence
    ):
        raise ValueError("Invalid Codex evidence citation")
    cited = {e["source"] for e in evidence}
    if not {"A", "B"}.issubset(cited) or not cited.intersection(allowed - {"A", "B"}):
        raise ValueError("Codex must cite both outputs and an independent source")


def evidence_sources(case):
    return {"A", "B", "request", "contract"} | {
        "input:" + n for n in input_names(case) if n not in case.get("missing", [])
    }


def codex_judge(directory, packet, case, model):
    (directory / "packet.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")
    inputs = directory / "inputs"
    inputs.mkdir()
    for name in input_names(case):
        if name not in case.get("missing", []):
            shutil.copyfile(ROOT / "inputs" / name, inputs / name)
    verdict = directory / "verdict.json"
    # A request can name a missing file. Only fixtures actually supplied to
    # the judge can be cited as sources. Use the same allowlist as the gate.
    schema = read_object(ROOT / "verdict.schema.json")
    source = schema["properties"]["evidence"]["items"]["properties"]["source"]
    source["enum"] = sorted(evidence_sources(case))
    schema_path = directory / "verdict.schema.json"
    write_json(schema_path, schema)
    command = [
        "codex",
        "exec",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--cd",
        str(directory),
        "--model",
        model,
        "--output-schema",
        str(schema_path),
        "--output-last-message",
        str(verdict),
        "-",
    ]
    with (directory / "codex.log").open("w") as log:
        result = subprocess.run(
            command,
            input=(ROOT / "JUDGING.md").read_text(encoding="utf-8"),
            text=True,
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
    if result.returncode:
        raise ValueError(f"Codex exited {result.returncode}; no verdict recorded")
    return read_object(verdict)


def receipt_outcome(receipt, key, left, right, case):
    if (
        receipt.get("case") != case["id"]
        or receipt.get("rubric_sha256") != rubric_hash()
        or receipt["pair_key"] != key
        or receipt["incumbent_sha256"] != json_sha256(left)
        or receipt["candidate_sha256"] != json_sha256(right)
        or not receipt["judge_model"]
    ):
        raise ValueError("Review receipt does not match this comparison")
    labels = receipt["labels"]
    if sorted(labels) != ["candidate", "incumbent"]:
        raise ValueError("Invalid blind labels")
    verdict = receipt["verdict"]
    validate_verdict(verdict, evidence_sources(case))
    if verdict["winner"] in {"tie", "inconclusive"}:
        return verdict["winner"]
    return "better" if labels["AB".index(verdict["winner"])] == "candidate" else "worse"


def compare_outputs(batch, case, fingerprint, left, right, model=None):
    if left == right:
        return "identical", None
    key = pair_key(case, fingerprint, left, right)
    folder = batch / "reviews" / case["id"]
    path = folder / (key + ".json")
    if path.is_file():
        receipt = read_object(path)
        if model is not None and receipt.get("judge_model") != model:
            raise ValueError(
                "This pair already has a verdict from another Codex model. Use the recorded model or a fresh batch."
            )
        return receipt_outcome(receipt, key, left, right, case), receipt
    if not model:
        return "unreviewed", None
    folder.mkdir(parents=True, exist_ok=True)
    # Stable randomization makes an interrupted review reproducible; labels stay outside the packet.
    labels = ["incumbent", "candidate"] if int(key[:2], 16) % 2 else ["candidate", "incumbent"]
    outputs = {"incumbent": left, "candidate": right}
    packet = {
        "request": case["request"],
        **({"user_reply": case["reply"]["text"]} if "reply" in case else {}),
        "source": case["source"],
        "inputs": [n for n in input_names(case) if n not in case.get("missing", [])],
        "contract": {k: v for k, v in case["gold"].items() if k != "example"},
        "A": outputs[labels[0]],
        "B": outputs[labels[1]],
    }
    with tempfile.TemporaryDirectory(dir=folder, prefix="judge-") as temporary:
        verdict = codex_judge(Path(temporary).resolve(), packet, case, model)
    receipt = {
        "pair_key": key,
        "case": case["id"],
        "rubric_sha256": rubric_hash(),
        "labels": labels,
        "incumbent_sha256": json_sha256(left),
        "candidate_sha256": json_sha256(right),
        "judge_model": model,
        "verdict": verdict,
    }
    outcome = receipt_outcome(receipt, key, left, right, case)
    write_json(path, receipt)
    return outcome, receipt


def review_case(batch, case, fingerprint, report, trials, model, lock, timestamp, baseline=None):
    accepted = {"better", "tie", "identical"}
    if any(t["status"] != "pass" or t.get("checkout_matches") is not True for t in trials):
        return "blocked by trial evidence"
    current = incumbent(case)
    outputs = [output_snapshot(case, batch / t["attempt"]) for t in trials]
    decisions = [compare_outputs(batch, case, fingerprint, current, out, model) for out in outputs]
    if any(status not in accepted for status, _ in decisions):
        return ", ".join(status for status, _ in decisions)
    baseline_decisions = []
    if baseline is not None:
        for before, after in zip(baseline, outputs, strict=True):
            status, receipt = compare_outputs(batch, case, fingerprint, before, after, model)
            if status not in accepted:
                return "baseline " + status
            baseline_decisions.append((status, receipt))
    winner = next((i for i, (s, _) in enumerate(decisions) if s == "better"), None)
    source_decisions = decisions
    if winner is None and not (ROOT / "gold" / (case["id"] + ".json")).exists():
        winner = next(
            (i for i, (s, _) in enumerate(baseline_decisions) if s == "better" and outputs[i] != current),
            None,
        )
        source_decisions = baseline_decisions
    if winner is None:
        return "accepted"
    proposed = outputs[winner]
    confirmations = [compare_outputs(batch, case, fingerprint, proposed, other, model) for other in outputs]
    if any(s not in {"identical", "tie"} for s, _ in confirmations):
        return "inconsistent improvement across repeats"
    receipt = {
        "case": case["id"],
        "contract_sha256": json_sha256(case["gold"]),
        "output": proposed,
        "output_sha256": json_sha256(proposed),
        "previous_sha256": json_sha256(current),
        "promoted_at": timestamp,
        "commit": report["commit"],
        "suite_sha256": fingerprint,
        "provider": report["config"]["provider"],
        "controller_model": report["config"]["controller_model"],
        "repeat": trials[winner]["repeat"],
        "judgment": source_decisions[winner][1],
        "baseline_judgments": [r for _, r in baseline_decisions if r],
        "repeat_comparisons": [r["pair_key"] for _, r in decisions + confirmations if r],
    }
    with file_lock(lock):
        if incumbent(case) != current:
            raise ValueError(f"{case['id']}: incumbent changed during review; rerun the comparison")
        write_json(ROOT / "gold" / (case["id"] + ".json"), receipt)
    return "promoted"


def semantic_errors(batch, cases, fingerprint, trials):
    issues = []
    for trial in trials:
        if trial["status"] != "pass":
            continue
        case = cases[trial["case"]]
        out = output_snapshot(case, batch / trial["attempt"])
        status, _ = compare_outputs(batch, case, fingerprint, incumbent(case), out)
        # A better result must have been promoted before this batch can authorize a push.
        if status not in {"identical", "tie"}:
            issues.append(f"{case['id']} repeat {trial['repeat']}: {status} against current gold")
    return issues
