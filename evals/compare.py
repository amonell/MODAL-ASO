"""Compare saved live-suite trials across providers or within one repeated batch. Offline only."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aso_agents.artifact_io import file_sha256, json_sha256
from aso_agents.run_layout import resolve_run_file
from consistency_sandbox.compare_runs import local_output, read_object
from evals.grading import under
from evals.review import output_snapshot
from evals.run import evaluate, read_plan
from evals.suite import load_suite


def panel_members(attempt):
    """Use the checked physical identity, including chemistry, in recommendation order."""
    result = read_object(under(attempt / "result.json", attempt))
    output = under(attempt / "output", attempt)
    run = under(local_output(output, result["run_dir"]), output)
    panel = read_object(under(resolve_run_file(run, "recommended_shortlist.json"), run))
    return [r["molecule_specification"]["physical_molecule_sha256"] for r in panel["records"]]


def trial_record(batch, case, observed, original):
    old, current = original["status"], observed["status"]
    record = {
        "repeat": observed["repeat"], "original": old, "rechecked": current,
        "attempt": observed["attempt"], "previous": [t["status"] for t in observed["prior_attempts"]],
    }
    if original["attempt"] != observed["attempt"] or original["prior_attempts"] != observed["prior_attempts"]:
        record["excluded"] = "attempt_history_changed"
    elif any(s not in ("interrupted", "missing") for s in record["previous"]):
        record["excluded"] = "earlier_completed_attempt"
    elif current != old:
        record["excluded"] = "grade_changed"
    elif current not in ("pass", "fail"):
        record["excluded"] = current
    elif not all(row.get("inputs_verified") and row.get("checkout_matches") for row in (original, observed)):
        record["excluded"] = "unverified_input_or_checkout"
    else:
        attempt = batch / observed["attempt"]
        receipt = read_object(under(attempt / "capture.json", attempt))
        if type(receipt.get("repeat")) is not int or receipt["repeat"] != observed["repeat"]:
            record["excluded"] = "unverified_repeat"
        elif current == "pass":
            record["output_sha256"] = json_sha256(output_snapshot(case, attempt))
            if case["gold"]["type"] == "native":
                record["members"] = panel_members(attempt)
    return record


def load(path, cases, hashes, fingerprint):
    manifest = read_object(under(path / "batch.json", path))
    plan = read_plan(manifest, cases, fingerprint)
    checkout = manifest["checkout"]
    if not checkout.get("commit") or checkout.get("changes") != [] or manifest.get("finished_checkout") != checkout:
        raise ValueError(f"{path}: a finished batch from a clean, unchanged checkout is required")
    saved = read_object(under(path / "report.json", path))
    if (saved["suite_sha256"] != fingerprint or saved["config"] != manifest["config"]
            or saved["commit"] != checkout["commit"] or saved["planned"] != len(plan)
            or [(r["case"], r["repeat"]) for r in saved["trials"]] != plan
            or dict(Counter(r["status"] for r in saved["trials"])) != saved["counts"]):
        raise ValueError(f"{path}: saved report does not match the batch plan")
    fresh = evaluate(path, manifest, cases, hashes, fingerprint)
    records = {
        key: trial_record(path, cases[key[0]], obs, prior)
        for key, obs, prior in zip(plan, fresh["trials"], saved["trials"], strict=True)
    }
    config = manifest["config"]
    info = {
        "provider": config["provider"], "model": config["controller_model"], "commit": checkout["commit"],
        "timeout_seconds": manifest.get("timeout_seconds"),
        "manifest_sha256": file_sha256(path / "batch.json"), "report_sha256": file_sha256(path / "report.json"),
        "counts": saved["counts"], "rechecked_counts": fresh["counts"],
        "prior_interruptions": sum(t == "interrupted" for r in records.values() for t in r["previous"]),
    }
    return info, config, records


def pair(case, left, right):
    result = {"case": case["id"], "kind": case["gold"]["type"], "left": left, "right": right}
    if not left or not right:
        return {**result, "decision": "unmatched"}
    if "excluded" in left or "excluded" in right:
        return {**result, "decision": "unavailable"}
    passed = left["original"] == "pass", right["original"] == "pass"
    if not all(passed):
        return {**result, "decision": "left_only" if passed[0] else "right_only" if passed[1] else "neither"}
    result.update(decision="both", same_output=left["output_sha256"] == right["output_sha256"])
    if result["kind"] == "native":
        a, b = left["members"], right["members"]
        result["panel"] = {
            "shared": len(set(a) & set(b)), "union": len(set(a) | set(b)),
            "same_members": set(a) == set(b), "same_order": a == b, "same_lead": a[0] == b[0],
        }
    return result


def summarize(pairs):
    counts = Counter(p["decision"] for p in pairs)
    totals = {k: counts[k] for k in ("both", "left_only", "right_only", "neither", "unavailable", "unmatched")}
    panels = [p["panel"] for p in pairs if "panel" in p]
    return {
        "slots": len(pairs), **totals,
        "assessed": len(pairs) - counts["unmatched"] - counts["unavailable"],
        "same_output": sum(p.get("same_output", False) for p in pairs),
        "panel_pairs": len(panels),
        **{k: sum(p[k] for p in panels) for k in ("same_members", "same_order", "same_lead")},
    }


def compare(left, right=None):
    cases, hashes, fingerprint = load_suite()
    a, cfg, first = load(left.resolve(), cases, hashes, fingerprint)
    if right is None:
        if not any(repeat > 1 for _, repeat in first):
            raise ValueError("Supply a second batch or one batch with repeated trials")
        batches = [a]
        differences = []
        pairs = [
            pair(cases[name], x, y)
            for name in sorted({k for k, _ in first})
            for x, y in combinations([r for (k, _), r in first.items() if k == name], 2)
        ]
    else:
        b, other, second = load(right.resolve(), cases, hashes, fingerprint)
        if a["manifest_sha256"] == b["manifest_sha256"]:
            raise ValueError("Supply distinct batches, not two copies of the same batch")
        batches = [a, b]
        differences = sorted(k for k in cfg.keys() | other.keys() if cfg.get(k) != other.get(k))
        if a["commit"] != b["commit"]:
            differences.append("commit")
        if a["timeout_seconds"] != b["timeout_seconds"]:
            differences.append("timeout_seconds")
        pairs = [pair(cases[key[0]], first.get(key), second.get(key)) for key in sorted(first.keys() | second.keys())]
    return {
        "version": 1, "suite_sha256": fingerprint, "batches": batches, "settings_changed": differences,
        "summary": summarize(pairs),
        "by_kind": {kind: summarize([p for p in pairs if p["kind"] == kind])
                    for kind in sorted({p["kind"] for p in pairs})},
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="Finished live batch directory")
    parser.add_argument("right", type=Path, nargs="?", help="Second batch to match by request and repeat")
    parser.add_argument("--json", action="store_true", help="Include decisions and evidence digests for each pair")
    args = parser.parse_args()
    try:
        result = compare(args.left, args.right)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(2, f"Cannot compare batches: {exc}\n")
    if args.json:
        print(json.dumps(result, indent=2))
        return
    for label, item in zip(("Left", "Right"), result["batches"]):
        print(label, item["provider"], item["model"], item["commit"][:12], item["counts"],
              f"earlier interruptions {item['prior_interruptions']}")
    if result["settings_changed"]:
        print("Settings that differ:", ", ".join(result["settings_changed"]))
    s = result["summary"]
    print(f"Assessed {s['assessed']}/{s['slots']} pairs, unavailable {s['unavailable']}, unmatched {s['unmatched']}")
    if len(result["batches"]) == 1:
        print("For each repeat pair, left is the earlier repeat.")
    print(f"Both passed {s['both']}, left only {s['left_only']}, right only {s['right_only']}, neither {s['neither']}")
    if s["both"]:
        print(f"Identical normalized deliverables among joint passes {s['same_output']}/{s['both']}")
    if s["panel_pairs"]:
        print(f"Reviewed panels: {s['panel_pairs']} pairs, same members {s['same_members']}, "
              f"same order {s['same_order']}, same lead {s['same_lead']}")
    for p in result["pairs"]:
        if "panel" in p or p["decision"] != "both":
            indices = [(p[k] or {}).get("repeat", "-") for k in ("left", "right")]
            notes = [f"{side} {p[side]['excluded']}" for side in ("left", "right")
                     if p[side] and "excluded" in p[side]]
            detail = [p["panel"]] if "panel" in p else notes
            print(p["case"], *indices, p["decision"], *detail)


if __name__ == "__main__":
    main()
