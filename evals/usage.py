"""Read live regression journals offline, independent of the current suite and grades."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import re


def child(parent, name):
    path = parent / name
    if path.is_symlink():
        raise ValueError("Refusing a link inside the recorded batch")
    return path


def decode(data):
    value = json.loads(data, parse_float=Decimal)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def number(value, *, integer=False):
    if type(value) is not int and (integer or not isinstance(value, Decimal) or not value.is_finite()):
        raise ValueError("Invalid usage number")
    if value < 0:
        raise ValueError("Negative usage number")
    return value


TOKEN_FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens")
STATUSES = ("completed", "incomplete", "interrupted", "transport_retry", "context_retry", "length_retry")


def _event_time(event):
    """Only render a parsed time. Older journals may have no timestamp."""
    stamp = event.get("recorded_at_utc")
    if isinstance(stamp, str):
        try:
            parsed = datetime.fromisoformat(stamp)
            if parsed.tzinfo:
                return parsed.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        except (ValueError, OverflowError):
            pass
    return None


def read_events(path, provider, *, closed, seen, timeline=None, retry_codes=None):
    """Pair concurrent calls by ID. A retry starts a new observation."""
    counts = Counter()
    if not path.exists():
        counts["missing_journals"] = 1
        return counts
    if not path.is_file():
        raise ValueError("Invalid event journal")
    pending = {}
    with path.open("rb") as journal:
        for line in journal:
            if not closed and not line.endswith(b"\n"):
                counts["partial_lines"] += 1
                break
            event = decode(line)
            key, status = event.get("call_id"), event.get("status")
            if (
                event.get("type") != "llm_call"
                or event.get("provider") != provider
                or not isinstance(key, str)
                or not key
                or not isinstance(status, str)
                or not status
            ):
                raise ValueError("Invalid event or unexpected provider")
            stamp = _event_time(event) if timeline is not None else None
            if stamp and stamp > (timeline.get("latest_event_utc") or ""):
                timeline["latest_event_utc"] = stamp
            if status == "started":
                if key in seen:
                    raise ValueError("Duplicate call ID")
                seen.add(key)
                pending[key] = stamp
                counts["calls"] += 1
                continue
            if key not in pending:
                raise ValueError("Unmatched terminal event")
            del pending[key]
            bucket = status if status in STATUSES else "other"
            counts[bucket] += 1
            usage = event.get("usage", {})
            if not isinstance(usage, dict):
                raise ValueError("Invalid usage record")
            if retry_codes is not None and status == "transport_retry":
                details = event.get("transport_details")
                code = details.get("status_code") if isinstance(details, dict) else None
                if type(code) is int and 400 <= code < 600:
                    retry_codes[str(code)] += 1
                if usage.get("cost") is None:
                    counts["unpriced_transport_retries"] += 1
            if usage.get("cost") is not None:
                counts["reported_cost_usd"] += number(usage["cost"])
                counts["priced_calls"] += 1
            for field in TOKEN_FIELDS:
                if usage.get(field) is not None:
                    counts[field] += number(usage[field], integer=True)
                    counts[field + "_calls"] += 1
            requested = event.get("requested_max_output_tokens")
            dispatched = event.get("dispatched_max_output_tokens")
            if requested is not None and dispatched is not None:
                counts["known_allowances"] += 1
                if number(requested, integer=True) != number(dispatched, integer=True):
                    counts["changed_allowances"] += 1
    counts["unreturned"] = len(pending)
    if timeline is not None and pending and all(pending.values()):
        timeline["oldest_pending_utc"] = min(pending.values())
    if not counts["calls"]:
        counts["empty_journals"] = 1
    return counts


def summarize(counts):
    result = {
        k: counts[k]
        for k in (
            "attempts",
            "captures",
            "missing_journals",
            "empty_journals",
            "partial_lines",
            "calls",
            *STATUSES,
            "other",
            "unreturned",
            "priced_calls",
            "known_allowances",
            "changed_allowances",
        )
    }
    for field in TOKEN_FIELDS:
        result[field + "_calls"] = counts[field + "_calls"]
        result[field] = counts[field] if counts[field + "_calls"] else None
    result["reported_cost_usd"] = str(counts["reported_cost_usd"]) if counts["priced_calls"] else None
    result["elapsed_seconds"] = float(counts["elapsed_seconds"]) if counts["captures"] else None
    if not math.isfinite(result["elapsed_seconds"] or 0):
        raise ValueError("Invalid elapsed time")
    return result


def _tool_restarts(directory):
    """Count observed restarts, never inferred from a repeated tool name or a retry allowance."""
    try:
        # Use only the known layout in this attempt. Results can contain
        # absolute paths from a different machine or an earlier run.
        output = child(directory, "output")
        goal, = output.glob("goal_*")
        artifacts = child(child(output, goal.name), "artifacts")
        controller = child(artifacts, "controller")
        run, = controller.glob("agentic_*")
        state = child(child(controller, run.name), "run_state.json")
        if not state.is_file():
            return None
        history = decode(state.read_bytes()).get("tool_history")
    except (OSError, ValueError, RecursionError):
        # The workflow might still be writing its state. Its absence never
        # invalidates the independent provider journal.
        return None
    if not isinstance(history, list) or not history:
        return None
    failed = set()
    count = 0
    for item in history:
        if not isinstance(item, dict):
            return None
        tool, status = item.get("tool"), item.get("status")
        if not isinstance(tool, str) or not tool or not isinstance(status, str) or not status:
            return None
        if status == "started" and tool in failed:
            count += 1
        if status == "retryable_error":
            failed.add(tool)
        else:
            failed.discard(tool)
    return count


def _exit_status(code):
    if type(code) is not int:
        return "unknown_exit"
    return {0: "zero_exit", 75: "exit_75"}.get(code, "other_exit")


def report(batch, *, progress=False):
    plan = decode(child(batch, "batch.json").read_bytes())
    names, repeats, config = plan.get("cases"), plan.get("repeats"), plan.get("config")
    if (
        type(plan.get("version")) is not int
        or plan["version"] != 1
        or plan.get("mode") != "live"
        or not isinstance(config, dict)
        or config.get("provider") not in ("openrouter", "anthropic", "openai")
        or not isinstance(names, list)
        or not names
        or type(repeats) is not int
        or repeats < 1
        or any(not isinstance(n, str) or not re.fullmatch("[a-z][a-z0-9_]*", n) for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid live batch plan")
    provider = config["provider"]
    rows, seen, total = [], set(), Counter()
    for repeat in range(1, repeats + 1):
        for case in names:
            parent = child(batch, case)
            slot = child(parent, f"repeat_{repeat:02d}")
            if any(path.exists() and not path.is_dir() for path in (parent, slot)):
                raise ValueError("Invalid request directory")
            counts = Counter()
            retry_codes = Counter() if progress else None
            latest_closed = False
            latest = Counter()
            last_attempt = None
            status = "not_started"
            timeline = {}
            for directory in sorted(slot.glob("attempt_*"), key=lambda p: int(p.name[8:])):
                counts["attempts"] += 1
                if (
                    directory.is_symlink()
                    or not directory.is_dir()
                    or directory.name != f"attempt_{counts['attempts']:02d}"
                ):
                    raise ValueError("Invalid or missing attempt directory")
                capture = child(directory, "capture.json")
                latest_closed = capture.exists()
                if latest_closed:
                    if not capture.is_file():
                        raise ValueError("Invalid capture file")
                    receipt = decode(capture.read_bytes())
                    if (
                        receipt.get("case") != case
                        or type(receipt.get("repeat")) is not int
                        or receipt["repeat"] != repeat
                        or receipt.get("mode") != "live"
                    ):
                        raise ValueError("Mismatched capture")
                    counts["captures"] += 1
                    counts["elapsed_seconds"] += number(receipt.get("elapsed_seconds"))
                timeline = {}
                latest = read_events(
                    child(directory, "provider-events.jsonl"), provider, closed=latest_closed, seen=seen,
                    timeline=timeline if progress else None, retry_codes=retry_codes,
                )
                counts.update(latest)
                if progress:
                    last_attempt = directory
                    status = _exit_status(receipt.get("exit_code")) if latest_closed else "no_capture"
            total.update(counts)
            row = {"case": case, "repeat": repeat, "latest_captured": latest_closed, **summarize(counts)}
            if progress:
                row.update(latest_status=status, latest_calls=latest["calls"], latest_unreturned=latest["unreturned"],
                           retry_http_statuses=dict(sorted(retry_codes.items())),
                           unpriced_transport_retries=counts["unpriced_transport_retries"],
                           latest_tool_restarts=_tool_restarts(last_attempt) if last_attempt else None,
                           latest_event_utc=timeline.get("latest_event_utc"),
                           oldest_pending_utc=timeline.get("oldest_pending_utc"))
            rows.append(row)
    data = {
        "provider": provider,
        "slots": len(rows),
        "captured_slots": sum(r["latest_captured"] for r in rows),
        "total": summarize(total),
        "requests": rows,
    }
    if progress:
        statuses = Counter(row["latest_status"] for row in rows)
        data["progress"] = {name: statuses[name] for name in
                            ("not_started", "no_capture", "zero_exit", "exit_75", "other_exit", "unknown_exit")}
        data["progress"]["extra_attempts"] = sum(max(0, row["attempts"] - 1) for row in rows)
    return data


def display_progress(data):
    """Distinguish attempts from provider retries without inferring process liveness or quality."""
    p, total = data["progress"], data["total"]
    print(f"{data['provider']} | {data['captured_slots']}/{data['slots']} latest attempts captured | "
          f"without capture {p['no_capture']} | not started {p['not_started']}")
    print(f"Latest exit codes (before grading) | zero {p['zero_exit']} | 75 {p['exit_75']} | "
          f"other {p['other_exit']} | unknown {p['unknown_exit']}")
    print(f"Extra attempts {p['extra_attempts']} | provider retries across all attempts | "
          f"transport {total['transport_retry']}, context {total['context_retry']}, length {total['length_retry']}")
    for row in data["requests"]:
        status = row["latest_status"]
        retries = ", ".join(
            f"{kind} {row[kind + '_retry']}" for kind in ("transport", "context", "length") if row[kind + "_retry"]
        )
        restarts = row["latest_tool_restarts"]
        if (retries or restarts or row["latest_unreturned"] or row["attempts"] > 1
                or status not in ("not_started", "zero_exit")):
            label = {"other_exit": "other exit code", "unknown_exit": "exit code unavailable",
                     "zero_exit": "exit 0", "exit_75": "exit 75", "no_capture": "without capture"}[status]
            details = f" | retries across attempts | {retries}" if retries else ""
            if row["retry_http_statuses"]:
                details += " | " + ", ".join(
                    f"HTTP {code} ({n})" for code, n in row["retry_http_statuses"].items()
                )
            if row["unpriced_transport_retries"]:
                details += f" | transport retries without a reported cost {row['unpriced_transport_retries']}"
            if restarts:
                details += f" | tool restarts after errors {restarts}"
            if row["latest_event_utc"]:
                details += f" | last event at {row['latest_event_utc']}"
            if row["oldest_pending_utc"]:
                details += f" | oldest unanswered call began at {row['oldest_pending_utc']}"
            print(f"{row['case']} repeat {row['repeat']} attempt {row['attempts']} | {label} | "
                  f"{row['latest_calls']} calls, {row['latest_unreturned']} without a terminal event{details}")


def display(data):
    total = data["total"]
    print(
        f"{data['provider']} | {data['captured_slots']}/{data['slots']} slots captured | "
        f"{total['captures']}/{total['attempts']} attempts captured"
    )
    print(
        f"Reported USD {total['reported_cost_usd'] or '?'} from {total['priced_calls']}/{total['calls']} calls. "
        f"Missing journals {total['missing_journals']}, empty {total['empty_journals']}, "
        f"partial lines {total['partial_lines']}."
    )
    print(
        f"Incomplete {total['incomplete']}, interrupted {total['interrupted']}, "
        f"other {total['other']}, unreturned {total['unreturned']}. "
        f"Retries for transport {total['transport_retry']}, context {total['context_retry']}, "
        f"length {total['length_retry']}. "
        f"Output allowances changed on {total['changed_allowances']}/{total['known_allowances']} known pairs."
    )
    print("  seconds   calls   priced    reported USD   request (repeat)")
    for row in sorted(data["requests"], key=lambda r: r["elapsed_seconds"] or 0, reverse=True):
        elapsed = row["elapsed_seconds"]
        seconds = "?" if elapsed is None else f"{elapsed:.1f}"
        pending = "" if row["latest_captured"] else " [uncaptured]"
        print(
            f"{seconds:>9} {row['calls']:7} {row['priced_calls']:8} {row['reported_cost_usd'] or '?':>15}   "
            f"{row['case']} ({row['repeat']}){pending}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--progress", action="store_true", help="Show latest exits, unfinished attempts and retries")
    args = parser.parse_args()
    try:
        data = report(args.batch, progress=args.progress)
    except (ValueError, OSError, ArithmeticError):
        parser.error("Cannot read the batch. Check its plan, captures and event journals.")
    if args.json:
        print(json.dumps(data, indent=2))
    elif args.progress:
        display_progress(data)
    else:
        display(data)


if __name__ == "__main__":
    main()
