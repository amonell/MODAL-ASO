"""Run and grade the real MODAL-ASO agent against a versioned request collection."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

import psutil

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aso_agents.artifact_io import file_sha256, json_sha256, write_json
from aso_agents.model_defaults import uses_deepseek
from consistency_sandbox.compare_runs import read_object
from consistency_sandbox.run_batch import RECORDED_SETTINGS, RUN_FLAGS, worker
from evals.grading import grade_attempt
from evals.review import compare_outputs, incumbent, output_snapshot, review_case, semantic_errors
from evals.suite import ROOT, input_names, load_suite, render


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def checkout():
    return {"commit": git("rev-parse", "HEAD"), "changes": git("status", "--porcelain").splitlines()}


def now():
    return datetime.now(timezone.utc).isoformat()


def configuration(data_dir):
    from aso_agents import review_limits
    from aso_agents.llm_provider import get_provider_config
    from aso_agents.model_defaults import DEFAULT_MODEL
    from aso_agents.paths import data_root
    from aso_agents.runtime_binaries import ensure_run_runtime

    provider = get_provider_config()
    if data_dir:
        os.environ["MODAL_ASO_DATA_DIR"] = str(data_dir.expanduser().resolve())
    # The worker calls this same runtime check before any model invocation.
    # Detect setup failures before making a batch or starting a new attempt.
    runtime = ensure_run_runtime(install=False)
    if runtime.get("status") != "ok":
        raise ValueError("Evaluation runtime is incomplete. " + str(runtime.get("message") or runtime.get("missing")))
    settings = set(RECORDED_SETTINGS) | {
        "ANTHROPIC_MODEL", "ANTHROPIC_MAX_OUTPUT_TOKENS", "ANTHROPIC_TIMEOUT_SECONDS",
        "ANTHROPIC_MAX_RETRIES",
        "OPENROUTER_MAX_OUTPUT_TOKENS", "OPENROUTER_TIMEOUT_SECONDS", "OPENROUTER_MAX_RETRIES",
        "ASO_LLM_RETRY_BASE_SECONDS", "ASO_LLM_RETRY_MAX_SECONDS", "ASO_LLM_RETRY_BUDGET_SECONDS",
        "OPENROUTER_STRUCTURED_OUTPUT_MODE",
        review_limits.TURNS, review_limits.SECONDS, review_limits.IDLE,
        review_limits.RUN_TURNS, review_limits.RUN_SECONDS, review_limits.RUN_IDLE,
        review_limits.TILING_ROWS,
    }
    settings.update(k for k in os.environ if k.startswith("ASO_") and
                    k.endswith(("_MAX_OUTPUT_TOKENS", "_REASONING_EFFORT")))
    plan = os.environ.get("ASO_EVAL_BUDGET_FILE")
    from aso_agents.exon_sources import ENV as source_manifest, verify as verify_sources
    manifest = os.environ.get(source_manifest)
    sources = {}
    from aso_agents.analysis_process import LAUNCHER_ENV, analysis_launcher
    launcher = analysis_launcher()
    if launcher is not None:
        settings.add(LAUNCHER_ENV)
        sources["analysis_launcher_sha256"] = file_sha256(launcher)
    if manifest:
        path = Path(manifest).expanduser().resolve()
        sources["exon_sources_sha256"] = verify_sources(path)
        os.environ[source_manifest] = str(path)
    return {
        **sources,
        "provider": provider.name,
        "controller_model": provider.resolve_model(DEFAULT_MODEL),
        "endpoint_sha256": json_sha256(provider.base_url),
        **({"spending_plan_sha256": json_sha256(read_object(Path(plan)))} if plan else {}),
        "run_flags": list(RUN_FLAGS),
        "environment": {k: os.environ[k] for k in sorted(settings) if k in os.environ},
        "data_dir": str((data_dir or data_root()).expanduser().resolve()),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def response_path(batch, name, repeat):
    return batch / name / f"repeat_{repeat:02d}"


def read_plan(manifest, cases, fingerprint):
    if manifest.get("version") != 1 or manifest.get("suite_sha256") != fingerprint:
        raise ValueError("The batch and current suite have different versions or contents")
    if manifest.get("mode") != "live" or not (manifest.get("config") or {}).get("controller_model"):
        raise ValueError("The batch has no live provider configuration")
    selection, repeats = manifest["cases"], manifest["repeats"]
    if (
        not isinstance(selection, list)
        or not selection
        or any(k not in cases for k in selection)
        or len(selection) != len(set(selection))
        or type(repeats) is not int
        or repeats < 1
    ):
        raise ValueError("Invalid recorded plan")
    return [(name, i) for i in range(1, repeats + 1) for name in selection]


def attempts_for(trial):
    attempts = sorted(trial.glob("attempt_[0-9]*"), key=lambda p: int(p.name.split("_")[1]))
    if any(not p.is_dir() or p.is_symlink() for p in attempts):
        raise ValueError(f"Invalid attempt directory in {trial}")
    return attempts


def latest_attempt(trial):
    attempts = attempts_for(trial)
    return attempts[-1] if attempts else None


def _stop_worker(process):
    """Stop the whole trial, including analysis tools in separate sessions."""
    if process.returncode is not None:
        return

    def signal_group(sig):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)

    def stop_child(child):
        with suppress(psutil.NoSuchProcess):
            child.kill()

    # Freeze parents before inspecting their children. Killing the root first
    # would reparent tools outside the visible trial tree. Retain the process
    # identities for PID reuse checks and unwind leaf-first even on errors.
    try:
        with ExitStack() as cleanup:
            cleanup.callback(process.wait)
            cleanup.callback(signal_group, signal.SIGKILL)
            signal_group(signal.SIGSTOP)
            pending = [psutil.Process(process.pid)]
            while pending:
                parent = pending.pop()
                with suppress(psutil.NoSuchProcess):
                    for child in parent.children():
                        with suppress(psutil.NoSuchProcess):
                            cleanup.callback(stop_child, child)
                            child.suspend()
                            pending.append(child)
    except psutil.NoSuchProcess:
        pass
    except psutil.AccessDenied as exc:
        raise RuntimeError("Could not stop all trial helpers. Check them before resuming.") from exc


def run_process(command, directory, timeout):
    scratch = directory / "tmp"
    scratch.mkdir()
    env = {
        **os.environ,
        "TMPDIR": str(scratch),
        "MODAL_ASO_SKIP_RUNTIME_INSTALL": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "ASO_EVAL_LIVE_EVENTS": str(directory / "provider-events.jsonl"),
    }
    with (directory / "console.log").open("wb") as log:
        # The worker inherits the locked open file description as stdout and
        # stderr, so even the loss of the launcher cannot permit a second run.
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process = subprocess.Popen(
            command,
            cwd=directory / "work",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout), False
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            _stop_worker(process)
            if isinstance(exc, KeyboardInterrupt):
                raise
            return process.returncode, True


def _check_abandoned_attempt(directory):
    """Only a stopped worker with no returned result can be retried without a receipt."""
    log = directory / "console.log"
    if log.is_file():
        with log.open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"The worker is still running in {directory}. Wait before resuming.") from exc
    if (directory / "result.json").exists():
        raise ValueError(
            f"{directory} has result.json but no capture.json. Inspect the original exit record before "
            "resuming. The request has not been resubmitted."
        )


class _StoppedAfterCapture(SystemExit):
    """The last worker exited and its evidence can be graded safely."""


@contextmanager
def _finish_current_attempt():
    """On a normal termination request, save the worker exit and stop before the next case."""
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL:
        yield
        return
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        if stopping:
            raise KeyboardInterrupt
        stopping = True
        with suppress(OSError):
            os.write(2, b"Stopping after this attempt. Press Ctrl+C to cancel now.\n")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
    if stopping:
        raise _StoppedAfterCapture(128 + signal.SIGTERM)


@_finish_current_attempt()
def run_attempt(trial, case, repeat, data_dir, timeout, hashes, expected_checkout):
    previous = latest_attempt(trial)
    if previous and (previous / "capture.json").is_file():
        if grade_attempt(case, previous, hashes)["status"] != "interrupted":
            return
        prior = read_object(previous / "capture.json")
        if not (prior.get("checkout") == prior.get("finished_checkout") == expected_checkout
                and prior.get("repeat") == repeat):
            raise ValueError("Interrupted attempt has a different repeat or checkout")
    elif previous:
        _check_abandoned_attempt(previous)
    number = int(previous.name.split("_")[1]) + 1 if previous else 1
    directory = trial / f"attempt_{number:02d}"
    workspace = directory / "work"
    inputs = workspace / "inputs"
    inputs.mkdir(parents=True)
    (workspace / "delivery").mkdir()
    for name in input_names(case):
        if name not in case.get("missing", []):
            shutil.copyfile(ROOT / "inputs" / name, inputs / name)
    (directory / "prompt.txt").write_text(render(case["request"], case, workspace), encoding="utf-8")
    if "reply" in case:
        rule = case["reply"]
        write_json(
            directory / "reply.json", {"match": rule["match"], "text": render(rule["text"], case, workspace)}
        )
    print(f"Running {case['id']} repeat {repeat}, attempt {number}", flush=True)
    revision = checkout()
    if revision != expected_checkout:
        raise ValueError("The checkout changed during the batch")
    started = now()
    clock = time.monotonic()
    code, expired = run_process(
        [sys.executable, str(Path(__file__).resolve()), "_worker", str(directory), data_dir],
        directory,
        timeout,
    )
    receipt = {}
    if expired and (directory / "result.json").exists():
        receipt["result_on_timeout"] = True
    if code == 75 and (directory / "result.json").is_file():
        result = read_object(directory / "result.json")
        if result.get("status") == "interrupted":
            receipt["interruption_sha256"] = json_sha256(result)
    write_json(
        directory / "capture.json",
        {
            "case": case["id"],
            "repeat": repeat,
            "mode": "live",
            "checkout": revision,
            "finished_checkout": checkout(),
            "workspace_at_start": str(workspace),
            "started_at": started,
            "finished_at": now(),
            "elapsed_seconds": round(time.monotonic() - clock, 3),
            "exit_code": code,
            "timed_out": expired,
            **receipt,
        },
    )
    if receipt:
        return grade_attempt(case, directory, hashes).get("pause_batch", False)
    return False


def evaluate(batch, manifest, cases, hashes, fingerprint):
    trials = []
    paused_after = None
    for name, repeat in read_plan(manifest, cases, fingerprint):
        trial = response_path(batch, name, repeat)
        if not trial.resolve().is_relative_to(batch.resolve()):
            raise ValueError(f"Trial outside batch: {trial}")
        attempts = attempts_for(trial)
        attempt = attempts[-1] if attempts else None
        history = []
        if attempt:
            result = grade_attempt(cases[name], attempt, hashes)
            capture = attempt / "capture.json"
            if capture.exists():
                try:
                    receipt = read_object(capture)
                    result["elapsed_seconds"] = receipt.get("elapsed_seconds")
                    result["checkout_matches"] = (
                        receipt.get("checkout") == receipt.get("finished_checkout") == manifest["checkout"]
                    )
                    if receipt.get("repeat") != repeat:
                        result["status"] = "fail"
                        result["issues"].append("Capture repeat differs from the plan")
                except (OSError, ValueError):
                    pass  # The grader already reports the unreadable receipt.
            for earlier in attempts[:-1]:
                prior = grade_attempt(cases[name], earlier, hashes)
                entry = {"attempt": str(earlier.relative_to(batch)), "status": prior["status"],
                         "reason": prior.get("reason")}
                history.append(entry)
                if prior["status"] == "missing" and not (earlier / "result.json").exists():
                    continue
                if prior["status"] == "interrupted":
                    receipt = read_object(earlier / "capture.json")
                    entry["elapsed_seconds"] = receipt.get("elapsed_seconds")
                    if (receipt.get("checkout") == receipt.get("finished_checkout") == manifest["checkout"]
                            and receipt.get("repeat") == repeat):
                        continue
                result["status"] = "fail"
                result["issues"].append("Earlier attempt was not a verified interruption")
            if (result["status"] == "interrupted" and result.get("pause_batch")
                    and result.get("checkout_matches")):
                paused_after = f"{name} repeat {repeat} ({result['reason']})"
        elif paused_after:
            result = {"status": "deferred", "issues": ["Batch paused after " + paused_after], "evidence": []}
        else:
            result = {"status": "missing", "issues": ["Trial has not run"], "evidence": []}
        trials.append(
            {
                "case": name,
                "repeat": repeat,
                "group": cases[name]["group"],
                "attempt_number": int(attempt.name.split("_")[1]) if attempt else None,
                "attempt": str(attempt.relative_to(batch)) if attempt else None,
                "prior_attempts": history,
                **result,
            }
        )
    counts = Counter(row["status"] for row in trials)
    return {
        "suite_sha256": fingerprint,
        "commit": manifest["checkout"]["commit"],
        "config": manifest["config"],
        "counts": dict(counts),
        "planned": len(trials),
        "assessed": counts["pass"] + counts["fail"],
        "interrupted_attempts": counts["interrupted"] + sum(
            earlier["status"] == "interrupted" for t in trials for earlier in t["prior_attempts"]
        ),
        "passed": counts["pass"] == len(trials),
        "trials": trials,
    }


def display(report):
    for row in report["trials"]:
        if row["status"] != "pass":
            print(f"{row['status']:7} {row['case']} repeat {row['repeat']}: " + " / ".join(row["issues"]))
    print(f"{report['counts'].get('pass', 0)} passed among {report['assessed']} assessed. "
          f"{report['planned']} planned. {report['counts']}")
    if report["interrupted_attempts"]:
        print(f"{report['interrupted_attempts']} interrupted attempts retained across all trials.")
    if report["counts"].get("interrupted"):
        print("Incomplete batch. Use run --resume after resolving the interruption.")


def report_exit_code(report):
    if report["passed"]:
        return 0
    if report["counts"].get("interrupted") and set(report["counts"]) <= {"pass", "interrupted", "deferred"}:
        return 75
    return 1


def same_tested_code(tested, revision):
    if tested == revision:
        return True
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", tested, revision], cwd=REPO)
    if ancestor.returncode != 0:
        return False
    cases = load_suite()[0]
    paths = git("diff", "--name-only", "--no-renames", "-z", tested, revision).split("\0")
    for name in filter(None, paths):
        path = Path(name)
        if path.parent != Path("evals/gold") or path.suffix != ".json" or path.stem not in cases:
            return False
        if not (REPO / path).is_file() or not read_object(REPO / path).get("judgment"):
            return False
        incumbent(cases[path.stem])  # Verify that the stored output won its recorded comparison.
    return True


def gate_errors(manifest, cases, revision, trials):
    issues = []
    if set(manifest["cases"]) != set(cases):
        issues.append("Full suite required for a push")
    tested = manifest["checkout"]["commit"]
    if manifest["checkout"]["changes"] or manifest.get("finished_checkout") != manifest["checkout"]:
        issues.append("Run did not start and finish at the same clean checkout")
    if not same_tested_code(tested, revision) or checkout() != {"commit": revision, "changes": []}:
        issues.append("The checked-out push commit must match the tested code and committed gold")
    if any(row.get("checkout_matches") is not True for row in trials):
        issues.append("One or more trials lack matching start and end checkout records")
    if any(row["status"] == "interrupted" for row in trials):
        issues.append("Interrupted trials still require a completed observation")
    return issues


def baseline_trials(batch, requested, cases, hashes, fingerprint, config):
    pointer = batch / "reviews" / "baseline.json"
    prior = read_object(pointer) if pointer.is_file() else None
    if requested is None and prior is None:
        return {}
    base = requested.resolve() if requested else Path(prior["directory"])
    if base == batch:
        raise ValueError("Use a distinct baseline batch")
    manifest = read_object(base / "batch.json")
    record = {"directory": str(base), "batch_sha256": json_sha256(manifest)}
    if prior and prior["batch_sha256"] != record["batch_sha256"]:
        raise ValueError("A different baseline is already bound to this candidate batch")
    if (
        manifest["config"] != config
        or manifest["checkout"]["changes"]
        or manifest.get("finished_checkout") != manifest["checkout"]
    ):
        raise ValueError("Baseline needs the same runtime and model settings and its own clean checkout")
    report = evaluate(base, manifest, cases, hashes, fingerprint)
    pairs = {}
    for row in report["trials"]:
        if (
            row["status"] not in {"pass", "fail"}
            or not row.get("checkout_matches")
            or not row.get("inputs_verified")
        ):
            continue
        if row["status"] == "pass":
            snapshot = output_snapshot(cases[row["case"]], base / row["attempt"])
        else:
            snapshot = {"failed_contract": row["issues"]}
        pairs[row["case"], row["repeat"]] = snapshot
    if requested is not None and record != prior:
        write_json(pointer, record)
    if not pairs:
        raise ValueError("No completed baseline trials to compare")
    return pairs


def review_batch(args, batch, manifest, report, cases, hashes, fingerprint):
    from aso_agents.asset_store import file_lock

    if (
        manifest["checkout"]["changes"]
        or manifest.get("finished_checkout") != manifest["checkout"]
        or not same_tested_code(report["commit"], git("rev-parse", "HEAD"))
    ):
        raise ValueError("Promotion requires completed trials of the same code from a clean commit")
    selected = set(args.case or manifest["cases"])
    if not selected.issubset(manifest["cases"]):
        raise ValueError("Requested case is outside this batch")
    lock = (REPO / git("rev-parse", "--git-path", "modal-aso-eval-gold.lock")).resolve()
    with file_lock(batch / ".review.lock"):
        baseline = baseline_trials(batch, args.baseline, cases, hashes, fingerprint, manifest["config"])
        pending = False
        ok = True
        for name in sorted(selected):
            trials = [r for r in report["trials"] if r["case"] == name]
            if any(t["status"] in {"interrupted", "deferred"} for t in trials):
                status = "pending a completed observation"
                pending = True
                print(f"{name}: {status}", flush=True)
                continue
            elif baseline and any((name, t["repeat"]) not in baseline for t in trials):
                status = "incomplete paired baseline"
            else:
                paired = [baseline[name, t["repeat"]] for t in trials] if baseline else None
                status = review_case(
                    batch, cases[name], fingerprint, report, trials, args.model, lock, now(), paired
                )
            print(f"{name}: {status}", flush=True)
            ok = ok and status in {"accepted", "promoted"}
    return 1 if not ok else 75 if pending else 0


def check_analysis_launcher(batch, config):
    """Exercise the configured launcher with this checkout before paying for model calls."""
    if not config.get("analysis_launcher_sha256"):
        return
    from aso_agents.analysis_process import analysis_launcher, analysis_timeout_seconds, run_program

    launcher = analysis_launcher()
    if launcher is None or file_sha256(launcher) != config["analysis_launcher_sha256"]:
        raise ValueError("Analysis launcher changed before the runtime check")
    with TemporaryDirectory(dir=batch, prefix=".launcher-") as tmp:
        trial = Path(tmp) / "repeat_01" / "attempt_01"
        work = trial / "work"
        folder = trial / "output" / "analysis"
        for path in (work / "inputs", work / "delivery", folder, trial / "tmp"):
            path.mkdir(parents=True)
        source = work / "inputs" / "probe.txt"
        answer = work / "delivery" / "probe.txt"
        source.write_bytes(b"launcher check\n")
        code = folder / "generated_code.py"
        code.write_text(
            "from pathlib import Path\n"
            f"Path({str(answer)!r}).write_bytes(Path({str(source)!r}).read_bytes())\n",
            encoding="utf-8",
        )
        process = run_program(
            [sys.executable, str(REPO / "aso_agents" / "analysis_runtime.py"), str(code),
             str(folder / "runtime_error.json")],
            directory=folder, timeout=analysis_timeout_seconds(),
            stdout_path=trial / "stdout.log", stderr_path=trial / "stderr.log",
        )
        if process.returncode or not answer.is_file() or answer.is_symlink() or answer.read_bytes() != b"launcher check\n":
            raise ValueError(
                f"Analysis launcher check failed (exit {process.returncode}). "
                "Check the interpreter, runtime path and workspace mounts before starting the suite."
            )


def run_batch(args, cases, hashes, fingerprint):
    from aso_agents.asset_store import file_lock

    if (args.timeout is not None and args.timeout < 1) or (args.repeats is not None and args.repeats < 1):
        raise ValueError("Timeout and repeats must be positive")
    batch = args.out.resolve()
    if args.resume:
        if not (batch / "batch.json").is_file():
            raise ValueError("Cannot resume without batch.json")
    else:
        config = configuration(args.data_dir)
        batch.mkdir(parents=True, exist_ok=False)
        try:
            check_analysis_launcher(batch, config)
        except BaseException:
            # Allow the operator to fix the setup and reuse the same output path.
            with suppress(OSError):
                batch.rmdir()
            raise
    with file_lock(batch / ".batch.lock"):
        manifest_path = batch / "batch.json"
        if args.resume:
            manifest = read_object(manifest_path)
            plan = read_plan(manifest, cases, fingerprint)
            config = configuration(args.data_dir or Path(manifest["config"]["data_dir"]))
            if args.case or args.repeats is not None or args.timeout is not None:
                raise ValueError("Resume uses the case selection, repeats and timeout recorded in batch.json")
            if config != manifest["config"] or checkout() != manifest["checkout"]:
                raise ValueError("Provider, runtime or checkout differs from the original batch")
            # A later worker can survive an earlier launcher. Check the entire
            # batch before spending on even the first retry. Keep the per-case
            # check as well, immediately before submission.
            for name, repeat in plan:
                previous = latest_attempt(response_path(batch, name, repeat))
                if previous and not (previous / "capture.json").is_file():
                    _check_abandoned_attempt(previous)
            check_analysis_launcher(batch, config)
        else:
            selection = list(dict.fromkeys(args.case or cases))
            manifest = {
                "version": 1,
                "mode": "live",
                "created_at": now(),
                "suite_sha256": fingerprint,
                "cases": selection,
                "repeats": args.repeats or 1,
                "timeout_seconds": args.timeout if args.timeout is not None else (
                    None if config["provider"] == "anthropic" or
                    uses_deepseek(config["provider"], config["controller_model"]) else 3600
                ),
                "checkout": checkout(),
                "config": config,
            }
            plan = read_plan(manifest, cases, fingerprint)
            write_json(manifest_path, manifest)
        try:
            for name, repeat in plan:
                pause = run_attempt(
                    response_path(batch, name, repeat),
                    cases[name],
                    repeat,
                    config["data_dir"],
                    manifest["timeout_seconds"],
                    hashes,
                    manifest["checkout"],
                )
                if pause:
                    print("Batch paused. Check provider credits and the spending plan before resuming.")
                    break
        except _StoppedAfterCapture:
            report = evaluate(batch, manifest, cases, hashes, fingerprint)
            write_json(batch / "report.json", report)
            pending = next((row for row in report["trials"]
                            if row["status"] in {"interrupted", "missing", "deferred"}), None)
            print(f"Saved {report['assessed']} assessed of {report['planned']} to {batch / 'report.json'}.")
            if pending:
                print(f"Next pending request is {pending['case']} repeat {pending['repeat']}.")
            raise
        # Preserve the original completion provenance on a later inspection/resume.
        if "finished_checkout" not in manifest:
            manifest.update(finished_at=now(), finished_checkout=checkout())
            write_json(manifest_path, manifest)
        report = evaluate(batch, manifest, cases, hashes, fingerprint)
        write_json(batch / "report.json", report)
        display(report)
        print(batch / "report.json")
        return report_exit_code(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="Validate cases and list the full plan without a provider")
    run = actions.add_parser("run", help="Start a real provider-backed batch using the normal CLI")
    run.add_argument(
        "--out", type=Path, required=True, help="New batch directory, or existing one with --resume"
    )
    run.add_argument("--case", action="append", help="Select case IDs; defaults to all requests")
    run.add_argument("--repeats", type=int, help="Independent trials per request (default 1)")
    run.add_argument("--timeout", type=int, help="Trial duration in seconds. No default deadline for DeepSeek or direct Claude, otherwise 3600.")
    run.add_argument("--data-dir", type=Path, help="Installed runtime and references")
    run.add_argument("--resume", action="store_true", help="Continue an interrupted batch")
    review = actions.add_parser(
        "review", help="Ask Codex to compare changed outputs and promote verified improvements"
    )
    review.add_argument("batch", type=Path)
    review.add_argument("--model", required=True, help="Codex model ID for the independent reviewer")
    review.add_argument("--case", action="append", help="Review only selected cases in this batch")
    review.add_argument(
        "--baseline", type=Path, help="Prior live batch with the same requests and provider configuration"
    )
    for cmd in ("grade", "gate"):
        sub = actions.add_parser(
            cmd,
            help="Regrade a batch offline"
            if cmd == "grade"
            else "Verify that a whole live batch passed on the commit being pushed",
        )
        sub.add_argument("batch", type=Path)
        sub.add_argument("--json", action="store_true")
        if cmd == "gate":
            sub.add_argument("--revision", default="HEAD", help="Git commit to be pushed")
    args = parser.parse_args(argv)
    try:
        cases, hashes, fingerprint = load_suite()
        if args.action == "list":
            for name, case in cases.items():
                print(f"{case['group']:12} {name:28} {case['gold']['type']}")
            print(f"{len(cases)} requests, suite sha256 {fingerprint}")
            return 0
        if args.action == "run":
            if set(args.case or ()) - cases.keys():
                raise ValueError("Unknown case selection")
            return run_batch(args, cases, hashes, fingerprint)
        batch = args.batch.resolve()
        manifest = read_object(batch / "batch.json")
        report = evaluate(batch, manifest, cases, hashes, fingerprint)
        if args.action == "review":
            return review_batch(args, batch, manifest, report, cases, hashes, fingerprint)
        if args.action == "gate":
            revision = git("rev-parse", "--verify", "--end-of-options", args.revision + "^{commit}")
            report["gate_errors"] = gate_errors(manifest, cases, revision, report["trials"])
            report["gate_errors"].extend(semantic_errors(batch, cases, fingerprint, report["trials"]))
            baseline = baseline_trials(batch, None, cases, hashes, fingerprint, manifest["config"])
            if baseline:
                for t in report["trials"]:
                    case = cases[t["case"]]
                    key = t["case"], t["repeat"]
                    if key not in baseline or t["status"] != "pass":
                        report["gate_errors"].append(f"{key}: incomplete paired comparison")
                        continue
                    after = output_snapshot(case, batch / t["attempt"])
                    status, _ = compare_outputs(batch, case, fingerprint, baseline[key], after)
                    if status not in {"better", "tie", "identical"}:
                        report["gate_errors"].append(f"{key}: {status} against the baseline")
            report["passed"] = report["passed"] and not report["gate_errors"]
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            display(report)
            for issue in report.get("gate_errors", []):
                print(issue)
        return report_exit_code(report)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        # Only the prompt, supplied inputs and the permitted user's reply go to the CLI.
        directory = Path(sys.argv[2])
        script = directory / "reply.json"
        from aso_agents.telemetry import evaluation_trace
        with evaluation_trace({"case_id": directory.parents[1].name}):
            sys.exit(
                worker(
                    directory,
                    "eval",
                    sys.argv[3],
                    scripted_reply=read_object(script) if script.exists() else None,
                )
            )
    sys.exit(main())
