"""Capture fresh MODAL-ASO runs using the local WSL runtime."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


SANDBOX = Path(__file__).resolve().parent
REPO = SANDBOX.parent
PROMPTS = SANDBOX / "prompts"
DEFAULT_CASES = ("mef2c", "angpt2")
RUN_FLAGS = ("--mode", "agentic", "--agentic-max-steps", "120",
             "--router-max-steps", "25", "--router-log-tool-calls", "--raw-cli", "--no-stream-ui")
RECORDED_SETTINGS = (
    "ASO_LLM_PROVIDER", "OPENROUTER_MODEL", "OPENROUTER_REASONING_EFFORT",
    "OPENROUTER_ONLY_PROVIDERS", "OPENROUTER_PROVIDER_ORDER", "OPENROUTER_PROVIDER_SORT",
    "OPENROUTER_ZDR", "OPENROUTER_DATA_COLLECTION", "ASO_LLM_TRANSPORT_RETRIES",
    "ASO_GOAL_INTAKE_MODEL", "ASO_REQUEST_WORKBENCH_MODEL",
    "ASO_WORKBENCH_RESPONSE_MODEL", "ASO_SANDBOX_ANALYSIS_MODEL",
    "ASO_ANSWER_WEB_SEARCH_MODEL",
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def read_prompt(path):
    return path.read_bytes().decode("utf-8")


def exon_clarification_reply(question, prompt):
    if "Proceed using the reference-mapped exon?" in question:
        return None
    exon_numbers = r"\bexons?\s+(\d+)\b"
    prompt_exons = list(dict.fromkeys(re.findall(exon_numbers, prompt, flags=re.IGNORECASE)))
    asked_exons = re.findall(exon_numbers, question, flags=re.IGNORECASE)
    if (not prompt_exons or not re.search(r"\bexons?\b", question, flags=re.IGNORECASE)
            or not set(asked_exons) <= set(prompt_exons)):
        return None
    exons = list(dict.fromkeys(asked_exons)) or prompt_exons
    transcript_id = r"ENST\d+(?:\.\d+)?"
    numbering = re.search(rf"\b({transcript_id})\s+for exon numbering\b", prompt, re.IGNORECASE)
    transcripts = list(dict.fromkeys(re.findall(transcript_id, prompt, flags=re.IGNORECASE)))
    transcript = numbering[1] if numbering else transcripts[0] if len(transcripts) == 1 else None
    reply = ", ".join(f"exon {number}" for number in exons).capitalize()
    if transcript:
        reply += f", using {transcript} for exon numbering"
    reply += "."
    for number in exons:
        location = re.search(
            rf"\bExon {number}\b[^.!?]*(?:GRCh\d+|hg\d+)\s+chr[\w]+:[\d,]+\s*[-–]\s*[\d,]+[^.!?]*",
            prompt, flags=re.IGNORECASE,
        )
        if location:
            reply += f" {location[0].strip()}."
    return reply


def run_repeat(command, run_dir, env, *, interactive=False):
    result_path = run_dir / "result.json"
    with (run_dir / "console.log").open("wb") as log:
        with subprocess.Popen(
            command, cwd=REPO, env=env, stdin=None if interactive else subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        ) as process:
            try:
                exit_code = process.wait()
            except KeyboardInterrupt:
                # The worker may be waiting on external tools in the same process group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    return exit_code, result


class GapmerReportBlocked(SystemExit):
    """Stop the worker before the controller can retry the blocked report."""


def worker(run_dir, case, data_dir, *, interactive=False):
    sys.path.insert(0, str(REPO))
    from aso_agents.cli import _run

    prompt = read_prompt(run_dir / "prompt.txt")
    reply_used = False
    exon_reply_used = False

    def clarify(*, questions, context):
        nonlocal reply_used, exon_reply_used
        question = questions[0] if len(questions) == 1 else ""
        replay_context = (
            case == "mef2c" and not reply_used
            and re.search(r"\b(tissue|cell type|disease model|broad baseline|biological context)\b",
                          question, flags=re.IGNORECASE)
            and not re.search(r"\b(transcript|genome build|assembly|coordinate|chemistry)\b",
                              question, flags=re.IGNORECASE)
        )
        exon_replies = [exon_clarification_reply(question, prompt) for question in questions] if not exon_reply_used else []
        answers = None
        if interactive:
            answers = []
            with open(os.ttyname(sys.stdin.fileno()), "w", encoding="utf-8") as terminal:
                print(f"\n{case} {run_dir.name} needs clarification.", file=terminal, flush=True)
                for question in questions:
                    print(f"\n{question}\nAnswer (blank to leave unanswered): ", end="", file=terminal, flush=True)
                    answer = sys.stdin.readline().strip()
                    if not answer:
                        answers = None
                        break
                    answers.append({"question": question, "answer": answer})
        elif replay_context:
            answers = [{"question": question, "answer": read_prompt(run_dir / "reply.txt")}]
            reply_used = True
        elif exon_replies and all(exon_replies):
            answers = [{"question": question, "answer": reply} for question, reply in zip(questions, exon_replies)]
            exon_reply_used = True
        with (run_dir / "clarifications.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"questions": questions, "context": context,
                                  "reply": answers[0]["answer"] if answers else None,
                                  "answers": answers},
                                 default=str) + "\n")
        return answers

    args = ["--output-dir", str(run_dir / "output"), *RUN_FLAGS]
    if data_dir:
        args.extend(["--data-dir", str(data_dir)])
    def stop_on_gapmer_report_block(event):
        if event.get("type") != "tool_result" or event.get("tool") != "tool_build_report_payload":
            return
        result = event.get("result")
        if (isinstance(result, dict) and result.get("status") == "blocked"
                and result.get("error") == "design_execution_pending"
                and result.get("requested_branches") == ["gapmer"]):
            raise GapmerReportBlocked(result)

    try:
        return _run(
            [*args, "--", prompt],
            clarification_resolver=clarify,
            result_callback=lambda result: write_json(run_dir / "result.json", result),
            event_callback=stop_on_gapmer_report_block,
        )
    except GapmerReportBlocked as exc:
        result = exc.code
        write_json(run_dir / "result.json", {
            "status": "fatal",
            "state_path": result.get("state_path"),
            "error": {
                "kind": "gapmer_report_expectation",
                "tool": "tool_build_report_payload",
                "code": result["error"],
                "requested_branches": result["requested_branches"],
                "message": result.get("message"),
            },
        })
        print("Report blocked: expected gapmer execution records.", flush=True)
        return 1


def main():
    prompt_paths = {
        path.stem: path for path in sorted(PROMPTS.glob("*.txt"))
        if path.is_file() and not path.stem.endswith("_reply")
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(prompt_paths), action="append",
                        help="Run only the specified cases from the prompts folder")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, help="Existing MODAL-ASO runtime data directory")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without starting MODAL-ASO")
    parser.add_argument("--interactive", action="store_true",
                        help="Answer agent clarification questions yourself in the terminal")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    cases = tuple(dict.fromkeys(args.case or DEFAULT_CASES))
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    data_dir = args.data_dir.resolve() if args.data_dir else None
    if args.worker:
        return worker(args.worker, cases[0], data_dir, interactive=args.interactive)

    for case in cases:
        if case not in prompt_paths:
            parser.error(f"missing prompt file for case {case!r}: {PROMPTS / (case + '.txt')}")

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch = SANDBOX / "captures" / batch_id
    # Rotate the starting prompt to spread early and late positions across cases.
    plan = [(cases[(index + repeat - 1) % len(cases)], repeat)
            for repeat in range(1, args.repeats + 1) for index in range(len(cases))]
    if args.dry_run:
        for case, repeat in plan:
            print(batch / case / f"repeat_{repeat:02d}")
        return 0
    if sys.platform != "linux":
        parser.error("run this script using the existing MODAL-ASO Python environment inside WSL2")
    if args.interactive and not sys.stdin.isatty():
        parser.error("--interactive requires a terminal for standard input")

    prompts = {case: read_prompt(prompt_paths[case]) for case in cases}
    reply = read_prompt(PROMPTS / "mef2c_reply.txt") if "mef2c" in cases else None
    env = os.environ.copy()
    env["MODAL_ASO_SKIP_RUNTIME_INSTALL"] = "1"
    lock_root = env.get("ASO_RESOURCE_LOCK_ROOT", "").strip()
    env["ASO_RESOURCE_LOCK_ROOT"] = lock_root or f"/tmp/modal-aso-resource-locks-{os.getuid()}"
    batch.mkdir(parents=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    working_tree = subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                                  capture_output=True, text=True, check=True).stdout.splitlines()
    write_json(batch / "batch.json", {
        "batch_id": batch_id, "plan": plan, "git_revision": revision,
        "git_status": working_tree, "python": sys.executable, "python_version": platform.python_version(),
        "platform": platform.platform(), "run_flags": RUN_FLAGS, "data_dir": data_dir,
        "resource_lock_root": env["ASO_RESOURCE_LOCK_ROOT"],
        "interactive": args.interactive,
        "model_environment": {key: env[key] for key in RECORDED_SETTINGS if key in env},
    })
    incomplete = 0
    for case, repeat in plan:
        run_dir = batch / case / f"repeat_{repeat:02d}"
        run_dir.mkdir(parents=True)
        scratch = run_dir / "tmp"
        scratch.mkdir()
        (run_dir / "prompt.txt").write_bytes(prompts[case].encode("utf-8"))
        if case == "mef2c":
            (run_dir / "reply.txt").write_bytes(reply.encode("utf-8"))
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(run_dir),
                   "--case", case]
        if data_dir:
            command.extend(["--data-dir", str(data_dir)])
        if args.interactive:
            command.append("--interactive")
        print(f"Running {case} repeat {repeat}: {run_dir}", flush=True)
        started = datetime.now(timezone.utc).isoformat()
        start_time = time.monotonic()
        try:
            exit_code, result = run_repeat(command, run_dir, {**env, "TMPDIR": str(scratch)},
                                           interactive=args.interactive)
        except KeyboardInterrupt:
            exit_code, result = 130, {"status": "interrupted"}
        elapsed_seconds = time.monotonic() - start_time
        status = result.get("status")
        capture = {
            "case": case, "repeat": repeat, "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed_seconds,
            "exit_code": exit_code, "status": status,
        }
        if result.get("error") is not None:
            capture["error"] = result["error"]
        write_json(run_dir / "capture.json", capture)
        incomplete += exit_code != 0 or status not in {"run_complete", "completed"}
        error = result.get("error")
        error_kind = (error.get("kind") or error.get("error")) if isinstance(error, dict) else ""
        detail = f" [{error_kind}]" if error_kind else ""
        print(f"  {status or 'no result'}{detail} (exit {exit_code}, {elapsed_seconds:.1f}s elapsed)", flush=True)
        if error_kind in {"insufficient_information", "exon_target_declined"} and error.get("message"):
            print(f"  {error['message']}", flush=True)
        if status == "interrupted":
            return exit_code
    print(f"Captured {len(plan)} attempts; {incomplete} did not complete. {batch}")
    return int(incomplete > 0)


if __name__ == "__main__":
    sys.exit(main())
