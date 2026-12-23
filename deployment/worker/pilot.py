"""Launch the MODAL-ASO pilot or inspect a previous run."""
import argparse
from contextlib import nullcontext
from getpass import getpass
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
from time import sleep

import httpx

if __package__:
    from . import budget, journal, local, worker
else:
    import budget
    import journal
    import local
    import worker


def logs(directory, identifier, follow):
    """Read only structured session files, following new sessions after a restart."""
    if identifier and not re.fullmatch("[a-f0-9]{12}", identifier):
        raise SystemExit("Use the 12-character run or session ID.")
    positions = {}
    found = False
    while True:
        files = sorted(path for path in directory.glob("*.jsonl") if not path.is_symlink())
        if not identifier and not positions:
            positions.update((path, path.stat().st_size) for path in files[:-1])
        for path in files:
            if positions.get(path) == path.stat().st_size:
                continue
            with path.open("rb") as handle:
                handle.seek(positions.get(path, 0))
                while raw := handle.readline():
                    if not raw.endswith(b"\n"):
                        break
                    positions[path] = handle.tell()
                    try:
                        row = json.loads(raw)
                    except ValueError:
                        print("Skipped an incomplete event.")
                        continue
                    if identifier and identifier not in (row["session"], row["run"]):
                        continue
                    found = True
                    details = " ".join(f"{k}={v}" for k, v in row.items()
                                       if k not in ("utc", "session", "run", "event"))
                    print(row["utc"], row["run"] or row["session"], row["event"], details, flush=True)
        if not follow:
            if not found:
                print("No matching pilot log yet.")
            return
        sleep(0.5)


def saved_key():
    """Read just the literal OpenRouter assignment. Never execute the shell file."""
    path = Path.home() / ".config/modal-aso/llm-credentials.env"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return ""
    with os.fdopen(fd, encoding="utf-8") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise SystemExit("Use a private credentials file owned by this account with mode 0600.")
        for line in handle:
            match = re.fullmatch(r"""\s*(?:export\s+)?OPENROUTER_API_KEY\s*=\s*"""
                                 r"""(["']?)([A-Za-z0-9_.-]+)\1\s*(?:#.*)?""", line.strip())
            if match:
                return match[2]
    return ""


def project_key(log, *, no_budget=False):
    key = os.environ.get("MODAL_PROJECT_OPENROUTER_KEY", "").strip()
    if no_budget:
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        source = "environment" if key else "credentials_file"
        key = key or saved_key()
        if key:
            log.record("openrouter_key_loaded", source=source)
            return key
        if not sys.stdin.isatty():
            log.record("project_key_missing")
            raise SystemExit("Set OPENROUTER_API_KEY or save it in ~/.config/modal-aso/llm-credentials.env.")
        key = getpass("Paste your OpenRouter key (hidden), or press Enter to cancel: ").strip()
        if not key:
            log.record("project_key_empty")
            raise SystemExit("No key entered. Live mode cancelled.")
        return key
    if not key:
        if not sys.stdin.isatty():
            log.record("project_key_missing")
            raise SystemExit("No pilot key found. Set MODAL_PROJECT_OPENROUTER_KEY or start in an interactive terminal.")
        print("Live mode uses a separate key to keep pilot spending apart from benchmarks.\n"
              "Create one at https://openrouter.ai/settings/keys with a $50 total limit and no reset.\n"
              "The $50 is a spending cap. Checking the key makes no model call.", flush=True)
        key = getpass("Paste the pilot key here (input hidden), or press Enter to cancel: ").strip()
        if not key:
            log.record("project_key_empty")
            raise SystemExit("No key entered. Live mode cancelled before contacting OpenRouter. "
                             "Use ./pilot demo for a free preview.")
    if key == os.environ.get("OPENROUTER_API_KEY", "").strip():
        log.record("project_key_reused")
        raise SystemExit("The supplied key matches OPENROUTER_API_KEY. Create a separate pilot key at "
                         "https://openrouter.ai/settings/keys with a $50 total limit and no reset.")
    return key


def interactive(state, data, key, check, log, *, no_budget=False):
    job = log.request()
    print("Run ID", job.run, flush=True)
    request = input("Request: ").strip()
    if not request or len(request) > 4000 or "\x00" in request:
        job.record("invalid_request")
        raise SystemExit("Enter a request between 1 and 4,000 characters.")

    def exchange(message):
        if message["status"] == "progress":
            print(safe_text(message["line"]), flush=True)
        if message["status"] == "question":
            if message.get("background"):
                print(safe_text(message["background"]))
            answers = []
            for i, question in enumerate(message["questions"]):
                print(safe_text(question))
                if message.get("explanations"):
                    print("Why we’re asking")
                    print(safe_text(message["explanations"][i]))
                answer = input("Answer: ").strip()
                if not answer or len(answer) > 2000 or "\x00" in answer:
                    job.record("invalid_answer")
                    return {"cancel": True}
                answers.append(answer)
            return {"answers": answers}
        return {}

    try:
        job.record("submitted")
        if check(job):
            if key:
                print("Working. Watch progress in a second terminal with ./pilot logs -f", job.run, flush=True)
            result = worker.run_request(state, data, request, exchange, (key,) if key else (), job, no_budget=no_budget)
        else:
            result = {"status": "paused"}
        job.record("worker_result", status=result["status"])
        print("Request status", result["status"])
        if "report" in result:
            print(safe_text(result["report"]))
        if result["status"] != "complete":
            raise SystemExit(1)
    except (KeyboardInterrupt, EOFError):
        job.record("operator_stop")
        raise


def safe_text(value):
    # Do not interpret escape sequences in a model response as terminal commands.
    return "".join(c for c in value if c.isprintable() or c in "\n\t")


def run(args, state, log):
    mode = args.command
    demo = mode == "demo" or args.demo
    no_budget = not demo and getattr(args, "no_budget", False)
    if demo:
        print("Scripted demo. No model calls or charges.", flush=True)
    elif no_budget:
        log.record("budget_disabled")
        print("Using OpenRouter with no pilot spending cap. Only submit public data.", flush=True)
    elif mode in ("live", "ask"):
        print("Live pilot. Use public data only. Submitting a request spends project credits.", flush=True)
    key = project_key(log, no_budget=no_budget) if not demo and mode in ("live", "ask") else None
    if mode == "serve":
        required = ("MODAL_SPACE_ID", "MODAL_WORKER_TOKEN", "MODAL_SPACE_HF_TOKEN", "MODAL_PROJECT_OPENROUTER_KEY")
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            log.record("missing_settings", names=missing)
            raise SystemExit("Configure the private Space first. Missing " + ", ".join(missing))
    runtime = nullcontext(None) if demo else worker.checked_worker(state, args.data, log)
    with runtime as data:
        if mode == "check":
            return
        with httpx.Client(timeout=15, trust_env=False) as client:
            if mode == "serve":
                return worker.connect(client, state, data, os.environ, log)
            plan = None
            if not demo and not no_budget:
                with log.stage("spending_plan"):
                    plan = budget.initialize(state / "budget")

            def check(job):
                return demo or worker.ready(client, key, plan, job)

            if mode == "ask":
                return interactive(state, data, key, check, log, no_budget=no_budget)
            with local.browser(args.port, demo, log) as (host, auth):
                worker.poll(client, state, data, lambda job: (host, check(job)), auth,
                            () if demo else (key,), log, local=True, no_budget=no_budget)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="Verify assets and isolation offline.")
    demo = commands.add_parser("demo", help="Local browser with scripted replies, free.")
    live = commands.add_parser("live", help="Local browser with OpenRouter.")
    for browser in (demo, live):
        browser.add_argument("--port", type=int, default=7860)
    ask = commands.add_parser("ask", help="Enter one request and any follow-ups in this terminal.")
    ask.add_argument("--demo", action="store_true", help="Use scripted replies without a key.")
    for command in (live, ask):
        command.add_argument("--no-budget", action="store_true",
                             help="Use the existing OpenRouter key without a local spending cap.")
    commands.add_parser("serve", help="Poll your existing private Hugging Face Space.")
    reader = commands.add_parser("logs", help="Show the latest session or a specific run ID.")
    reader.add_argument("id", nargs="?")
    reader.add_argument("-f", "--follow", action="store_true")
    parser.set_defaults(demo=False)
    args = parser.parse_args()
    args.command = args.command or ("serve" if args.serve else "check")
    state = args.state.resolve()
    if args.command == "logs":
        try:
            logs(state / "logs", args.id, args.follow)
        except KeyboardInterrupt:
            pass
        return
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.stat().st_mode & 0o077 or (state / "budget").is_symlink():
        raise SystemExit("Use a private worker state directory with mode 0700.")
    log = journal.Journal.start(state, "ask_demo" if args.demo else args.command)
    print("Session", log.session, "· Logs", log.path, flush=True)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    try:
        run(args, state, log)
    except (KeyboardInterrupt, EOFError):
        log.record("session_stopped")
        print("\nPilot stopped.")
    except SystemExit:
        log.record("session_stopped")
        raise
    except budget.ProjectKeyError as exc:
        log.record("session_stopped")
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        log.error("session", exc)
        if isinstance(exc, BlockingIOError):
            raise SystemExit("Another worker holds the lock. Stop that worker first.") from None
        if isinstance(exc, OSError) and exc.errno == 98:
            raise SystemExit("Port in use. Choose another with --port 7861.") from None
        raise SystemExit(f"Pilot stopped ({type(exc).__name__}). Inspect the log for session {log.session}.") from None
    else:
        log.record("session_finished")


if __name__ == "__main__":
    main()
