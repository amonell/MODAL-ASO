"""Browser tests use the installed live model by default. Submitted requests spend credits."""
import argparse
from contextlib import suppress
import fcntl
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from time import sleep

from .browser import SIZES, Visit, check, chrome, safe, site
from .checks import CASES, exercise
from .drive import drive
from .evidence import create, model_summary, next_step, now, recent, review, summarize, trim
from .live import CODEX_REQUESTS, REQUESTS, live_request


def parser():
    cli = argparse.ArgumentParser(prog="ui-test", description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    queue = cmds.add_parser("next", help="Submit one billed request and wait for Codex review before advancing")
    run = cmds.add_parser("run", help="Run one billed request, or choose --offline for scripted cases")
    run.add_argument("case", choices=[*CASES, "all", "demo"], nargs="?",
                     help="all runs each live request. Use --offline for the scripted cases, or demo for the installed demo.")
    for command in (queue, run):
        source = command.add_mutually_exclusive_group()
        source.add_argument("--offline", action="store_true", help="Use scripted cases without model calls")
        source.add_argument("--request", help="Submit this public request through the live form")
    repeat = run.add_mutually_exclusive_group()
    repeat.add_argument("--cycles", type=int, default=1)
    repeat.add_argument("--forever", action="store_true", help="Repeat billed requests until stopped, unless offline")
    console = cmds.add_parser("drive", help="Open one live tab. Submitting uses credits.")
    mode = console.add_mutually_exclusive_group()
    mode.add_argument("--fixture", choices=[c for c in CASES if c != "activity"])
    mode.add_argument("--offline", action="store_true", help="Open the manual fixture")
    mode.add_argument("--demo", action="store_true", help="Start the installed scripted pilot")
    mode.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--report", type=Path, help="Open one saved standalone report.html with networking blocked")
    console.add_argument("--allow-billing", action="store_true", help=argparse.SUPPRESS)
    for command in (queue, run, console):
        command.add_argument("--size", choices=SIZES)
        command.add_argument("--headed", action="store_true")
    status = cmds.add_parser("status", help="List recent attempts and separate review decisions")
    status.add_argument("--pending", action="store_true")
    verdict = cmds.add_parser("review", help="Record observations after reading a run's evidence")
    verdict.add_argument("id")
    verdict.add_argument("verdict", choices=["pass", "issue", "uncertain"])
    for field in ("layout", "copy", "results"):
        verdict.add_argument("--" + field, required=True)
    return cli


def attempt(directory, args, case, size, mode, step=None):
    root, info = create(directory, case, mode, size, step)
    visit = None

    def expired(*_):
        raise TimeoutError("Browser scenario exceeded two minutes")

    if case == "live":
        print("LIVE · Submitting uses OpenRouter credits. One request can make multiple calls.", flush=True)
    elif args.command != "drive":
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(120)
    try:
        with chrome(getattr(args, "headed", False)) as browser:
            info["browser"] = browser.version
            visit = Visit(browser, root, size)
            try:
                if case == "html":
                    visit.open_html(args.report)
                    info["outcome"] = drive(visit, case)
                else:
                    with site(root, case) as link:
                        visit.open(link)
                        if args.command == "drive":
                            info["outcome"] = drive(visit, case)
                        elif case == "live":
                            info["outcome"] = live_request(visit, args.prompt)
                        else:
                            exercise(visit, case)
                            info["outcome"] = "passed"
                check(not visit.errors, "Browser errors. See events.jsonl")
            except Exception:
                if visit.page:
                    with suppress(Exception):
                        visit.capture("failure-screen")
                raise
    except KeyboardInterrupt:
        info["outcome"] = "interrupted"
        raise
    except Exception as exc:
        info["outcome"] = "failed"
        info["failure"] = type(exc).__name__ + " " + safe(str(exc))[:800]
        print(info["failure"], file=sys.stderr, flush=True)
    finally:
        signal.alarm(0)
        if visit:
            info.update(run=visit.run, screenshots=len(visit.shots), errors=visit.errors)
        info.update(ended=now().isoformat())
        summarize(root, info)
        if case == "live":
            print(model_summary(info))
            if info.get("outcome") == "unresolved" and info.get("failure"):
                print(info["failure"], file=sys.stderr)
        print(f"{case} · {size} · {info['outcome']} · review pending", flush=True)
    return info["outcome"]


def main():
    args = parser().parse_args()
    directory = Path(os.getenv("MODAL_UI_OUTPUT", "runs/ui-test")).absolute()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(not directory.is_symlink() and not directory.stat().st_mode & 0o077 and directory.stat().st_uid == os.getuid(),
          "Use a private test directory with mode 0700")
    if args.command == "status":
        count = 0
        for root, row in recent(directory):
            if args.pending and row["review"] != "pending":
                continue
            details = " · " + model_summary(row) if row["case"] == "live" else ""
            print(root.name, row["size"], row["mode"], row["outcome"], row["review"] + details)
            count += 1
            if count == 20:
                break
        return 0
    if args.command == "review":
        check(Path(args.id).name == args.id, "Supply a run ID, without a path")
        review(directory / args.id, args)
        return 0

    if args.command == "drive":
        case = ("html" if args.report else "demo" if args.demo else "manual" if args.offline
                else args.fixture or "live")
        mode = "saved" if case == "html" else case if case in ("live", "demo") else "interactive"
        result = attempt(directory, args, case, args.size or "desktop", mode)
        return int(result in ("failed", "incomplete", "unresolved"))

    if args.request is not None:
        args.request = args.request.strip()
        check(args.request and len(args.request.encode("utf-16-le")) <= 8000,
              "Use a public request of 1 to 4,000 characters")
        check(not getattr(args, "case", None), "Use --request without a named case or all")
    if args.command == "next":
        with (directory / "next.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (directory / "STOP").exists():
                print("STOP found. No case started.")
                return 0
            mode = "codex" if args.offline else "codex-live"
            step = next_step(directory, mode)
            if step is None:
                return 0
            if args.offline:
                cycle, index = divmod(step, len(CASES))
                case = list(CASES)[index]
            else:
                case, cycle = "live", step
                args.prompt = args.request or CODEX_REQUESTS[step % len(CODEX_REQUESTS)]
            result = attempt(directory, args, case, args.size or rotated(case, cycle), mode, step)
            return int(result not in ("passed", "delivered", "cancelled"))

    check(args.cycles > 0, "Provide a positive number of cycles")
    if args.case in CASES:
        check(args.offline, f"{args.case} is scripted. Use run --offline {args.case}")
    if not args.offline and args.case != "demo":
        count = args.cycles * (len(REQUESTS) if args.case == "all" else 1)
        index = 0
        while args.forever or index < count:
            if (directory / "STOP").exists():
                print("STOP found. No more cases will start.")
                return 0
            args.prompt = args.request or REQUESTS[index % len(REQUESTS)]
            if attempt(directory, args, "live", args.size or rotated("live", index), "live") != "delivered":
                return 1
            index += 1
            if args.forever:
                sleep(2)
        return 0

    args.case = args.case or "all"
    soak = args.forever or args.cycles > 1
    check(not soak or args.case != "demo", "Use run --offline for repeated scripted tests.")
    cycle = failures = 0
    while args.forever or cycle < args.cycles:
        for case in CASES if args.case == "all" else [args.case]:
            if (directory / "STOP").exists():
                print("STOP found. No more cases will start.")
                return int(bool(failures))
            size = args.size or rotated(case, cycle)
            mode = "soak" if soak else "demo" if case == "demo" else "offline"
            if attempt(directory, args, case, size, mode) != "passed":
                failures += 1
                if soak:
                    return 1
            if soak:
                trim(directory)
        cycle += 1
        if args.forever:
            sleep(2)
    return int(bool(failures))


def rotated(case, cycle):
    sizes = list(SIZES)
    return sizes[(sizes.index(CASES.get(case, "desktop")) + cycle) % len(sizes)]


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with TemporaryDirectory(prefix="mui-") as tmp:
            os.environ["TMPDIR"] = tmp
            sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (AssertionError, OSError) as exc:
        sys.exit(safe(exc))
