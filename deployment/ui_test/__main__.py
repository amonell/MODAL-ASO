"""Run offline browser scenarios, interact with a pilot, or record a Codex review."""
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
from .evidence import create, next_step, now, recent, review, summarize, trim


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    cmds.add_parser("next", help="Run one offline case for Codex. Wait for its review before advancing.")
    run = cmds.add_parser("run", help="Exercise the real browser offline")
    run.add_argument("case", choices=[*CASES, "all", "demo"], nargs="?", default="all")
    repeat = run.add_mutually_exclusive_group()
    repeat.add_argument("--cycles", type=int, default=1)
    repeat.add_argument("--forever", action="store_true", help="Rotate screen sizes until Ctrl+C, STOP or failure")
    console = cmds.add_parser("drive", help="One private interactive tab. Type help for actions.")
    mode = console.add_mutually_exclusive_group()
    mode.add_argument("--fixture", choices=[c for c in CASES if c != "activity"], default="manual")
    mode.add_argument("--demo", action="store_true", help="Start the installed scripted pilot")
    mode.add_argument("--live", action="store_true", help="Start the installed paid pilot once")
    mode.add_argument("--report", type=Path, help="Open one saved standalone report.html with networking blocked")
    console.add_argument("--allow-billing", action="store_true", help="Acknowledge one live request can spend credits")
    for command in (run, console):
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

    if args.command != "drive":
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
                        if args.command != "drive":
                            exercise(visit, case)
                            info["outcome"] = "passed"
                        else:
                            info["outcome"] = drive(visit, case)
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
            print(root.name, row["size"], row["mode"], row["outcome"], row["review"])
            count += 1
            if count == 20:
                break
        return 0
    if args.command == "review":
        check(Path(args.id).name == args.id, "Supply a run ID, without a path")
        review(directory / args.id, args)
        return 0

    if args.command == "next":
        with (directory / "next.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (directory / "STOP").exists():
                print("STOP found. No case started.")
                return 0
            step = next_step(directory)
            if step is None:
                return 0
            cycle, index = divmod(step, len(CASES))
            case = list(CASES)[index]
            return int(attempt(directory, args, case, rotated(case, cycle), "codex", step) != "passed")

    if args.command == "drive":
        check(args.live == args.allow_billing, "Use --live and --allow-billing together only for an authorized paid test")
        case = "html" if args.report else "live" if args.live else "demo" if args.demo else args.fixture
        mode = "saved" if case == "html" else case if case in ("live", "demo") else "interactive"
        result = attempt(directory, args, case, args.size or "desktop", mode)
        return int(result in ("failed", "incomplete", "unresolved"))

    check(args.cycles > 0, "Provide a positive number of cycles")
    soak = args.forever or args.cycles > 1
    check(not soak or args.case != "demo", "Use run all for repeated tests. The installed demo writes persistent operator logs.")
    cycle = failures = 0
    while args.forever or cycle < args.cycles:
        for case in CASES if args.case == "all" else [args.case]:
            if soak and (directory / "STOP").exists():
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
