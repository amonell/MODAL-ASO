"""Private per-session event logs. The caller supplies only fixed labels and counts."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import stat
from time import monotonic


def utc():
    return datetime.now(timezone.utc)


def new_id():
    return secrets.token_hex(6)


class Journal:
    def __init__(self, path=None, session=None, run=None):
        self.path, self.session, self.run = path, session, run

    @classmethod
    def start(cls, state, mode):
        directory = state / "logs"
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.is_symlink() or directory.stat().st_mode & 0o077:
            raise ValueError("Use a private logs directory.")
        session = new_id()
        path = directory / f"{utc():%Y%m%dT%H%M%S%fZ}-{session}.jsonl"
        with path.open("xb"):
            pass
        path.chmod(0o600)
        journal = cls(path, session)
        revision = os.getenv("MODAL_PILOT_BUILD", "")
        journal.record("session_started", mode=mode, pid=os.getpid(),
                       build=revision if re.fullmatch("[0-9a-f]{7,40}", revision) else "checkout")
        return journal

    def request(self, run=None):
        if not isinstance(run, str) or not re.fullmatch("[a-f0-9]{12}", run):
            run = new_id()
        return Journal(self.path, self.session, run)

    def record(self, event, **fields):
        if self.path is None:
            return
        row = dict(utc=utc().isoformat(timespec="milliseconds"), session=self.session,
                   run=self.run, event=event, **fields)
        # A single append per event from the parent or trusted controller. No
        # open handle is inherited by subprocesses or carried across requests.
        line = (json.dumps(row, separators=(",", ":")) + "\n").encode()
        fd = os.open(self.path, os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode) or os.write(fd, line) != len(line):
                raise OSError("Unable to append a complete diagnostic event.")
        finally:
            os.close(fd)

    def error(self, stage, exc):
        # Error strings can contain request text, filesystem paths and credentials.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        status = getattr(exc, "status_code", status)
        kind = type(exc).__name__
        details = {"error": kind if re.fullmatch(r"[A-Za-z]{1,60}", kind) else "Exception"}
        if type(status) is int:
            details["http"] = status
        if isinstance(exc, OSError) and type(exc.errno) is int:
            details["errno"] = exc.errno
        frame = exc.__traceback__
        while frame:
            source = Path(frame.tb_frame.f_code.co_filename)
            if source.is_relative_to("/app/aso_agents") and re.fullmatch(r"\w+\.py", source.name):
                details["source"] = f"{source.relative_to('/app')}:{frame.tb_lineno}"
            elif source.name in {"worker.py", "run.py", "pilot.py", "budget.py", "server.py", "isolate.py", "local.py"}:
                details["source"] = f"{source.name}:{frame.tb_lineno}"
            frame = frame.tb_next
        self.record("error", stage=stage, **details)

    @contextmanager
    def stage(self, name, *, quiet=False):
        start = monotonic()
        if not quiet:
            self.record("started", stage=name)
        try:
            yield
        except (Exception, SystemExit) as exc:
            self.error(name, exc)
            raise
        if not quiet:
            self.record("finished", stage=name, ms=int((monotonic() - start) * 1000))


OFF = Journal()
