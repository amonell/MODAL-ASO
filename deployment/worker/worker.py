"""Poll one private Space from a Linux MODAL-ASO host. No inbound server."""
from contextlib import contextmanager
from decimal import Decimal
import sqlite3
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import httpx

if __package__:
    from . import budget
    from .isolate import controller
else:
    import budget
    from isolate import controller


def checked_host(info, repo):
    host = info.get("host", "")
    if (info.get("private") is not True or info.get("id") != repo or info.get("sdk") != "docker"
            or not re.fullmatch(r"https://[a-z0-9-]+\.hf\.space", host)):
        raise ValueError("Check the private Docker Space and its host.")
    return host


def post(client, url, auth, data):
    response = client.post(url + "/api/worker", headers=auth, json=data)
    response.raise_for_status()
    return response.json()


@contextmanager
def launch(state, data, private, *, check=False):
    with TemporaryDirectory(dir=state) as tmp:
        args = controller(Path(tmp), data, state / "budget")
        with subprocess.Popen(args, env={}, text=True, encoding="utf8",
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=None if check else subprocess.DEVNULL) as proc:
            try:
                write(proc, {**private, "model": budget.MODEL, "endpoint": budget.ENDPOINT})
                yield proc
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def write(proc, value):
    proc.stdin.write(json.dumps(value) + "\n")
    proc.stdin.flush()


def serve(proc, exchange, credentials, *, timeout=3600):
    """Poll for cancellation and let the controller wait for explicit clarifications."""
    deadline = monotonic() + timeout
    message = {"status": "running"}
    with selectors.DefaultSelector() as events:
        events.register(proc.stdout, selectors.EVENT_READ)
        while monotonic() < deadline:
            if events.select(timeout=3):
                raw = proc.stdout.readline(3_100_000)
                if not raw.endswith("\n"):
                    return {"status": "failed"}
                message = json.loads(raw)
                if any(secret and secret in raw for secret in credentials):
                    return {"status": "failed"}
                if message.get("status") in ("failed", "paused", "complete", "out_of_scope"):
                    return message
                if message.get("status") != "question":
                    return {"status": "failed"}
            response = exchange(message)
            if response.get("cancel"):
                return {"status": "cancelled"}
            if "answers" in response:
                write(proc, response)
                message = {"status": "running"}
                if exchange(message).get("cancel"):
                    return {"status": "cancelled"}
    return {"status": "timeout"}


def get(client, url, headers=None):
    response = client.get(url, headers=headers)
    response.raise_for_status()
    return json.loads(response.content, parse_float=Decimal)


def connect(client, state, data, config):
    repo = config["MODAL_SPACE_ID"]
    hf, token, key = (config[name] for name in ("MODAL_SPACE_HF_TOKEN", "MODAL_WORKER_TOKEN",
                                              "MODAL_PROJECT_OPENROUTER_KEY"))
    if (not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repo)
            or not hf or len(token) < 32 or not key or len({hf, token, key}) != 3
            or key == config.get("OPENROUTER_API_KEY")):
        raise ValueError("Check the pilot settings and use separate credentials.")
    plan = budget.initialize(state / "budget")
    auth = {"Authorization": "Bearer " + hf}
    worker_auth = {**auth, "X-Worker-Token": token}
    router = "https://openrouter.ai/api/v1/"

    def check():
        host = checked_host(get(client, "https://huggingface.co/api/spaces/" + repo, auth), repo)
        meta = get(client, router + "key", {"Authorization": "Bearer " + key})["data"]
        ready = budget.validate_key(meta) and budget.available(plan)
        if ready:
            budget.validate_catalog(get(client, router + "models/" + budget.MODEL + "/endpoints")["data"])
        return host, ready

    next_check = 0
    while True:
        if monotonic() >= next_check:
            host, ready = check()
            next_check = monotonic() + 60
        claim = post(client, host, worker_auth, {"ready": ready})
        if not claim:
            sleep(4)
            continue

        def exchange(message):
            return post(client, host, worker_auth, {"ticket": claim["ticket"], **message})

        # Recheck before starting a paid job, including after a long idle period.
        checked, ready = check()
        if checked != host:
            raise ValueError("Space host changed.")
        if not ready:
            exchange({"status": "paused"})
            continue
        if exchange({"status": "running"}).get("cancel"):
            exchange({"status": "cancelled"})
            continue
        with launch(state, data, {"key": key, "request": claim["request"]}) as proc:
            result = serve(proc, exchange, (hf, token, key))
        exchange(result)
        print("Request status", result["status"], flush=True)
        next_check = 0


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--serve", action="store_true", help="Start polling after the offline checks.")
    args = parser.parse_args()
    state, data = args.state.resolve(), args.data.resolve(strict=True)
    if (state.is_relative_to(data) or data.is_relative_to(state) or not (data / "references").is_dir()
            or any(p.is_symlink() and not p.resolve(strict=True).is_relative_to(data)
                   for p in data.rglob("*"))):
        raise ValueError("Use a separate data directory. Links must stay within that directory.")
    state.mkdir(parents=True, exist_ok=True)
    if state.stat().st_mode & 0o077 or (state / "budget").is_symlink():
        raise ValueError("Use a private worker state directory with mode 0700.")
    with (state / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (state / "budget").mkdir(exist_ok=True)
        with launch(state, data, {"check": True}, check=True) as proc:
            stdout, _ = proc.communicate(timeout=90)
            if proc.returncode or json.loads(stdout) != {"status": "checked"}:
                raise RuntimeError("Offline worker checks failed.")
        print("CLI tools and isolated program checks passed.", flush=True)
        if args.serve:
            with httpx.Client(timeout=15, trust_env=False) as client:
                connect(client, state, data, os.environ)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, httpx.HTTPError,
            ArithmeticError, subprocess.SubprocessError, sqlite3.Error) as exc:
        raise SystemExit(f"Worker stopped ({type(exc).__name__}). Check configuration, isolation and connectivity.") from None
