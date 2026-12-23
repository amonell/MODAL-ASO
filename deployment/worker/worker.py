"""Poll one private Space from a Linux MODAL-ASO host. No inbound server."""
from contextlib import contextmanager
from decimal import Decimal
import fcntl
import json
import os
import secrets
import sys
from pathlib import Path
import re
import selectors
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import httpx

if __package__:
    from ..space.protocol import UploadError, decode_dna, public_line, valid_review
    from . import budget, journal
    from .isolate import controller
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
    from protocol import UploadError, decode_dna, public_line, valid_review
    import budget
    import journal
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
def launch(state, data, private, *, check=False, log=journal.OFF):
    with TemporaryDirectory(dir=state) as tmp:
        private = dict(private)
        if "attachment" in private:
            data_bytes = decode_dna(private.pop("attachment"))
            filename = f"upload-{secrets.token_hex(12)}.dna"
            with (Path(tmp) / filename).open("xb") as handle:
                handle.write(data_bytes)
            del data_bytes
            private["upload_path"] = "/work/" + filename
            log.record("attachment_staged")
        plan_dir = None if private.get("no_budget") else state / "budget"
        args = controller(Path(tmp), data, plan_dir, log.path)
        if log.path:
            private = {**private, "session": log.session, "run": log.run}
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


def serve(proc, exchange, credentials, *, timeout=3600, log=journal.OFF):
    """Keep polling for cancellation while the controller waits for answers or decisions."""
    deadline = monotonic() + timeout
    message = {"status": "running"}
    # Read the pipe directly. TextIOWrapper.readline can buffer the next question
    # behind a progress line, leaving the selector blocked until the timeout.
    buffer = bytearray()
    sequence = 0
    with selectors.DefaultSelector() as events:
        events.register(proc.stdout, selectors.EVENT_READ)
        while monotonic() < deadline:
            if b"\n" not in buffer and events.select(timeout=min(3, max(0, deadline - monotonic()))):
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk or len(buffer) + len(chunk) > 3_100_000 + 65536:
                    log.record("controller_pipe_closed", returncode=proc.poll(), truncated=bool(buffer))
                    return {"status": "failed"}
                buffer.extend(chunk)
                if b"\n" not in buffer:
                    continue
            if b"\n" in buffer:
                raw, _, buffer = buffer.partition(b"\n")
                if len(raw) > 3_100_000:
                    return {"status": "failed"}
                message = json.loads(raw)
                if any(secret and secret.encode() in raw for secret in credentials):
                    log.record("credential_blocked")
                    return {"status": "failed"}
                if message.get("status") == "progress":
                    if public_line(message.get("line")):
                        sequence += 1
                        if exchange({"status": "progress", "id": sequence, "line": message["line"]}).get("cancel"):
                            return {"status": "cancelled"}
                    message = {"status": "running"}
                    continue
                if message.get("status") in ("failed", "paused", "complete", "out_of_scope", "cancelled"):
                    return message
                if message.get("status") == "review":
                    if not valid_review(message.get("review")):
                        log.record("invalid_review")
                        return {"status": "failed"}
                    response = exchange(message)
                    if response.get("cancel"):
                        return {"status": "cancelled"}
                    log.record("review_requested", count=len(message["review"].get("rows", [])))
                    message = {"status": "review_wait", "round": response["round"]}
                    del raw
                    continue
                if message.get("status") != "question":
                    log.record("bad_controller_message")
                    return {"status": "failed"}
                log.record("clarification_requested", count=len(message.get("questions", [])))
            response = exchange(message)
            if response.get("cancel"):
                return {"status": "cancelled"}
            if monotonic() >= deadline:
                break
            if "answers" in response or "decision" in response:
                choice = response.get("decision", {}).get("action")
                if choice == "deny":
                    log.record("review_denied")
                    return {"status": "cancelled"}
                log.record("review_received" if choice else "clarification_received")
                message = {"status": "running"}
                if exchange(message).get("cancel"):
                    return {"status": "cancelled"}
                write(proc, response)
    log.record("request_timeout", seconds=timeout)
    return {"status": "timeout"}


def get(client, url, headers=None):
    response = client.get(url, headers=headers)
    response.raise_for_status()
    return json.loads(response.content, parse_float=Decimal)


def ready(client, key, plan, log):
    router = "https://openrouter.ai/api/v1/"
    with log.stage("project_key"):
        try:
            meta = get(client, router + "key", {"Authorization": "Bearer " + key})["data"]
            if plan is None:
                if meta.get("is_management_key") is not False or meta.get("is_provisioning_key") is True:
                    raise budget.ProjectKeyError("key_type", "Use an OpenRouter inference key.")
                return True
            funded = budget.validate_key(meta)
        except budget.ProjectKeyError as exc:
            log.record("project_key_policy", reason=exc.reason)
            raise
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            log.record("project_key_http", http=code)
            if code in (401, 403):
                raise budget.ProjectKeyError("rejected", f"OpenRouter rejected the pilot key (HTTP {code}). "
                                             "Check that you copied the full active key.") from None
            raise budget.ProjectKeyError("unavailable", f"OpenRouter could not verify the key (HTTP {code}). "
                                         "Try again later.") from None
    with log.stage("local_budget"):
        available = budget.available(plan)
    if not funded or not available:
        log.record("insufficient_credit", provider=funded, ledger=available)
        return False
    with log.stage("provider_prices"):
        budget.validate_catalog(get(client, router + "models/" + budget.MODEL + "/endpoints")["data"])
    return True


def demo_reviews(exchange, deadline):
    """Exercise the same decisions without interpreting the request or the attachment."""
    plan = {"kind": "plan", "fields": [["Example", "Review a fictional transcript and practice narrowing the list."],
            ["Next step", "This demo uses sample positions. No analysis will run."]]}
    candidates = dict(kind="candidates", title="Demo candidates", profile="Illustrative positions only",
                      axis="Sample transcript · cDNA", first=0, total=48, retained=0,
                      exons=[[1, 92, "1"], [93, 196, "2"], [197, 307, "3"], [308, 400, "4"]],
                      rows=[[f"Demo {i+1}", 8*i+1, 8*i+18, "", None] for i in range(48)])
    index = 0
    while index < 2:
        response = exchange({"status": "review", "review": (plan, candidates)[index]})
        if response.get("cancel"):
            return "cancelled"
        while monotonic() < deadline:
            reply = exchange({"status": "review_wait", "round": response["round"]})
            if reply.get("cancel"):
                return "cancelled"
            if "decision" in reply:
                break
            sleep(0.5)
        else:
            return "timeout"
        action = reply["decision"]["action"]
        if action == "deny" or exchange({"status": "running"}).get("cancel"):
            return "cancelled"
        index = index + 1 if action == "approve" else 0


def run_request(state, data, request, exchange, credentials, log, *, no_budget=False, attachment=None, reviews=False):
    """Use the same isolated process for the terminal, local page and hosted Space."""
    with log.stage("request"):
        if not credentials:
            if attachment is not None:
                decode_dna(attachment)
                log.record("demo_attachment_checked")
            deadline = monotonic() + 3600
            if reviews:
                stopped = demo_reviews(exchange, deadline)
                if stopped:
                    return {"status": stopped}
            log.record("clarification_requested", count=1)
            while monotonic() < deadline:
                answer = exchange({"status": "question", "questions": ["Type any reply to test the handoff."],
                                   "explanations": ["This is a scripted demo. Your reply tests the follow-up form and releases the sample report."]})
                if answer.get("cancel"):
                    return {"status": "cancelled"}
                if answer.get("answers"):
                    log.record("clarification_received")
                    if exchange({"status": "running"}).get("cancel"):
                        return {"status": "cancelled"}
                    return {"status": "complete", "report": "Demo complete. The pilot received your request and reply. "
                            "This is a scripted example. No model ran and no credits were used."}
                sleep(0.5)
            return {"status": "timeout"}
        private = {"key": credentials[-1], "request": request}
        if reviews:
            private["reviews"] = True
        if attachment is not None:
            private["attachment"] = attachment
        if no_budget:
            private["no_budget"] = True
        with launch(state, data, private, log=log) as proc:
            return serve(proc, exchange, credentials, log=log)


def poll(client, state, data, check, worker_auth, credentials, log, *, local=False, no_budget=False):
    next_check = 0
    previous = None
    while True:
        if monotonic() >= next_check:
            host, accepting = check(log)
            next_check = monotonic() + 60
        with log.stage("worker_poll", quiet=True):
            claim = post(client, host, worker_auth, {"ready": accepting, "reviews": True})
        if previous != accepting:
            previous = accepting
            status = "ready" if accepting else "paused"
            log.record("worker_status", status=status)
            print("Worker", status, flush=True)
        if not claim:
            sleep(0.5 if local else 4)
            continue
        job = log.request(claim.get("run"))
        job.record("claimed")
        print("Run ID", job.run, flush=True)

        def exchange(message):
            with job.stage("space_exchange", quiet=True):
                return post(client, host, worker_auth, {"ticket": claim["ticket"], **message})

        # Recheck immediately before dispatch, even after a long idle period.
        try:
            checked, accepting = check(job)
            if checked != host:
                job.record("space_host_changed")
                raise ValueError("Space host changed.")
            attachment = claim.pop("attachment", None)
            if not accepting:
                result = {"status": "paused"}
            elif exchange({"status": "running"}).get("cancel"):
                result = {"status": "cancelled"}
            else:
                try:
                    result = run_request(state, data, claim["request"], exchange, credentials, job,
                                         no_budget=no_budget, attachment=attachment, reviews=claim.get("reviews") is True)
                except UploadError:
                    job.record("invalid_attachment")
                    result = {"status": "failed"}

            del attachment
            job.record("worker_result", status=result["status"])
            exchange(result)
            job.record("delivered")
            print("Request status", result["status"], flush=True)
        except KeyboardInterrupt:
            job.record("operator_stop")
            raise
        next_check = 0


def connect(client, state, data, config, log=journal.OFF):
    with log.stage("hosted_settings"):
        repo = config["MODAL_SPACE_ID"]
        hf, token, key = (config[name] for name in ("MODAL_SPACE_HF_TOKEN", "MODAL_WORKER_TOKEN",
                                                  "MODAL_PROJECT_OPENROUTER_KEY"))
        if (not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repo)
                or not hf or len(token) < 32 or not key or len({hf, token, key}) != 3
                or key == config.get("OPENROUTER_API_KEY")):
            raise ValueError("Check the pilot settings and use separate credentials.")
        plan = budget.initialize(state / "budget")
    auth = {"Authorization": "Bearer " + hf}

    def check(job):
        with job.stage("private_space"):
            host = checked_host(get(client, "https://huggingface.co/api/spaces/" + repo, auth), repo)
        return host, ready(client, key, plan, job)

    poll(client, state, data, check, {**auth, "X-Worker-Token": token}, (hf, token, key), log)


@contextmanager
def checked_worker(state, data, log):
    with log.stage("data_directory"):
        data = data.resolve(strict=True)
        if (state.is_relative_to(data) or data.is_relative_to(state) or not (data / "references").is_dir()
                or any(p.is_symlink() and not p.resolve(strict=True).is_relative_to(data)
                       for p in data.rglob("*"))):
            raise ValueError("Use a separate data directory. Links must stay within that directory.")
    with (state / "worker.lock").open("a") as lock:
        with log.stage("worker_lock"):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with log.stage("offline_checks"):
            (state / "budget").mkdir(exist_ok=True)
            print("Checking the local tools, reference files and isolation…", flush=True)
            with launch(state, data, {"check": True}, check=True, log=log) as proc:
                stdout, _ = proc.communicate(timeout=90)
                if proc.returncode or json.loads(stdout) != {"status": "checked"}:
                    raise RuntimeError("Offline worker checks failed.")
        print("Offline checks passed.", flush=True)
        yield data


if __name__ == "__main__":
    # Retain the original paths and --serve option for deployed workers.
    from pilot import main
    main()
