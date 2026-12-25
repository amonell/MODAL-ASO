"""Private, single-worker Space. Only the outbound worker can run an analysis."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import secrets
from time import monotonic

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles


@dataclass
class Job:
    request: str
    ticket: str = field(default_factory=lambda: secrets.token_hex(32))
    run: str = field(default_factory=lambda: secrets.token_hex(6))
    state: str = "waiting"
    questions: list = field(default_factory=list)
    answers: list = field(default_factory=list)
    report: str = ""
    changed: float = field(default_factory=monotonic)


def require(condition, code=400):
    if not condition:
        raise HTTPException(code)


def text(value, size):
    return (isinstance(value, str) and len(value) <= size and bool(value.strip()) and "\x00" not in value
            and not re.search(r"[\ud800-\udfff]", value))


class Desk:
    """All mutations run in one event loop, without yielding between checks and updates."""

    def __init__(self):
        self.jobs = {}
        self.active = None
        self.last_seen = None
        self.ready = False

    def expire(self):
        now = monotonic()
        if self.active and self.last_seen is not None and now - self.last_seen > 90:
            self.finish("disconnected")
        self.jobs = {key: row for key, row in self.jobs.items()
                     if key == self.active or now - row.changed < 3600}

    def finish(self, state, report=""):
        job = self.jobs[self.active]
        job.state, job.report, job.changed = state, report, monotonic()
        job.request = ""
        job.answers.clear()
        job.questions.clear()
        self.active = None
        self.last_seen = None

    def browser(self, action, data):
        self.expire()
        available = self.last_seen is not None and monotonic() - self.last_seen <= 30
        if action == "availability":
            return {"status": ("offline" if not available else "busy" if self.active else
                               "ready" if self.ready else "paused")}
        key = data.get("key")
        require(isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key))
        if action == "submit" and key not in self.jobs:
            require(available and self.ready, 503)
            require(self.active is None, 409)
            require(text(data.get("request"), 4000))
            if len(self.jobs) >= 24:
                self.jobs.pop(next(iter(self.jobs)))
            self.jobs[key] = Job(data["request"].strip())
            self.active = key
        require(key in self.jobs, 404)
        job = self.jobs[key]
        if action == "answer":
            require(job.state == "question", 409)
            answers = data.get("answers")
            require(isinstance(answers, list) and len(answers) == len(job.questions)
                    and all(text(a, 2000) for a in answers))
            job.answers, job.state = answers, "answered"
        elif action == "cancel" and key == self.active:
            if job.state == "waiting":
                self.finish("cancelled")
            else:
                job.state = "stopping"
        view = {"status": job.state, "run": job.run, "questions": job.questions if job.state == "question" else [],
                "report": job.report}
        if key == self.active and job.state == "running":
            view["elapsed"] = int(monotonic() - job.changed)
            view["heartbeat"] = int(monotonic() - self.last_seen)
        return view

    def worker(self, data):
        self.expire()
        if "ticket" not in data:
            require(type(data.get("ready")) is bool)
            if self.active and self.jobs[self.active].state != "waiting":
                return {}
            self.ready, self.last_seen = data["ready"], monotonic()
            if not self.active:
                return {}
            if not self.ready:
                self.finish("paused")
                self.last_seen = monotonic()
                return {}
            job = self.jobs[self.active]
            job.state = "running"
            return {"ticket": job.ticket, "request": job.request, "run": job.run}

        job = self.jobs.get(self.active)
        require(job and job.ticket == data["ticket"], 409)
        self.last_seen = monotonic()
        status = data.get("status")
        if status in ("complete", "paused", "failed", "cancelled", "timeout", "out_of_scope"):
            if job.state == "stopping":
                self.finish("cancelled")
            elif status == "complete":
                require(text(data.get("report"), 500000))
                self.finish(status, data["report"])
            else:
                self.finish(status)
                if status == "paused":
                    self.ready = False
                    self.last_seen = monotonic()
            return {}
        require(status in ("running", "question"))
        if job.state == "stopping":
            return {"cancel": True}
        if status == "question":
            questions = data.get("questions")
            require(isinstance(questions, list) and 1 <= len(questions) <= 12
                    and all(text(q, 2000) for q in questions))
            if job.state == "running":
                job.questions, job.state = questions, "question"
            require(questions == job.questions, 409)
            if job.state == "answered":
                return {"answers": job.answers}
        elif job.state == "answered":
            job.questions, job.answers, job.state = [], [], "running"
        return {}


def create_app(token, *, demo=False, observe=None):
    desk = Desk()

    async def exchange(request):
        action = request.path_params["action"]
        worker = action == "worker"
        if worker:
            require(len(token) >= 32 and secrets.compare_digest(
                token.encode(), request.headers.get("x-worker-token", "").encode()), 403)
        else:
            require(action in {"availability", "submit", "status", "cancel", "answer"}, 404)
            require(request.headers.get("x-modal-aso") == "1", 403)
        require(request.headers.get("content-type") == "application/json", 415)
        body = bytearray()
        async for chunk in request.stream():
            require(len(body) + len(chunk) <= (3_100_000 if worker else 120_000), 413)
            body.extend(chunk)
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(400) from None
        require(isinstance(data, dict))
        result = desk.worker(data) if worker else desk.browser(action, data)
        if not worker:
            if demo:
                result["demo"] = True
            if observe and action in ("submit", "answer", "cancel"):
                observe(action, result["run"], result["status"])
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    return Starlette(routes=[
        Route("/api/{action}", exchange, methods=["POST"]),
        Mount("/", app=StaticFiles(directory=Path(__file__).with_name("site"), html=True)),
    ])


app = create_app(os.environ.get("MODAL_WORKER_TOKEN", ""))
