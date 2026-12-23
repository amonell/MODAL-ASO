"""Private, single-worker Space. Only the outbound worker can run an analysis."""
import asyncio
import base64
from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import secrets
from time import monotonic

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles


if __package__:
    from .protocol import MAX_ENCODED, MAX_HISTORY, UploadError, decode_dna, public_line, valid_review, valid_selection
else:
    from protocol import MAX_ENCODED, MAX_HISTORY, UploadError, decode_dna, public_line, valid_review, valid_selection


@dataclass
class Job:
    request: str
    ticket: str = field(default_factory=lambda: secrets.token_hex(32))
    run: str = field(default_factory=lambda: secrets.token_hex(6))
    state: str = "waiting"
    questions: list = field(default_factory=list)
    answers: list = field(default_factory=list)
    attachment: str = ""
    history: deque = field(default_factory=lambda: deque(maxlen=MAX_HISTORY))
    round_id: int = 0
    explanations: list = field(default_factory=list)
    background: str = ""
    reviews: bool = False
    review: dict = field(default_factory=dict)
    decision: dict = field(default_factory=dict)
    approved_plan: bool = False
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
        self.can_review = False

    def expire(self):
        now = monotonic()
        if self.active and self.last_seen is not None and now - self.last_seen > 90:
            self.finish("disconnected")
        self.jobs = {key: row for key, row in self.jobs.items()
                     if key == self.active or now - row.changed < 3600}

    @staticmethod
    def close_questions(job):
        job.answers = []
        job.questions = []
        job.explanations = []
        job.background = ""
        job.review = {}
        job.decision = {}

    def finish(self, state, report=""):
        job = self.jobs[self.active]
        job.state, job.report, job.changed = state, report, monotonic()
        job.request = ""
        job.attachment = ""
        self.close_questions(job)
        self.active = None
        self.last_seen = None

    def browser(self, action, data):
        self.expire()
        available = self.last_seen is not None and monotonic() - self.last_seen <= 30
        if action == "availability":
            return {"status": ("offline" if not available else "busy" if self.active else
                               "ready" if self.ready else "paused"),
                    **({"reviews": True} if self.can_review else {})}
        key = data.get("key")
        require(isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key))
        after = data.get("after", 0)
        require(type(after) is int and after >= 0)
        if action in ("submit", "upload") and key not in self.jobs:
            require(available and self.ready, 503)
            require(self.active is None, 409)
            require(text(data.get("request"), 4000))
            reviews = data.get("reviews", self.can_review)
            require(type(reviews) is bool)
            require(not reviews or self.can_review, 503)
            attachment = ""
            if action == "upload":
                name = data.get("filename")
                if (not text(name, 255) or not name.lower().endswith(".dna") or
                        not name.isprintable() or "/" in name or "\\" in name):
                    raise UploadError("Choose a SnapGene file with a .dna extension.")
                attachment = data.get("attachment")
                decode_dna(attachment)
            else:
                require("attachment" not in data and "filename" not in data)
            if len(self.jobs) >= 24:
                self.jobs.pop(next(iter(self.jobs)))
            self.jobs[key] = Job(data["request"].strip(), attachment=attachment, reviews=reviews)
            self.active = key
        require(key in self.jobs, 404)
        job = self.jobs[key]
        if action == "answer":
            require(job.state == "question", 409)
            if job.explanations or "round" in data:
                require(type(data.get("round")) is int and data["round"] == job.round_id, 409)
            answers = data.get("answers")
            require(isinstance(answers, list) and len(answers) == len(job.questions)
                    and all(text(a, 2000) for a in answers))
            job.answers, job.state = answers, "answered"
        elif action == "decide":
            require(job.state == "review" and type(data.get("round")) is int
                    and data["round"] == job.round_id, 409)
            choice, note = data.get("action"), data.get("note", "")
            require(choice in ("approve", "revise", "deny"))
            require(text(note, 2000) or (note == "" and choice != "revise"))
            decision = {"action": choice, "note": note.strip()}
            if choice == "approve" and job.review["kind"] == "candidates":
                selection = data.get("selection")
                count = len(job.review["rows"])
                require(valid_selection(selection, count))
                require(job.review["first"] + count < job.review["total"]
                        or job.review["retained"] or any(base64.b64decode(selection)))
                decision["selection"] = selection
            else:
                require("selection" not in data)
            job.decision, job.state = decision, "decided"
        elif action == "cancel" and key == self.active:
            if job.state == "waiting":
                self.finish("cancelled")
            else:
                job.state = "stopping"
        view = {"status": job.state, "run": job.run, "questions": job.questions if job.state == "question" else [],
                "report": job.report}
        if key == self.active:
            view["request"] = job.request
        if job.history:
            view["activity"] = [item for item in job.history if item["id"] > after]
            view["first_id"] = job.history[0]["id"]
        if job.state == "question":
            view.update(round=job.round_id, explanations=job.explanations, background=job.background)
        if job.state == "review":
            view.update(round=job.round_id)
            if data.get("seen_review") != job.round_id:
                view["review"] = job.review
        if key == self.active and job.state != "waiting":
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
            self.can_review = data.get("reviews") is True
            if not self.active:
                return {}
            if not self.ready:
                self.finish("paused")
                self.last_seen = monotonic()
                return {}
            job = self.jobs[self.active]
            if job.reviews and not self.can_review:
                self.finish("paused")
                return {}
            job.state = "running"
            claim = {"ticket": job.ticket, "request": job.request, "run": job.run}
            if job.reviews:
                claim["reviews"] = True
            if job.attachment:
                claim["attachment"], job.attachment = job.attachment, ""
            return claim

        job = self.jobs.get(self.active)
        require(job and job.ticket == data["ticket"], 409)
        self.last_seen = monotonic()
        status = data.get("status")
        if status in ("complete", "paused", "failed", "cancelled", "timeout", "out_of_scope"):
            if job.state == "stopping":
                self.finish("cancelled")
            elif status == "complete":
                require(job.state == "running", 409)
                require(text(data.get("report"), 500000))
                self.finish(status, data["report"])
            else:
                self.finish(status)
                if status == "paused":
                    self.ready = False
                    self.last_seen = monotonic()
            return {}
        require(status in ("running", "question", "progress", "review", "review_wait"))
        if job.state == "stopping":
            return {"cancel": True}
        if status == "review":
            require(job.reviews and job.state == "running", 409)
            proposal = data.get("review")
            require(valid_review(proposal))
            require(proposal["kind"] == "plan" or job.approved_plan, 409)
            job.review, job.state = proposal, "review"
            job.round_id += 1
            return {"round": job.round_id}
        if status == "review_wait":
            require(job.state in ("review", "decided") and data.get("round") == job.round_id, 409)
            return {"decision": job.decision} if job.decision else {}
        if job.state == "decided":
            require(status == "running" and job.decision["action"] != "deny", 409)
            job.approved_plan = job.decision["action"] == "approve"
            self.close_questions(job)
            job.state = "running"
        require(job.state != "review" or status == "running", 409)
        if status == "progress":
            event_id, line = data.get("id"), data.get("line")
            last = job.history[-1]["id"] if job.history else 0
            require(type(event_id) is int and 1 <= event_id <= last + 1 and public_line(line))
            if event_id == last + 1:
                require(job.state == "running", 409)
                job.history.append({"id": event_id, "line": line})
            return {}
        if status == "question":
            questions = data.get("questions")
            explanations = data.get("explanations", [])
            background = data.get("background", "")
            require(isinstance(questions, list) and 1 <= len(questions) <= 12
                    and all(text(q, 2000) for q in questions))
            require(isinstance(explanations, list) and ("explanations" not in data or
                    (len(explanations) == len(questions) and all(text(e, 1600) for e in explanations))))
            require(background == "" or text(background, 1200))
            if job.state == "running":
                job.questions, job.state = questions, "question"
                job.explanations, job.background = explanations, background
                job.round_id += 1
            require((questions, explanations, background) == (job.questions, job.explanations, job.background), 409)
            if job.state == "answered":
                return {"answers": job.answers}
        elif job.state == "answered":
            self.close_questions(job)
            job.state = "running"
        return {}


class SiteFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        # Recheck the small HTML/CSS/JS bundle when a pilot restarts on the
        # same host. A stale script and a new document cannot share a job.
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


def create_app(token, *, demo=False, observe=None):
    desk = Desk()

    async def exchange(request):
        action = request.path_params["action"]
        worker = action == "worker"
        if worker:
            require(len(token) >= 32 and secrets.compare_digest(
                token.encode(), request.headers.get("x-worker-token", "").encode()), 403)
        else:
            require(action in {"availability", "submit", "upload", "status", "cancel", "answer", "decide"}, 404)
            require(request.headers.get("x-modal-aso") == "1", 403)
        require(request.headers.get("content-type") == "application/json", 415)
        limit = 3_100_000 if worker else 120_000 + (MAX_ENCODED if action == "upload" else 0)
        body = bytearray()
        async for chunk in request.stream():
            require(len(body) + len(chunk) <= limit, 413)
            body.extend(chunk)
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(400) from None
        require(isinstance(data, dict))
        if action == "upload":
            attachment = data.get("attachment")
            require(len(body) - (len(attachment) if isinstance(attachment, str) else 0) <= 120_000, 413)
        try:
            result = desk.worker(data) if worker else desk.browser(action, data)
        except UploadError as error:
            return JSONResponse({"problem": str(error)}, status_code=422, headers={"Cache-Control": "no-store"})
        if action == "upload" and result["status"] == "waiting":
            # Release an unclaimed upload even if the browser and worker both disappear.
            asyncio.get_running_loop().call_later(91, desk.expire)
        if not worker:
            if demo:
                result["demo"] = True
            if observe and action in ("submit", "upload", "answer", "decide", "cancel"):
                observe(action, result["run"], result["status"])
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    site = Path(__file__).with_name("site")

    async def artwork(request):
        name = request.url.path.rsplit("/", 1)[-1]
        path = site / name
        if not path.is_file():
            path = site.parents[2] / "docs/assets" / name
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})

    return Starlette(routes=[
        Route("/mechanisms.png", artwork),
        Route("/mechanisms-mobile.png", artwork),
        Route("/api/{action}", exchange, methods=["POST"]),
        Mount("/", app=SiteFiles(directory=site, html=True)),
    ])


app = create_app(os.environ.get("MODAL_WORKER_TOKEN", ""))
