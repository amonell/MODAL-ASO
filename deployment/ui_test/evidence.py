"""Separate browser assertions from Codex's reading of screenshots and report text."""
from datetime import datetime, timezone
from html import escape
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from .browser import ROOT, check, save

ID = re.compile(r"\d{8}T\d{12}Z-[a-z]+-[a-f0-9]{6}")


def now():
    return datetime.now(timezone.utc)


def checkout():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()

    try:
        return git("rev-parse", "HEAD") + (" (modified)" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def create(directory, case, mode, size, step=None):
    check(shutil.disk_usage(directory).free > 1024**3, "Less than 1 GiB free. Check the evidence directory.")
    root = directory / f"{now():%Y%m%dT%H%M%S%fZ}-{case}-{uuid.uuid4().hex[:6]}"
    root.mkdir(mode=0o700)
    info = dict(id=root.name, case=case, mode=mode, size=size, checkout=checkout(),
                started=now().isoformat(), outcome="running", review="pending")
    if step is not None:
        info["step"] = step
    save(root / "result.json", info)
    print(root, flush=True)
    return root, info


def matching_download(root, run):
    """Recheck the saved Markdown against this browser's original byte comparison."""
    report = root / "download.md"
    journal = root / "events.jsonl"
    if (not run or report.is_symlink() or journal.is_symlink() or not journal.is_file()
            or not report.is_file() or not 0 < report.stat().st_size <= 2_000_000):
        return False
    data = report.read_bytes()
    last = None
    current = None
    with journal.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("step") == "capture" and event.get("run"):
                current = event["run"]
            if event.get("step") == "download verified":
                # Older receipts used the run from the preceding screenshot.
                last = event if event.get("run", current) == run else None
    return bool(last and data.strip() and len(data) == last.get("bytes")
                and hashlib.sha256(data).hexdigest() == last.get("sha256"))


def receipt(root, info):
    """Match a live UI submission to its own provider responses and worker delivery."""
    startup = root / "startup.log"
    if not startup.is_file():
        return
    session = re.search(r"^Session ([0-9a-f]{12}) · Logs (.+)$", startup.read_text(), re.M)
    if not session:
        return
    info["pilot_session"] = session[1]
    journal = Path(session[2])
    if journal.is_symlink() or not journal.name.endswith("-" + session[1] + ".jsonl"):
        return
    with journal.open() as stream:
        first = json.loads(stream.readline())
        if (first.get("event") != "session_started" or first.get("session") != session[1]
                or first.get("mode") != info["case"]):
            return
        info["pilot_build"] = first.get("build")
        run = info.get("run")
        if info["case"] != "live" or not run or not re.fullmatch("[0-9a-f]{12}", run):
            return
        events = [row for row in map(json.loads, stream)
                  if row.get("session") == session[1] and row.get("run") == run]
    kinds = [row.get("event") for row in events]
    if not ("browser_submit" in kinds or "browser_upload" in kinds) or "claimed" not in kinds:
        return
    calls = [row for row in events if row["event"] == "provider"]
    costs = [row["cost"] for row in calls if isinstance(row.get("cost"), (float, int))]
    info["provider"] = dict(started=sum(r["status"] == "started" for r in calls),
                            completed=sum(r["status"] == "completed" for r in calls),
                            priced=len(costs), reported_usd=round(sum(costs), 10) if costs else None)
    info["worker_result"] = next((e["status"] for e in events if e["event"] == "worker_result"), None)
    info["worker_delivered"] = "delivered" in kinds
    if info["worker_result"] == "complete":
        info["download_verified"] = matching_download(root, run)
    if info.get("outcome") == "cancelled":
        cancel = next((i for i, row in enumerate(events)
                       if row["event"] == "browser_cancel" and row.get("status") == "stopping"), None)
        info["cancel_verified"] = bool(
            cancel is not None and "worker_result" in kinds and "delivered" in kinds
            and kinds.index("claimed") < cancel < kinds.index("worker_result") < kinds.index("delivered")
            and info["worker_result"] == "cancelled" and kinds.count("worker_result") == 1
            and not (root / "download.md").exists()
            and not any(e["event"] == "provider" and e.get("status") == "started" for e in events[cancel:]))


def verified(info):
    if info.get("outcome") == "cancelled":
        return info.get("cancel_verified") and info.get("provider", {}).get("completed", 0) > 0
    return (info.get("provider", {}).get("completed", 0) > 0 and info.get("worker_delivered")
            and info.get("download_verified") is True
            and info.get("worker_result") == "complete")


def model_summary(info):
    provider = info.get("provider", {})
    completed = provider.get("completed", 0)
    cost = provider.get("reported_usd")
    priced = provider.get("priced", 0)
    return (f"{completed} completed model calls · "
            + (f"USD {cost:g} reported for {priced} calls" if cost is not None else "cost unknown"))


def summarize(root, info):
    if info["case"] in {"live", "demo"} and "pilot_session" not in info:
        try:
            receipt(root, info)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            info["journal_error"] = "Unable to verify pilot journal"
    if info["case"] == "live" and info["outcome"] in {"passed", "delivered"} and not verified(info):
        info.update(outcome="unresolved", failure="Missing model response, delivery or matching download for this browser run")
    if info["case"] == "live" and info["outcome"] == "cancelled" and not verified(info):
        info.update(outcome="unresolved", failure="Missing model response or confirmed browser cancellation")
    save(root / "result.json", info)
    links = []
    for name in ["result.json", "events.jsonl", "questions.json", *sorted(p.name for p in root.glob("source-*.json")),
                 "download.md", "review.jsonl", "startup.log"]:
        if re.fullmatch(r"[\w.-]+", name) and (root / name).is_file():
            links.append(f'<a href="{name}">{name}</a>')
    frames = []
    for image in sorted(root.glob("*.png")):
        if not re.fullmatch(r"\d+-[a-z-]+", image.stem):
            continue
        frames.append(f'<section><h2>{image.stem}</h2><a href="{image.name}">'
                      f'<img loading="lazy" alt="{image.stem}" src="{image.name}"></a>'
                      f'<p><a href="{image.stem}.txt">Visible text</a> · '
                      f'<a href="{image.stem}.json">Layout and questions</a></p></section>')
    title = escape(f"{info['case']} · {info['size']} · {info['mode']}")
    result = escape(f"Browser {info['outcome']} · Codex review {info['review']} · {info.get('run', '')}")
    if info["case"] == "live":
        result += "<br>" + escape(model_summary(info))
    (root / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src \'self\'; style-src \'unsafe-inline\'">'
        f'<title>{title}</title><style>body{{font:16px/1.5 system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem}}'
        'h1{font-size:24px}h2{font-size:18px}section{padding:18px 0;border-top:1px solid #ddd}'
        'img{max-width:100%;outline:1px solid #ddd}a{color:#235265}nav{margin-bottom:20px}</style>'
        f'<h1>{title}</h1><p>{result}</p><nav>{" · ".join(links)}</nav>' + "".join(frames))


def read(root):
    return json.loads((root / "result.json").read_text())


def review(root, args):
    check(ID.fullmatch(root.name) and not root.is_symlink(), "Use a run directory ID")
    info = read(root)
    check(info["id"] == root.name and info["outcome"] != "running", "Wait for a finished run")
    if args.verdict == "pass":
        check(info["outcome"] in {"passed", "delivered", "inspected", "cancelled"},
              "A failed or incomplete attempt cannot be marked passed")
        if info["case"] == "live":
            if info["outcome"] == "cancelled":
                check(not (root / "download.md").exists(), "Cancelled run has an unexpected download")
            else:
                info["download_verified"] = matching_download(root, info.get("run"))
            check(verified(info), "A live pass requires a verified model response and delivery or cancellation")
    for item in (args.layout, args.copy, args.results):
        check(item.strip(), "Record a specific observation for each part of the review")
    with (root / "review.jsonl").open("a") as f:
        print(json.dumps(dict(time=now().isoformat(), verdict=args.verdict, layout=args.layout,
                              copy=args.copy, results=args.results)), file=f)
    info["review"] = args.verdict
    summarize(root, info)


def recent(directory):
    for root in sorted(directory.iterdir(), reverse=True):
        if ID.fullmatch(root.name) and not root.is_symlink() and (root/"result.json").is_file():
            yield root, read(root)


def next_step(directory, mode="codex"):
    """Advance the rotating matrix only after an explicit Codex verdict."""
    for root, row in recent(directory):
        if row["mode"] == mode:
            if row["outcome"] == "running":
                # The caller holds next.lock. The prior owner can no longer
                # finish this run, e.g. following a machine restart.
                row.update(outcome="interrupted", ended=now().isoformat())
                summarize(root, row)
            if row["review"] == "pending":
                print(f"{root}\n{row['outcome']} · inspect the evidence and record a review before advancing.")
                return None
            return row["step"] + int(row["review"] == "pass")
    return 0


def trim(directory, keep=48):
    # Rolling offline soak only. Do not touch one-off evidence, failures, live
    # results, any reviewed run, or anything outside the runner's namespace.
    count = 0
    for root, row in recent(directory):
        if (row.get("mode") == "soak" and row.get("outcome") == "passed"
                and row.get("review") == "pending" and row.get("id") == root.name
                and not (root / "review.jsonl").exists() and not (root / "KEEP").exists()):
            count += 1
            if count > keep:
                shutil.rmtree(root)
