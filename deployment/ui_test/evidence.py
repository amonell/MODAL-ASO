"""Separate browser assertions from Codex's reading of screenshots and report text."""
from datetime import datetime, timezone
from html import escape
import json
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


def summarize(root, info):
    startup = root / "startup.log"
    if startup.is_file() and info["mode"] in {"live", "demo"}:
        session = re.search(r"Session ([0-9a-f]{12}) · Logs (.+)", startup.read_text())
        if session:
            info["pilot_session"] = session[1]
            # The terminal pilot can be a different revision from this checkout.
            from pathlib import Path
            journal = Path(session[2])
            if journal.is_file() and journal.name.endswith("-" + session[1] + ".jsonl"):
                with journal.open() as stream:
                    info["pilot_build"] = json.loads(stream.readline()).get("build")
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


def next_step(directory):
    """Advance the rotating matrix only after an explicit Codex verdict."""
    for root, row in recent(directory):
        if row["mode"] == "codex":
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
