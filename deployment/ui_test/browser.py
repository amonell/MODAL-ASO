"""Private browser sessions and user-visible evidence. Never save HTTP bodies or a pilot URL."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from queue import Queue, Empty
import re
import shutil
import signal
import subprocess
import sys
from threading import Thread
from time import monotonic
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SIZES = {"desktop": (1366, 900), "laptop": (1280, 720), "phone": (390, 844), "small": (320, 640)}
LINK = re.compile(r"http://127\.0\.0\.1:\d+/\?ui=\d+(?:#pilot=[a-f0-9]{64})?")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def safe(text):
    text = "".join(c for c in str(text) if c.isprintable() or c in "\n\t")
    return re.sub(r"(?i)https?://\S+|[0-9a-f]{64}|(?:sk-|hf_|bearer )[\w.-]+", "[private]", text)


@contextmanager
def site(root, case):
    """Start our own loopback server on a fresh port. Do not attach to another user's session."""
    env = {k: os.environ[k] for k in ("TMPDIR", "XDG_CACHE_HOME", "PATH", "LANG") if k in os.environ}
    env["HOME"] = os.environ["TMPDIR"]
    if case in ("live", "demo"):
        pilot = os.environ.get("MODAL_UI_PILOT")
        check(pilot and Path(pilot).is_file(), "Set MODAL_UI_PILOT to the installed pilot launcher")
        command = [pilot, case, "--port", "0"]
        if case == "live":
            env["HOME"] = os.environ["HOME"]
            if "OPENROUTER_API_KEY" in os.environ:
                env["OPENROUTER_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    else:
        command = [sys.executable, "-B", "-m", "deployment.ui_test.fixtures", case, str(root)]
    links = Queue()

    def monitor(stream):
        with (root / "startup.log").open("a") as log:
            for line in stream:
                line = line.strip()
                if LINK.fullmatch(line):
                    links.put(line)
                elif line.startswith(("Session ", "Run ID ", "Worker ", "Request status ", "Pilot stopped",
                                      "Another worker", "Checking the local", "Offline checks", "Source verification",
                                      "Set OPENROUTER_API_KEY")) or (case not in ("live", "demo") and
                                      re.match(r'File ".*\.py", line \d+|[A-Za-z]+Error:', line)):
                    print(safe(line), file=log, flush=True)
            links.put(None)

    with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, start_new_session=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        reader = Thread(target=monitor, args=(proc.stdout,), daemon=True)
        reader.start()
        try:
            try:
                link = links.get(timeout=120 if case == "live" else 15)
            except Empty:
                raise TimeoutError("Pilot did not start in time. See startup.log") from None
            check(link and (case == "demo" or "#pilot=" in link), "Pilot unavailable. See startup.log and pilot logs")
            yield link
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            reader.join(timeout=1)


@contextmanager
def chrome(headed=False):
    path = os.getenv("CHROME_PATH") or shutil.which("google-chrome") or shutil.which("chromium")
    check(path, "Install Chrome/Chromium or set CHROME_PATH")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=path, headless=not headed, chromium_sandbox=True,
            args=["--disable-background-networking", "--disable-dev-shm-usage", "--disable-component-update"],
            env={k: os.environ[k] for k in ("TMPDIR", "PATH", "DISPLAY", "XAUTHORITY", "LANG", "XDG_RUNTIME_DIR")
                 if k in os.environ} | {"HOME": os.environ["TMPDIR"], "XDG_CONFIG_HOME": os.environ["TMPDIR"],
                                       "XDG_CACHE_HOME": os.environ["TMPDIR"]})
        try:
            yield browser
        finally:
            browser.close()


def dimensions(size):
    w, h = SIZES[size]
    return dict(width=w, height=h)


class LiveProgress:
    """Watch actual Space activity, even when its drawer is collapsed."""

    def __init__(self):
        self.previous = None
        self.work = None
        self.last_snapshot = None
        self.changed = None
        self.captures = 0

    def observe(self, visit):
        page = visit.page
        current = page.evaluate(r"""() => {
          const visible = id => document.getElementById(id)?.getClientRects().length;
          if (!visible('cancel') || visible('answer0') || visible('review') || visible('reset')) return null;
          const log = document.getElementById('log');
          const retry = /^The model service (?:is busy|did not respond)\. Retrying/;
          const work = [...log.children].filter(line => !retry.test(line.textContent));
          return [document.getElementById('status').innerText, log.childElementCount,
                  work.length, work.at(-1)?.textContent || ''];
        }""")
        if not current:
            self.previous = self.work = self.changed = None
            return False
        now = monotonic()
        if current != self.previous:
            status, count, *work = current
            # Reconnecting and backing off are worth recording but can repeat
            # indefinitely without the worker advancing to another step.
            if work != self.work:
                self.work, self.changed = work, now
            visit.log("progress", status=safe(status), lines=count)
            if self.captures < 12 and (not self.previous or status != self.previous[0]
                                       or (count and not self.previous[1]) or now - self.last_snapshot >= 25):
                visit.capture("progress")
                self.last_snapshot = now
                self.captures += 1
            self.previous = current
            print(safe(f"{visit.run} · {status} · {count} activity lines"), flush=True)
        if now - self.changed < 240:
            return False
        visit.capture("stalled")
        print("No new worker step for four minutes. Stopping this attempt. Check the worker log.")
        if page.locator("#cancel").is_visible() and not page.locator("#answer0:visible, #review:visible").count():
            if page.locator("#main-run[inert]").count():
                page.keyboard.press("Escape")
            page.locator("#cancel").click()
        return True


class Visit:
    def __init__(self, browser, root, size):
        self.root, self.browser, self.size = root, browser, size
        self.start = monotonic()
        self.errors, self.shots, self.questions = [], [], []
        self.submitted = False
        self.saved = False
        self.page = None
        self.run = ""
        self.verified_download = None
        self.progress = LiveProgress()

    def log(self, step, **fields):
        with (self.root / "events.jsonl").open("a") as f:
            print(json.dumps(dict(seconds=round(monotonic()-self.start, 2), step=step, **fields)), file=f)

    def error(self, detail):
        self.errors.append(safe(detail)[:500])
        self.log("error", detail=self.errors[-1])

    def new_page(self):
        if self.page:
            self.page.context.close()
        ctx = self.browser.new_context(viewport=dimensions(self.size), service_workers="block",
                                       reduced_motion="reduce" if self.size in ("small", "phone") else "no-preference")
        self.page = ctx.new_page()
        self.page.set_default_timeout(9000)
        self.page.on("pageerror", lambda exc: self.error(str(exc)))
        self.page.on("response", self.response)
        return self.page

    def response(self, res):
        path = urlsplit(res.url).path
        if path in {"/api/answer", "/api/cancel", "/api/decide", "/api/submit", "/api/upload"}:
            self.log(path.rsplit("/", 1)[-1], http=res.status)
        if path == "/api/upload" and res.status in (413, 422):
            self.submitted = False  # Rejected before any job was created.
        elif res.status >= 400:
            self.error(f"HTTP {res.status} {path}")

    def open(self, link):
        page = self.new_page()
        host = urlsplit(link).netloc

        def guard(route):
            url = urlsplit(route.request.url)
            if url.scheme != "http" or url.netloc != host:
                return route.abort()
            if url.path in ("/api/submit", "/api/upload"):
                if self.submitted:
                    self.error("Blocked a second submission")
                    return route.abort()
                self.submitted = True
            route.continue_()

        page.context.route("**/*", guard)
        page.goto(link)
        page.locator("#submit:enabled").wait_for(timeout=20000)
        self.log("ready")

    def open_html(self, file):
        # Never give a saved report a file:// origin, the pilot's cookies or
        # access to adjacent files. Only the supplied standalone HTML is served.
        check(file.suffix.lower() in (".html", ".htm") and file.is_file(), "Choose a saved HTML report")
        self.saved = True
        html = file.read_bytes()
        self.log("open HTML", sha256=hashlib.sha256(html).hexdigest())
        page = self.new_page()
        url = "https://report.invalid/report.html"
        policy = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                  "img-src data: blob:; base-uri 'none'; form-action 'none'; frame-src 'none'")

        def offline(route):
            if route.request.url == url:
                return route.fulfill(body=html, content_type="text/html; charset=utf-8",
                                     headers={"Content-Security-Policy": policy})
            route.abort()

        page.context.route("**/*", offline)
        page.goto(url)

    def capture(self, name):
        page = self.page
        stem = f"{len(self.shots)+1:02}-{name}"
        # Measure the actual viewport, including sticky controls. A full page
        # screenshot by itself can hide clipping and the need to scroll.
        info = page.evaluate("""() => {
          const shown = e => e && e.getClientRects().length > 0;
          const text = id => {const e=document.getElementById(id);return shown(e)?e.innerText:''};
          const fields = [...document.querySelectorAll('#questions textarea')].filter(shown);
          return {title: document.title, width: innerWidth, height: innerHeight,
            overflow: document.documentElement.scrollWidth - innerWidth,
            focus: document.activeElement.id, scroll: Math.floor(scrollY),
            run: text('run'), status: text('status') || text('availability'),
            background: text('background'), request: text('prompt'),
            questions: fields.map(e => {
              const label = e.labels[0], why = e.previousElementSibling;
              const note = e.nextElementSibling;
              const help = [text('background') && 'background', why.id,
                            note?.matches('.edge-note') && shown(note) && note.id].filter(Boolean);
              return {field:e.id, label:label?.innerText, why:why?.innerText,
                linked:shown(label) && shown(why) && shown(why.previousElementSibling) &&
                  why.previousElementSibling.innerText === 'Why we’re asking' &&
                  label.nextElementSibling === why.previousElementSibling &&
                  e.getAttribute('aria-describedby') === help.join(' ') &&
                  why.getBoundingClientRect().bottom <= e.getBoundingClientRect().top,
                answer:e.value, blank:e.value==='', required:e.required};
            })};
        }""")
        for question in info["questions"]:
            question["answer"] = safe(question["answer"])
        if info["run"]:
            self.run = info["run"].removeprefix("Run ID ")
        info["screen"] = stem + ".png"
        if self.saved:
            info["tables"] = page.locator(".report-table-wrap").evaluate_all("""tables => tables.map(t =>
                ({left: t.scrollLeft, width: t.clientWidth, content: t.scrollWidth}))""")
        page.screenshot(path=self.root / info["screen"], timeout=10000)
        (self.root / (stem + ".txt")).write_text(safe(page.locator("body").inner_text()))
        save(self.root / (stem + ".json"), info)
        self.shots.append(stem)
        self.log("capture", screen=stem, status=info["status"], run=self.run)
        if info["questions"]:
            self.questions.append(info)
            save(self.root / "questions.json", self.questions)
        if info["overflow"] > 1:
            self.error(f"{stem} overflows by {info['overflow']} px")
        return info

    def download(self):
        if self.page.locator("#main-run[inert]").count():
            self.page.keyboard.press("Escape")
        report = self.page.locator("#report")
        report.wait_for()
        check(report.inner_text().strip(), "Empty report preview")
        source = self.page.locator("#report-source")
        original = source.text_content() if source.count() else report.text_content()
        with self.page.expect_download() as event:
            self.page.locator("#download").click()
        download = event.value
        file = self.root / "download.md"
        download.save_as(file)
        data = file.read_bytes()
        check(download.suggested_filename == "MODAL-ASO-report.md", "Unexpected download name")
        check(data.strip() and data == original.encode(), "Download differs from original report")
        digest = hashlib.sha256(data).hexdigest()
        self.verified_download = (self.run, digest)
        self.log("download verified", run=self.run, bytes=len(data), sha256=digest)
        return data.decode()

    def has_verified_download(self):
        file = self.root / "download.md"
        return (self.verified_download is not None and file.is_file()
                and self.verified_download == (self.run, hashlib.sha256(file.read_bytes()).hexdigest()))
