"""A small browser console for Codex. Use one line per command via an interactive terminal."""
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread
from time import monotonic

from playwright.sync_api import Error as BrowserError, TimeoutError as WaitExpired

from .browser import SIZES, check, dimensions, safe
from .checks import check_copy, report_end
from .fixtures import sample_file

HELP = """show | text CSS | fill CSS text | click CSS | key KEY | wait CSS | next
attach sample-or-path | size desktop/laptop/phone/small | scroll PIXELS | across CSS PIXELS
reload | download | help | quit
Use visible controls. Examples: fill #request My example   /   click #submit   /   next
next waits up to 25s for a question, review or result. Repeat while the worker runs."""
DECISION = "#answer0:visible, #review:visible, #reset:visible, #alert:visible, #file-error:visible"


def act(visit, command):
    page = visit.page
    verb, _, arg = command.partition(" ")
    if verb == "click":
        page.locator(arg).click()
    elif verb == "fill":
        field, _, value = arg.partition(" ")
        page.locator(field).fill(value.replace(r"\n", "\n"))
    elif verb == "attach":
        check(not visit.saved, "Uploads are only available on the Space")
        file = (dict(name="sample.dna", mimeType="application/octet-stream", buffer=sample_file())
                if arg == "sample" else str(Path(arg).resolve(strict=True)))
        if isinstance(file, str):
            check(Path(file).suffix.lower() == ".dna", "Choose a public .dna test file")
            check(Path(file).is_file(), "Choose a regular test file")
        page.locator("#picker").set_input_files(file)
    elif verb == "key":
        page.keyboard.press(arg)
    elif verb == "scroll":
        page.mouse.wheel(0, int(arg))
        page.wait_for_timeout(180)
    elif verb == "across":
        selector, pixels = arg.rsplit(" ", 1)
        page.locator(selector).hover()
        page.mouse.wheel(int(pixels), 0)
        page.wait_for_timeout(180)
    elif verb == "reload":
        page.reload()
        if not visit.saved:
            page.locator("#status:visible, #submit:enabled, #alert:visible").first.wait_for()
    elif verb == "wait":
        page.locator(arg).first.wait_for()
    elif verb == "next":
        try:
            page.locator(DECISION).first.wait_for(timeout=25000)
        except WaitExpired:
            print("Still waiting. Inspect the current status before continuing.")
    elif verb == "size":
        check(arg in SIZES, "Use desktop, laptop, phone or small")
        page.set_viewport_size(dimensions(arg))
        page.wait_for_timeout(100)
    elif verb == "download":
        visit.download()
        print("Verified download.md against the displayed report.")
    elif verb == "text":
        print(safe(page.locator(arg).inner_text())[:8000])
    elif verb == "help":
        print(HELP)
    else:
        check(verb == "show", "Unknown command. Type help.")


def drive(visit, case):
    print(HELP)
    if case == "live":
        print("LIVE. Submitting uses credits. Only one submission is allowed in this tab.")
    commands = Queue()

    def reader():
        # Avoid holding a buffered stdin lock at shutdown on an idle terminal.
        pending = b""
        while block := os.read(sys.stdin.fileno(), 8192):
            pending += block
            while b"\n" in pending:
                line, _, pending = pending.partition(b"\n")
                commands.put(line.decode("utf8", "replace") + "\n")
                if line.strip() == b"quit":
                    return
        if pending:
            commands.put(pending.decode("utf8", "replace"))
        commands.put("")

    Thread(target=reader, daemon=True).start()
    deadline = monotonic() + 3600
    action = "show"
    if case == "live":
        visit.progress.previous = None  # Start fresh when leaving a user decision.
    last_questions = None
    while True:
        page = visit.page
        try:
            act(visit, action)
        except (BrowserError, ValueError, OSError, AssertionError) as exc:
            print(safe(str(exc))[:280])
        if case == "live" and action.startswith(("click ", "key ")):
            # Let the page finish its POST so the snapshot and the next
            # command see the new round, not the one we just answered.
            page.locator("#request[readonly]").wait_for(state="detached", timeout=65000)
        info = visit.capture("view")
        if case == "live":
            questions = [(q["label"], q["why"]) for q in info["questions"]]
            if questions and questions != last_questions:
                try:
                    check_copy(info)
                except AssertionError as exc:
                    visit.error(str(exc))
                    print("Check this follow-up.", exc)
            last_questions = questions
        controls = page.evaluate("""() => [...document.querySelectorAll(
            'button, textarea, input, select, summary')].filter(e => e.getClientRects().length && !e.closest('[inert]'))
            .slice(0,40).map(e => [e.id ? '#'+e.id : e.dataset.action || e.dataset.role || e.localName,
            e.getAttribute('aria-label')||e.innerText.slice(0,60),e.disabled?'(disabled)':''].filter(Boolean).join(' '))""")
        print(safe(json.dumps(dict(screen=info["screen"], run=visit.run, state=info["status"],
                              questions=info["questions"], background=info["background"], controls=controls),
                         ensure_ascii=False)))
        print(safe(page.locator("body").inner_text())[:1700], flush=True)
        idle = min(deadline, monotonic() + 900)
        check_at = 0
        # Playwright dispatches route callbacks on this thread. Keep the tab
        # polling while Codex reads the screenshot or considers an answer.
        while monotonic() < idle:
            try:
                command = commands.get_nowait()
                break
            except Empty:
                if case == "live" and visit.submitted and monotonic() >= check_at:
                    if visit.progress.observe(visit):
                        return "unresolved"
                    check_at = monotonic() + .6
                page.wait_for_timeout(150)
        else:
            print("Idle or session timeout. Closing the private browser.")
            return "incomplete"
        if not command or command.strip() == "quit":
            break
        action = command.rstrip("\n")
    if case == "html":
        return "inspected"
    if visit.submitted and page.locator("#reset").is_visible():
        if page.locator("#download").is_visible():
            if not visit.has_verified_download():
                visit.download()
            if case == "live":
                report_end(visit)
            return "delivered"
        if page.locator("#status").inner_text() == "Design request cancelled":
            return "cancelled"
        return "unresolved"
    if (visit.submitted and visit.run and page.locator("#request").is_visible()
            and visit.has_verified_download()):
        # New request cleared the screen after we verified this run's download.
        return "delivered"
    return "incomplete"
