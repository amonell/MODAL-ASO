"""The optional Space UI test tool keeps paid runs and Codex judgments explicit."""
import argparse
import json
import hashlib
import sys

import pytest

pytest.importorskip("playwright")
pytest.importorskip("starlette")
pytest.importorskip("uvicorn")
from deployment.ui_test import __main__ as cli, evidence
from deployment.ui_test.browser import SIZES, safe, save
from deployment.ui_test.checks import CASES, check_copy


def attempt(directory, i, mode="soak", outcome="passed", review="pending"):
    root = directory / f"20261223T11000000000{i}Z-manual-cccccc"
    root.mkdir()
    save(root / "result.json", dict(id=root.name, outcome=outcome, review=review, mode=mode, step=0,
                                    case="manual", size="phone"))
    return root


def rate(root, verdict):
    evidence.review(root, argparse.Namespace(layout="Readable fit", copy="Clear choices",
                                             results="Report checked", verdict=verdict))


def test_offline_history_is_bounded_but_every_failure_and_review_survives(tmp_path):
    keep = [attempt(tmp_path, 0, outcome="failed"), attempt(tmp_path, 1, review="pass"),
            attempt(tmp_path, 2, mode="live"), attempt(tmp_path, 3, mode="codex"),
            attempt(tmp_path, 4, mode="offline"), attempt(tmp_path, 5)]
    (keep[-1]/"KEEP").touch()
    removed = attempt(tmp_path, 6)
    keep.append(attempt(tmp_path, 7))
    evidence.trim(tmp_path, keep=1)
    assert not removed.exists() and all(root.exists() for root in keep)


def test_codex_waits_for_a_verdict_and_retests_issues(tmp_path):
    assert evidence.next_step(tmp_path) == 0
    first = attempt(tmp_path, 1, "codex")
    assert evidence.next_step(tmp_path) is None
    rate(first, "issue")
    assert evidence.next_step(tmp_path) == 0
    second = attempt(tmp_path, 2, "codex")
    rate(second, "pass")
    assert evidence.next_step(tmp_path) == 1
    assert json.loads((first/"review.jsonl").read_text())["verdict"] == "issue"
    failed = attempt(tmp_path, 3, "codex", "failed")
    with pytest.raises(AssertionError, match="incomplete"):
        rate(failed, "pass")
    rate(failed, "uncertain")
    assert evidence.next_step(tmp_path) == 0
    interrupted = attempt(tmp_path, 4, "codex", "running")
    assert evidence.next_step(tmp_path) is None
    assert evidence.read(interrupted)["outcome"] == "interrupted"


def test_explicit_offline_rotation_and_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("MODAL_UI_OUTPUT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ui", "run", "--offline", "--cycles", "4"])
    attempts = []
    monkeypatch.setattr(cli, "attempt", lambda d, a, c, s, m: attempts.append((c, s, m)) or "passed")
    assert cli.main() == 0
    assert len(attempts) == 4 * len(CASES)
    assert set(attempts) == {(case, size, "soak") for case in CASES for size in SIZES}
    assert "live" not in CASES
    (tmp_path/"STOP").touch()
    attempts.clear()
    monkeypatch.setattr(sys, "argv", ["ui", "run", "--forever"])
    assert cli.main() == 0 and not attempts
    monkeypatch.setattr(sys, "argv", ["ui", "next"])
    assert cli.main() == 0 and not attempts


def test_live_defaults_and_explicit_alternatives(tmp_path, monkeypatch):
    monkeypatch.setenv("MODAL_UI_OUTPUT", str(tmp_path))
    attempts = []

    def record(directory, args, case, size, mode, step=None):
        attempts.append((case, size, mode, getattr(args, "prompt", None), step))
        return "delivered" if case == "live" else "passed"

    monkeypatch.setattr(cli, "attempt", record)
    for cmd in ("next", "run", "drive", "drive --live --allow-billing", "drive --offline",
                "drive --fixture upload", "next --offline", "run demo", "run --offline open"):
        monkeypatch.setattr(sys, "argv", ["ui", *cmd.split()])
        assert cli.main() == 0
    assert [a[0] for a in attempts] == ["live"]*4 + ["manual", "upload", "manual", "demo", "open"]
    assert attempts[0][2:] == ("codex-live", cli.REQUESTS[0], 0)
    assert attempts[1][2:] == ("live", cli.REQUESTS[0], None)
    assert attempts[2][2:] == ("live", None, None)
    attempts.clear()
    monkeypatch.setattr(sys, "argv", ["ui", "run", "all"])
    assert cli.main() == 0
    assert all(a[0] == "live" for a in attempts) and [a[3] for a in attempts] == list(cli.REQUESTS)
    attempts.clear()
    monkeypatch.setattr(sys, "argv", ["ui", "run", "--cycles", "4"])
    assert cli.main() == 0
    assert [a[1] for a in attempts] == list(SIZES)
    assert [a[3] for a in attempts] == list(cli.REQUESTS) + [cli.REQUESTS[0]]
    attempts.clear()
    monkeypatch.setattr(sys, "argv", ["ui", "next", "--request", "Check my report", "--size", "phone"])
    assert cli.main() == 0 and attempts == [("live", "phone", "codex-live", "Check my report", 0)]
    attempts.clear()
    for args in (["--request", " "], ["--request", "x"*4001], ["demo", "--request", "test"], ["open"]):
        monkeypatch.setattr(sys, "argv", ["ui", "run", *args])
        with pytest.raises(AssertionError):
            cli.main()
    assert not attempts


def test_no_automatic_paid_retry_or_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("MODAL_UI_OUTPUT", str(tmp_path))
    attempts = []
    monkeypatch.setattr(cli, "attempt", lambda d, a, c, s, m: attempts.append(c) or "unresolved")
    monkeypatch.setattr(sys, "argv", ["ui", "run", "--forever"])
    assert cli.main() == 1 and attempts == ["live"]
    attempts.clear()
    next_run = attempt(tmp_path, 1, "codex-live", "unresolved")
    monkeypatch.setattr(sys, "argv", ["ui", "next"])
    assert cli.main() == 0 and not attempts
    assert evidence.next_step(tmp_path, "codex") == 0
    rate(next_run, "uncertain")
    assert evidence.next_step(tmp_path, "codex-live") == 0
    monkeypatch.delenv("MODAL_UI_PILOT", raising=False)
    with pytest.raises(AssertionError, match="installed pilot"):
        with cli.site(tmp_path, "live"):
            pytest.fail("Unexpected server")


@pytest.mark.parametrize("missing", ["", "mode", "journal", "response", "session", "run", "delivery", "claim",
                                     "submit", "download", "digest", "other_tab", "wrong_size", "browser_log"])
def test_live_pass_requires_matched_model_receipt(tmp_path, missing):
    root = attempt(tmp_path, 1, "codex-live", "delivered")
    info = evidence.read(root)
    session, run = "0123456789ab", "ff0011001100"
    info.update(case="live", run=run)
    log = root / f"pilot-{session}.jsonl"
    (root / "startup.log").write_text(f"Session {session} · Logs {log}\n")
    rows = [dict(event="session_started", mode="demo" if missing == "mode" else "live", build="abcdef0"),
            dict(event="browser_upload" if missing != "submit" else "browser_cancel"),
            dict(event="claimed" if missing != "claim" else "other"), dict(event="provider", status="started"),
            dict(event="provider", status="completed", run=None, cost=99),
            dict(event="provider", status="failed" if missing == "response" else "completed", cost=0.005,
                 run="0123456789ac" if missing == "run" else run,
                 session="feeddd000888" if missing == "session" else session),
            dict(event="worker_result", status="complete")]
    if missing != "delivery":
        rows.append(dict(event="delivered"))
    if missing != "journal":
        log.write_text("".join(json.dumps(dict(session=session, run=run) | row) + "\n" for row in rows))
    content = b"Report\n"
    if missing != "download":
        (root / "download.md").write_bytes(content)
    event = dict(step="download verified", bytes=len(content) if missing != "wrong_size" else 1,
                 run="ee0011001100" if missing == "other_tab" else run,
                 sha256=hashlib.sha256(b"changed" if missing == "digest" else content).hexdigest())
    if missing != "browser_log":
        (root / "events.jsonl").write_text(json.dumps(event) + "\n")
    evidence.summarize(root, info)
    if missing:
        assert evidence.read(root)["outcome"] == "unresolved"
        with pytest.raises(AssertionError):
            rate(root, "pass")
    else:
        assert info["provider"] == dict(started=1, completed=1, priced=1, reported_usd=0.005)
        assert info["pilot_build"] == "abcdef0"
        assert info["outcome"] == "delivered"
        (root / "download.md").write_bytes(b"Edited\n")
        with pytest.raises(AssertionError):
            rate(root, "pass")
        (root / "download.md").write_bytes(content)
        rate(root, "pass")
        assert evidence.next_step(tmp_path, "codex-live") == 1


@pytest.mark.parametrize("fault", ["", "cancel", "worker", "late-call", "download"])
def test_live_cancel_requires_a_confirmed_stop_in_the_same_run(tmp_path, fault):
    root = attempt(tmp_path, 1, "codex-live", "cancelled")
    info = evidence.read(root)
    session, run = "0123456789ab", "ff0011001100"
    info.update(case="live", run=run)
    log = root / f"pilot-{session}.jsonl"
    (root / "startup.log").write_text(f"Session {session} · Logs {log}\n")
    rows = [dict(event="session_started", mode="live"), dict(event="browser_submit"),
            dict(event="claimed"), dict(event="provider", status="completed"),
            dict(event="browser_cancel", status="stopping", run="another" if fault == "cancel" else run),
            dict(event="worker_result", status="failed" if fault == "worker" else "cancelled"),
            dict(event="delivered")]
    if fault == "late-call":
        rows.append(dict(event="provider", status="started"))
    if fault == "download":
        (root / "download.md").write_text("Unexpected report")
    log.write_text("".join(json.dumps(dict(session=session, run=run) | row) + "\n" for row in rows))
    evidence.summarize(root, info)
    if fault:
        assert info["outcome"] == "unresolved"
        with pytest.raises(AssertionError):
            rate(root, "pass")
    else:
        assert info["outcome"] == "cancelled" and info["worker_result"] == "cancelled"
        rate(root, "pass")


def test_live_timer_pauses_for_decisions_and_records_progress_after_answers(tmp_path, monkeypatch):
    import shutil
    from deployment.ui_test import browser as runner
    if not (shutil.which("google-chrome") or shutil.which("chromium")):
        pytest.skip("Needs a local Chromium browser")
    with runner.chrome() as browser:
        visit = runner.Visit(browser, tmp_path, "small")
        page = visit.new_page()
        page.set_content("""
            <span id="status">Running</span><span id="clock">0</span>
            <div id="log" hidden><p>Starting</p></div>
            <section id="review" hidden>Review</section>
            <button id="answer0" hidden>Answer</button>
            <button id="cancel" onclick="this.innerText='Stopped'">Cancel</button>""")
        def tick(now):
            monkeypatch.setattr(runner, "monotonic", lambda: now)
            return visit.progress.observe(visit)
        assert not tick(0)
        page.evaluate("document.getElementById('answer0').hidden = false")
        assert not tick(500)
        page.evaluate("document.getElementById('answer0').hidden = true")
        assert not tick(501)
        page.evaluate("document.getElementById('review').hidden = false")
        assert not tick(1000)
        page.evaluate("document.getElementById('review').hidden = true")
        assert not tick(1001)
        for i in range(15):
            page.evaluate("document.getElementById('log').append(document.createElement('p'))")
            assert not tick(1100 + i * 30)
        assert len(visit.shots) == 12
        page.evaluate("document.getElementById('clock').innerText = '4m'")
        for t, line in [(1590, "The model service is busy. Retrying in about 61 seconds."),
                        (1651, "The model service did not respond. Retrying.")]:
            page.evaluate("""text => {
                const p = document.createElement('p');
                p.textContent = text;
                document.getElementById('log').append(p);
            }""", line)
            assert not tick(t)
        page.evaluate("document.getElementById('status').innerText = 'Reconnecting'")
        assert not tick(1725)
        page.evaluate("document.getElementById('status').innerText = 'Running'")
        assert not tick(1759)
        assert tick(1760)
        assert visit.shots[-1].endswith("-stalled") and page.locator("#cancel").inner_text() == "Stopped"


@pytest.fixture
def space_visit(tmp_path):
    import shutil
    from deployment.ui_test.browser import ROOT, Visit, chrome
    if not (shutil.which("google-chrome") or shutil.which("chromium")):
        pytest.skip("Needs a local Chromium browser")
    site = ROOT / "deployment/space/site"
    with chrome() as browser:
        visit = Visit(browser, tmp_path, "small")
        page = visit.new_page()

        def local(route):
            file = route.request.url.removeprefix("http://space/").split("?")[0]
            if file == "api/availability":
                route.fulfill(json={"status": "ready"})
            elif file in ("index.html", "app.js", "review.js", "report.js", "style.css"):
                route.fulfill(path=site/file)
            else:
                route.abort()

        page.route("**/*", local)
        page.goto("http://space/index.html")
        visit.run = "aa0011001100"
        yield visit


def test_pasted_reply_shows_five_rows_and_warns_only_on_trimmed_lines(space_visit):
    page = space_visit.page
    job = dict(status="question", run=space_visit.run, round=1,
               questions=["Please paste the column.", "Which groups?"],
               explanations=["The column is missing. It determines the count.",
                             "Two groups are shown. Confirm which ones to count."],
               background="Only the rows shown will count.")
    page.evaluate("job => show(job)", job)
    field = page.locator("#answer0")
    short = field.bounding_box()["height"]
    field.fill("0\n\n6\n3\n-1")
    assert field.bounding_box()["height"] > short
    assert field.evaluate("e => e.scrollHeight <= e.clientHeight")
    note = page.locator("#edge-note0")
    assert note.is_hidden()
    for value in ["\n0\n1", "0\n1\n  "]:
        field.fill(value)
        page.evaluate("job => show(job)", job)
        assert field.input_value() == value
        assert note.is_visible() and page.locator("#edge-note1").is_hidden()
        assert "removed" in note.inner_text()
        assert all(q["linked"] for q in space_visit.capture("note")["questions"])
    field.fill("missing\n0\n1\nmissing")
    assert note.is_hidden() and field.get_attribute("aria-describedby") == "background why0"
    field.fill("1\n" * 250 + "0")
    assert field.evaluate("e => e.clientHeight < e.scrollHeight && e.clientHeight <= innerHeight * 0.36")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    page.evaluate("job => show(job)", dict(job, round=2))
    assert field.input_value() == "" and note.is_hidden()


def test_report_preview_is_safe_scrollable_and_download_matches_after_reset(space_visit, tmp_path):
    from deployment.ui_test.checks import report_end
    visit = space_visit
    page = visit.page
    raw = ("# Observations\n\n| Status | Count | Share |\n| --- | --- | --- |\n"
           "| Done | 2 | 40% |\n| Pending | 2 | 40% |\n| Skipped | 1 | 20% |\n\n"
           "## More results\n| Name | Explanation |\n|---|---|\n"
           "| Team \\| one | " + "long" * 100 + " |\n\n"
           "- **Note** <img src=x onerror=alert(1)> [link](javascript:alert(1))\n"
           "\x60\x60\x60\n| literal |\n|---|\n\x60\x60\x60\n")
    page.evaluate("job => show(job)", dict(status="complete", run=visit.run, report=raw))
    assert page.locator("#report table").count() == 2
    assert page.locator("#report th").first.inner_text() == "Status"
    assert page.locator("#report td").all_inner_texts()[:3] == ["Done", "2", "40%"]
    assert page.locator("#report td").all_inner_texts()[-2] == "Team | one"
    assert not page.locator("#report img, #report a, #report script").count()
    assert page.locator("#report pre").inner_text().startswith("| literal |")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    assert page.locator(".table-scroll").first.evaluate("e => e.scrollWidth <= e.clientWidth")
    assert page.locator(".table-scroll").last.evaluate("e => e.scrollWidth > e.clientWidth")
    summary = ("| Comparison | Number retained | Rows counted | Percent retained |\n"
               "|---|---|---|---|\n| Retained out of requested | 12 | 18 | 66.7% |")
    page.evaluate("text => renderReport(document.getElementById('report'), text)", summary)
    cell = page.locator("#report td").last
    assert cell.get_attribute("data-label") == "Percent retained"
    assert cell.evaluate("e => getComputedStyle(e).display") == "grid"
    assert page.locator(".table-scroll").evaluate("e => e.scrollWidth <= e.clientWidth")
    page.set_viewport_size({"width": 1280, "height": 720})
    assert cell.evaluate("e => getComputedStyle(e).display") == "table-cell"
    page.locator("#report").evaluate("e => e.style.width = '538px'")
    assert page.locator(".table-scroll").evaluate("e => e.scrollWidth <= e.clientWidth")
    assert cell.evaluate("e => getComputedStyle(e).whiteSpace") == "nowrap"
    page.locator("#report").evaluate("e => e.style.removeProperty('width')")
    page.evaluate("text => renderReport(document.getElementById('report'), text)", raw)
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#source summary").click()
    page.locator("#toggle").click()
    assert page.locator("#main-run[inert]").count()
    assert visit.download() == raw
    assert page.locator("#activity").is_hidden()
    assert page.locator("#source[open]").count()
    report_end(visit)
    assert page.locator("#report-source").is_hidden()
    page.locator("#reset").scroll_into_view_if_needed()
    assert page.evaluate("window.scrollY > 0")
    page.click("#reset")
    page.locator("#request").wait_for()
    page.wait_for_load_state()
    assert page.evaluate("window.scrollY") == 0
    assert page.locator("#submit").bounding_box()["y"] < 844
    assert visit.has_verified_download()
    visit.run = "aa0011001101"
    assert not visit.has_verified_download()
    visit.run = "aa0011001100"
    (tmp_path / "download.md").write_text("changed")
    assert not visit.has_verified_download()


def test_bad_explanations_and_private_tokens_are_detected():
    row = dict(field="answer0", linked=True, required=True, blank=True, label="Which entry?",
               why="There are two entries. Choose one for the comparison.")
    body = dict(questions=[row], focus="answer0")
    check_copy(body)
    short = dict(row, why="I’ll use this entry as the reference.")
    check_copy(dict(body, background="Two entries have the same name.", questions=[short]))
    with pytest.raises(AssertionError):
        check_copy(dict(body, background="Two entries have the same name.", questions=[dict(row, why="")]))
    paste = dict(row, label="Please paste the column.", why="I need the values. Mark missing entries clearly.")
    check_copy(dict(body, questions=[paste]))
    check_copy(dict(body, questions=[dict(paste, label="Please supply the column.")]))
    check_copy(dict(body, questions=[dict(paste, label="Please define the symbols.")]))
    with pytest.raises(AssertionError, match="needs review"):
        check_copy(dict(body, questions=[dict(paste, label="Please supply the file path.")]))
    with pytest.raises(AssertionError, match="needs review"):
        check_copy(dict(body, questions=[dict(paste, why="The proposed question is blocking. Please fill it in.")]))
    with pytest.raises(AssertionError, match="Reused"):
        check_copy(dict(body, questions=[row, row]))
    for text in ("Use [placeholder]. Confirm this.", "Use tool_name. Confirm.", "No context."):
        with pytest.raises(AssertionError):
            check_copy(dict(body, questions=[dict(row, why=text)]))
    assert "pilot=" not in safe("http://127.0.0.1:8100/#pilot=" + "1"*64)
    assert "sk-test" not in safe("sk-test")


def test_browser_main_uses_private_state(monkeypatch, tmp_path):
    tmp_path.chmod(0o755)
    monkeypatch.setenv("MODAL_UI_OUTPUT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ui", "status"])
    with pytest.raises(AssertionError, match="private"):
        cli.main()
