"""Run the Space with real browser actions. No browser-side job API calls."""
import re

from playwright.sync_api import expect

from .browser import check
from .fixtures import sample_file

CASES = {"manual": "desktop", "open": "phone", "upload": "small",
         "decline": "laptop", "cancel": "phone", "failure": "desktop", "activity": "laptop"}
PROMPTS = {
    "manual": "Show me about four examples for full length SMN2 that retain exon 7.",
    "open": "I want to compare full length SMN2. Is exon 7 relevant?",
    "upload": "Review the attached file and check expression.",
    "activity": "Show me the steps of the example comparison.",
}


def check_copy(info, *, demo=False):
    rows = info["questions"]
    check(rows and info["focus"] == rows[0]["field"], "Focus did not move to the first answer")
    check(len({row["why"] for row in rows}) == len(rows), "Reused an explanation for different questions")
    for row in rows:
        check(row["linked"] and row["required"] and row["blank"], "Check label, explanation, focus and empty field")
        text = row["label"] + " " + row["why"]
        if demo:
            check("scripted demo" in row["why"] and "reply" in row["label"], "Missing demo instruction")
        else:
            check(row["label"].endswith("?") or re.match(
                r"^(?:please )?(?:paste|enter|name|list|describe|define|provide|choose|select|share|specify|supply|send|give|confirm|type)\b",
                row["label"], re.I), "Expected a question or a direct instruction")
        minimum = 1 if info.get("background") else 2
        check(row["why"].strip() and minimum <= len(re.split(r"(?<=[.!?])\s+", row["why"])) <= 3,
              "Explain the decision and include context when none is shared")
        check(not re.search(r"\[.+?\]|\{.+?\}|/work/|tool_|\bundefined\b|\bnull\b|"
                            r"proposed question|sandbox[_ ]analysis|the user|is blocking|user-local|configured public|"
                            r"This part of the design request is still open|Which option should I use for this step|"
                            r"Tell me which option to use for this step|I need this detail to apply your request|"
                            r"\b(?:local|readable|absolute|file) path\b|upload (?:the|a|your) file",
                            text, re.I), "Placeholder or generic fallback needs review")


def followup(visit, name, answers):
    page = visit.page
    field = page.locator("#answer0")
    field.wait_for()
    expect(page.locator("#dots")).to_be_hidden()
    info = visit.capture(name)
    check_copy(info, demo=name == "demo-question")
    check(len(info["questions"]) == len(answers), "Unexpected question count")
    for i, value in enumerate(answers):
        page.locator(f"#answer{i}").fill(value)
    if len(answers) > 1:
        with page.expect_response("**/api/status"):
            pass
        for i, value in enumerate(answers):
            expect(page.locator(f"#answer{i}")).to_have_value(value)
        visit.capture(name + "-filled")
    page.locator("#answer").click()
    expect(field).to_be_hidden()
    return info


def review_html(visit, file):
    visit.open_html(file)
    loc = visit.page.locator
    expect(loc("[data-role=map]")).to_be_visible()
    visit.capture("html")
    search = loc("[data-role=search]")
    search.fill("Example 20")
    rows = loc("tbody tr[data-record]")
    expect(rows).to_have_count(1)
    rows.locator("summary").first.click()
    expect(rows.locator("details[open]")).to_contain_text("Selection")
    info = visit.capture("html-details")
    if any(t["content"] > t["width"] for t in info["tables"]):
        wrap = loc(".report-table-wrap").first
        wrap.hover()
        visit.page.mouse.wheel(4000, 0)
        visit.page.wait_for_function("""() => {
            const t = document.querySelector('.report-table-wrap');
            return t.scrollLeft + t.clientWidth >= t.scrollWidth - 1;
        }""")
        visit.capture("html-right")
    search.fill("no such entry")
    expect(rows).to_have_count(0)
    loc("[data-action=empty-reset]").click()
    expect(rows).to_have_count(12)


def activity(visit):
    page = visit.page
    loc = page.locator
    expect(loc("#status")).to_have_text("Design in progress")
    if not loc("#activity").is_visible():
        loc("#toggle").click()
    expect(loc("#log p")).to_have_count(18)
    expect(loc("#dots i:visible")).to_have_count(3)
    if page.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches"):
        expect(loc("#dots i").first).to_have_css("animation-name", "none")
    visit.capture("running")
    top = page.evaluate("scrollY")
    loc("#scroll").hover()
    page.mouse.wheel(0, -2500)
    expect(loc("#jump")).to_be_visible()
    (visit.root / "more").touch()
    expect(loc("#log p")).to_have_count(19)
    check(loc("#scroll").evaluate("e=>e.scrollTop===0") and page.evaluate("scrollY") == top,
          "A progress update moved the reader")
    visit.capture("scroll-paused")
    loc("#jump").click()
    expect(loc("#jump")).to_be_hidden()
    lines = loc("#log p").all_text_contents()
    page.context.set_offline(True)
    expect(loc("#status")).to_have_text("Reconnecting")
    expect(loc("#dots")).to_be_hidden()
    visit.capture("reconnecting")
    page.context.set_offline(False)
    expect(loc("#dots")).to_be_visible(timeout=8500)
    check(lines == loc("#log p").all_text_contents(), "History changed on reconnect")
    (visit.root / "finish").touch()
    expect(loc("#status")).to_have_text("Report ready", timeout=10000)
    expect(loc("#log p")).to_have_count(22)
    if page.viewport_size["width"] <= 800:
        page.keyboard.press("Escape")
    visit.download()
    visit.capture("recovered-report")


def report_end(visit):
    page = visit.page
    # A reader may finish inspecting the Markdown or the mobile Activity
    # drawer just before quitting. End must reach the rendered report.
    if page.locator("#main-run[inert]").count():
        page.keyboard.press("Escape")
    if page.locator("#source[open]").count():
        page.locator("#source summary").click()
    page.locator("#report").focus()
    page.keyboard.press("End")
    page.wait_for_function("""() => {
      const doc = document.scrollingElement;
      const report = document.getElementById('report').getBoundingClientRect();
      return doc.scrollTop + innerHeight >= doc.scrollHeight - 1 &&
             report.bottom > 0 && report.bottom <= innerHeight;
    }""")
    visit.capture("report-end")


def check_entry(visit):
    page = visit.page
    loc = page.locator
    expect(loc("#manual")).to_be_checked()
    expect(loc("#activity")).to_be_hidden()
    figure = loc("picture img")
    expect(figure).to_be_visible()
    check(figure.evaluate("""img => img.naturalWidth > 0 &&
      img.currentSrc.endsWith(innerWidth<=640 ? 'mechanisms-mobile.png' : 'mechanisms.png') &&
      Math.abs(img.height - img.width*img.naturalHeight/img.naturalWidth) < 2"""), "Wrong image or aspect ratio")
    check(loc("#submit").evaluate("e=>e.getBoundingClientRect().bottom<=innerHeight"), "Submit below first screen")
    visit.capture("entry")


def exercise(visit, case):
    page = visit.page
    loc = page.locator
    prompt = PROMPTS.get(case, PROMPTS["manual"])
    manual = case in ("manual", "decline", "cancel", "demo")
    w = page.viewport_size["width"]
    check_entry(visit)
    loc("#request").fill(prompt)
    if case == "upload":
        with page.expect_file_chooser() as event:
            loc("#attach").click()
        event.value.set_files(dict(name="bad.txt", buffer=b"no", mimeType="text/plain"))
        expect(loc("#file-error")).to_contain_text(".dna")
        loc("#picker").set_input_files(dict(name="bad.dna", buffer=b"bad", mimeType="application/octet-stream"))
        loc("#submit").click()
        expect(loc("#file-error")).to_contain_text("header")
        expect(loc("#request")).to_have_value(prompt)
        visit.capture("invalid-upload")
        loc("#remove").click()
        expect(loc("#attachment")).to_be_hidden()
        loc("#picker").set_input_files(dict(name="mock.dna", buffer=sample_file(), mimeType="application/octet-stream"))
        expect(loc("#filename")).to_have_text("mock.dna")
    if case in ("upload", "manual"):
        sample = loc(".example").last
        sample.click()
        expect(loc("#request")).to_have_value(sample.inner_text())
        expect(loc("#request")).to_be_focused()
        loc("#undo").click()
        expect(loc("#request")).to_have_value(prompt)
    if not manual:
        loc("#manual").uncheck()
    visit.capture("request")
    loc("#submit").click()
    expect(loc("#work")).to_be_visible()
    expect(loc("#prompt")).to_have_text(prompt)
    if case == "activity":
        activity(visit)
    elif case == "failure":
        expect(loc("#status")).to_have_text("Design request incomplete", timeout=10000)
        expect(loc("#download")).to_be_hidden()
        visit.capture("failure")
    elif case == "demo":
        loc("#approve").click()
        loc("#from").fill("220")
        loc("#keep").click()
        expect(loc("#approve")).to_have_text("Evaluate 22 candidates")
        visit.capture("demo-selection")
        loc("#approve").click()
        followup(visit, "demo-question", ["Test reply"])
        check("No model ran" in visit.download(), "Expected the installed scripted demo")
        visit.capture("demo-report")
    else:
        loc("#answer0").wait_for()
        expect(loc("#answer0")).to_be_focused()
        if case == "cancel":
            visit.capture("before-cancel")
            loc("#cancel").click()
        else:
            if case == "upload":
                answers = ["Use Exon 1.", "Keep it general."]
                info = followup(visit, "two-questions", answers)
                first, second = info["questions"]
                check("Exon 1" in first["why"] and "cell type" in second["why"] and info["background"],
                      "Missing or mismatched file and cell explanations")
            elif case == "open":
                answers = ["All forms retaining exon 7."]
                info = followup(visit, "open-question", ["Yes"])
                q = info["questions"][0]
                check("What do you mean" in q["label"] and "exon 7" in q["why"]
                      and not re.search("default|Example-201|ENST", str(q)), "Unverified suggestion")
                retry = followup(visit, "named-choice", answers)
                check("yes alone" in retry["background"], "Accepted a bare yes to an open question")
            else:
                before = visit.capture("suggestion")
                page.reload()
                loc("#answer0").wait_for()
                answers = ["All matching transcripts."]
                after = followup(visit, "restored", answers)
                check(before["questions"] == after["questions"], "Refresh changed the pending question")
                check(all(term in str(after["questions"]) for term in (
                    "full length SMN2", "example catalog v42", "retaining exon 7", "Example-201",
                    "ENST00000000001.3", "default reference", "several transcripts")), "Suggestion lacks support")
                if case == "manual":
                    answers.append("Four is a preference.")
                    later = followup(visit, "limits", answers[-1:])
                    why = later["questions"][0]["why"]
                    check("ENST" not in str(later["questions"]) and "limit" in why and "preference" in why,
                          "Stale or incomplete explanation in later round")
            if manual:
                loc("#plan").wait_for()
                visit.capture("plan")
                if case == "decline":
                    loc("#deny").click()
                    loc("#change").fill("Stop this practice run.")
                    loc("#approve").click()
                else:
                    note = "Show the second example list."
                    loc("#revise").click()
                    expect(loc("#approve")).to_be_disabled()
                    loc("#change").fill(note)
                    loc("#approve").click()
                    expect(loc("#plan")).to_contain_text(note, timeout=10000)
                    visit.capture("revised")
                    loc("#approve").click()
                    loc("#plot svg").wait_for()
                    visit.capture("selection")
                    loc("#from").fill("122")
                    loc("#keep").click()
                    loc("#clear").click()
                    loc("#next").click()
                    loc("#items input").first.focus()
                    expect(loc("#approve")).to_have_text("Evaluate 13 candidates")
                    loc("#items input").last.uncheck()
                    # Page two ends at Example 11, which just overlaps position 122.
                    expect(loc("#approve")).to_have_text("Evaluate 12 candidates")
                    visit.capture("filtered")
                    loc("#approve").click()
        if case in ("decline", "cancel"):
            expect(loc("#status")).to_have_text("Design request cancelled", timeout=10000)
            expect(loc("#download")).to_be_hidden()
            visit.capture("cancelled")
        else:
            expect(loc("#status")).to_have_text("Report ready", timeout=12000)
            visit.capture("results")
            text = visit.download()
            check("- " + "\n- ".join(answers) in text and prompt in text and "## Limitations" in text,
                  "Request, answers or limitations missing from report")
            if manual:
                check(note in text and "12 of 24 approved" in text and
                      re.findall(r"^- Example (\d+)$", text, re.M) == [str(i) for i in range(12, 24)],
                      "Report does not reflect the approved subset or revision")
            else:
                check("Candidate review" not in text, "Automatic mode incorrectly claimed approval")
            report_end(visit)
            if not loc("#activity").is_visible():
                loc("#toggle").click()
            lines = loc("#log p").all_inner_texts()
            check(len(lines) == len(set(lines)) and lines[-1] == "Writing the report.",
                  "Lost or duplicate progress")
            visit.capture("history")
            if w <= 800:
                page.keyboard.press("Escape")
    expect(loc("#dots")).to_be_hidden()
    loc("#reset").click()
    expect(loc("#submit")).to_be_enabled(timeout=10000)
    expect(loc("#log p")).to_have_count(0)
    expect(loc("#request")).to_have_value("")
    check(page.evaluate("window.scrollY === 0"), "New request retained the previous scroll position")
    visit.capture("new-request")
    if case == "manual":
        review_html(visit, visit.root / "runs/example/report.html")
    check(not visit.errors, "Browser errors or layout overflow. See events.jsonl")
