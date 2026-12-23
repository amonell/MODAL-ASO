"""Exercise the installed pilot through its normal form and decision controls."""
import sys
from time import monotonic

from playwright.sync_api import expect

from .browser import safe
from .checks import check_entry, report_end
from .drive import drive

# Public, self-contained requests. No fabricated worker replies or model output.
REQUESTS = (
    "I'm reviewing a MODAL-ASO report. In the same column one row says 'not evaluated' and another "
    "says '0.0000'. Explain the difference in plain language and tell me what I can conclude from "
    "each entry. Just explain the report, without designing anything.",
    "Please check this little ASO report table for missing values. Row A has 0, B has no value, "
    "C has 6 and D has 3. How many values were reported, and what is their mean? "
    "Show the arithmetic and explain how you treated A and B. Use only this table.",
    "My MODAL-ASO report has four records with labels A, B, A and C, in that order. "
    "Summarize which labels are repeated and give the row numbers. Can I tell from the labels "
    "alone whether two records are identical? Use only the information provided.",
)
# Codex uses a terminal and can supply a genuinely missing input. An unattended
# shell rotation starts with self-contained requests so it can normally finish.
CODEX_REQUESTS = (
    REQUESTS[0],
    "I am checking a small ASO report for missing values. Could you tell me how many rows have a value "
    "and what their mean is? I forgot to paste the numeric column. Please ask me for that column, "
    "then use only the numbers I give you. Show the arithmetic in a short report.",
    *REQUESTS[1:],
)


def live_request(visit, request):
    page = visit.page
    loc = page.locator
    expect(loc("#demo")).to_be_hidden()
    check_entry(visit)
    loc("#request").fill(request)
    expect(loc("#request")).to_have_value(request)
    visit.capture("draft")
    loc("#submit").click()
    expect(loc("#prompt")).to_have_text(request, timeout=20000)
    loc("#run").wait_for()
    submitted = visit.capture("submitted")
    print(f"Run {visit.run} · waiting for the worker", flush=True)
    previous = (submitted["status"], 0, "")
    changed = monotonic()
    while True:
        if loc("#reset").is_visible():
            expect(loc("#dots")).to_be_hidden()
            info = visit.capture("result")
            if not loc("#download").is_visible():
                print(safe(info["status"]), flush=True)
                return "unresolved"
            visit.download()
            report_end(visit)
            return "delivered"
        if loc("#answer0").is_visible() or loc("#review").is_visible():
            expect(loc("#dots")).to_be_hidden()
            print("Decision needed. Inspect the screen before answering.", flush=True)
            if not sys.stdin.isatty():
                visit.capture("decision")
                print("No interactive terminal. Ending the attempt without answering or approving.")
                return "incomplete"
            return drive(visit, "live")
        # Ignore the elapsed-time label and routine heartbeats.
        current = (loc("#status").inner_text(), loc("#log p").count(), loc("#log").text_content()[-200:])
        if previous != current:
            if current[0] != previous[0] or (not previous[1] and current[1]):
                visit.capture("progress")
            previous, changed = current, monotonic()
            print(safe(f"{visit.run} · {current[0]} · {current[1]} activity lines"), flush=True)
        if monotonic() - changed > 240:
            visit.capture("stalled")
            print("No visible progress for four minutes. Stopping this attempt. Check the worker log.")
            if loc("#cancel").is_visible():
                loc("#cancel").click()
            return "unresolved"
        page.wait_for_timeout(600)
