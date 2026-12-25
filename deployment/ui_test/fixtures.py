"""A local, unbilled controller for exercising the real Space from a browser.

Only the controller's decisions and input data are scripted. Use the production
question presenter, review protocol, worker pipes, Space and report renderer.
This module is never imported by the deployed pilot.
"""
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
from time import sleep

import httpx

from aso_agents.design_review import Reviewer, ReviewStop
from aso_agents.intake.terminal import _cli_message_for_tool
from aso_agents.readable_report import basic_document
from aso_agents.report_explorer_data import project_records
from deployment.space.protocol import decode_dna
from deployment.worker import clarify, journal, local, run, worker


def sample_file():
    def packet(kind, data):
        return struct.pack(">BI", kind, len(data)) + data

    return (struct.pack(">BI8sHHH", 9, 14, b"SnapGene", 1, 14, 14) +
            packet(6, b"<Notes><Description>UI example</Description></Notes>") +
            packet(10, b'<Features><Feature name="Exon 1" type="exon">'
                   b'<Segment range="1-4" color="#999999" /></Feature></Features>') +
            packet(0, b"\0NNNN") + packet(2, b"x" * 125000))


def send(message):
    print(json.dumps(message), flush=True)


def receive():
    return json.loads(input())


def progress(tool):
    send({"status": "progress", "line": _cli_message_for_tool(tool, 1)})


def ask(review):
    send({"status": "review", "review": review})
    return receive()["decision"]


def questions(case):
    if case == "upload":
        file = "Which annotation in the attached file should I use?"
        cells = "Which cell type should I consider?"
        yield [file, cells], dict(context="I found one labeled exon in the example file.", question_details=[
            dict(question=cells, reason="The file does not specify a cell type.",
                 why_this_matters="Name a cell type to focus the expression check, or say to keep it general."),
            dict(question=file, reason="The file labels a region as Exon 1.",
                 why_this_matters="Choose Exon 1 to use that region, or describe a different part of the file.")])
        return
    if case == "activity":
        return
    choice = dict(isoform_label="full length SMN2", transcript_id="ENST00000000001",
                  versioned_id="ENST00000000001.3", display_name="Example-201",
                  lookup_source="example catalog v42", feature="retaining exon 7",
                  equal_matches=True, is_default=True)
    if case == "open":
        del choice["is_default"]
    yield ["For 'full length SMN2', should I use ENST00000000001?"], dict(
        kind="isoform_transcript_confirmation", transcript_choices=[choice])
    if case == "manual":
        yield ["Should I limit the comparison to four entries?"], dict(
            reason="You asked for about four examples.",
            why_this_matters="A strict limit leaves out extra entries. A preference lets me show alternatives.")


def activity(root):
    """Keep the demo in the running state until the browser has inspected it."""
    for name in ("validate_goal_schema", "materialize_region_constraints", "build_steric_regions",
                 "emit_tiling_config", "collect_steric_results", "filter_steric_tiles",
                 "annotate_offtarget_expression", "score_steric_uniqueness", "run_splice_eval",
                 "build_routing_plan", "summarize_routes", "trace_filter_decisions", "analyze_artifact",
                 "compare_aso_sets", "build_composite_report"):
        progress("tool_" + name)
    for gate in ("more", "finish"):
        while not (root / gate).exists():
            sleep(.1)
        progress("tool_execute_route_goal" if gate == "more" else "tool_persist_run_outputs")


def controller(case, root):
    os.chdir(root)
    job = receive()
    if case == "upload" and decode_dna(job.get("attachment")) != sample_file():
        raise ValueError("The sample did not reach the worker intact")
    for tool in ("tool_parse_goal_request", "tool_reference_preflight", "tool_resolve_isoforms_and_sites"):
        progress(tool)
    if case == "failure":
        return {"status": "failed"}
    if case == "activity":
        activity(root)
    answers = []
    for index, (items, context) in enumerate(questions(case), 1):
        Path(f"source-{index}.json").write_text(json.dumps(dict(questions=items, context=context), indent=2))
        answers.extend(clarify.resolve(items, context, job["request"], send, receive))

    rows = [dict(id=f"Example {i:02}", Start=10*i+1, End=10*i+12, Synthesis="N"*12)
            for i in range(24)]
    note = ""
    receipt = ""
    if job.get("reviews"):
        while True:
            reviewer = Reviewer(ask)
            try:
                reviewer.plan(".", dict(gene_symbol="SMN2", intent="Practice with fictional positions",
                                        label=note or "Review example entries"))
                rows = reviewer.choose(rows, title="Examples", axis="Sample transcript",
                                       entry={"exons_tx": [dict(index=i+1, start=1, end=90) for i in range(3)]})
                receipt = reviewer.summary()
                break
            except ReviewStop as stop:
                if stop.action != "revise":
                    return {"status": "cancelled"}
                note = stop.note
    progress("tool_build_report_payload")
    progress("tool_write_markdown_report")
    report = (receipt + "# Browser test\n\nFictional examples only. No model or scientific analysis ran.\n\n"
              + "## Request\n\n" + job["request"] + "\n\n## Answers in order\n\n"
              + "\n".join("- " + a["answer"] for a in answers)
              + ("\n\nRequested change — " + note if note else "")
              + "\n\n## Selected entries\n\n" + "\n".join("- " + r["id"] for r in rows)
              + "\n\n## Limitations\n\nThese rows only test the interface.\n")
    directory = Path.cwd() / "runs/example"
    directory.mkdir(parents=True)
    (directory / "report.md").write_text(report)
    # This separate local HTML view is never delivered by the Space.
    data = project_records([dict(name=r["id"], antisense_5to3=r["Synthesis"],
                                 binding_intervals_bed0_half_open=[["chr1", r["Start"]-1, r["End"]]])
                            for r in rows])
    (directory / "report.html").write_text(basic_document("Browser test", report, candidate_data=data))
    return run.deliver({"status": "completed", "run_dir": str(directory)})


def serve(case, root):
    log = journal.Journal.start(root, "offline_ui")
    with local.browser(0, False, log) as (host, auth), httpx.Client(timeout=8, trust_env=False) as client:
        def post(**data):
            return worker.post(client, host, auth, data)

        while not (claim := post(ready=True, reviews=True)):
            sleep(.15)
        job = log.request(claim.pop("run"))
        ticket = claim.pop("ticket")
        job.record("claimed", attachment=bool(claim.get("attachment")))
        with subprocess.Popen([sys.executable, "-B", "-m", __spec__.name, case, str(root), "controller"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
            try:
                worker.write(child, claim)
                result = worker.serve(child, lambda msg: post(ticket=ticket, **msg), (), log=job)
            finally:
                if child.poll() is None:
                    child.terminate()
        job.record("worker_result", status=result["status"])
        post(ticket=ticket, **result)
        while True:  # Keep the same tab available for recovery and New request.
            post(ready=True, reviews=True)
            sleep(1)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        send(controller(sys.argv[1], Path(sys.argv[2])))
    else:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            serve(sys.argv[1], Path(sys.argv[2]))
        except KeyboardInterrupt:
            pass
