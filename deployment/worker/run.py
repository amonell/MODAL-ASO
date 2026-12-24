"""Bridge one private job to the normal MODAL-ASO CLI, inside the job namespace."""
import json
from contextlib import nullcontext
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import activity, clarify, journal
else:
    import activity
    import clarify
    import journal


def standalone_text(text):
    # These links belong to the CLI's run directory. Only the Markdown file
    # crosses the worker boundary. Retain the label and flag the missing file.
    text = re.sub(r"(?m)^- \[(.+)\]\(<artifacts/deliverables/[0-9a-f]{64}/[^>\n]+>\)$",
                  r"- \1 (separate file unavailable in the Space download)", text)
    internal = r"(?:sandbox_result\.json|sandbox_summary\.md|declared_inputs\.json)"
    path = rf"(?:[\w.-]+/)*{internal}"
    text = re.sub(rf"\[([^\]\n]+)\]\(<?{path}>?\)", r"\1", text)
    return re.sub(rf"(?<![\w./:-])\x60?{path}\x60?(?![\w/-]|\.\w)",
                  "an internal record (unavailable in the Space download)", text)


def deliver(result, log=journal.OFF):
    from aso_agents.recommendation_status import review_notice
    status = result.get("status")
    if status in {"interrupted", "needs_user_input"}:
        return {"status": "paused"}
    if status == "out_of_scope":
        return {"status": status}
    if status not in {"completed", "run_complete"}:
        return {"status": "failed"}
    root = Path(result.get("run_dir") or ".")
    report = root / "report.md"
    base = Path.cwd() / "runs"
    if (not root.is_absolute() or not report.resolve().is_relative_to(base) or not root.resolve().is_relative_to(base)
            or report.is_symlink() or not report.is_file() or report.stat().st_size > 500000):
        log.record("report_unavailable", exists=report.is_file(), symlink=report.is_symlink(),
                   oversized=report.is_file() and report.stat().st_size > 500000)
        return {"status": "failed"}
    text = standalone_text(report.read_text(encoding="utf8").replace(str(root) + "/", ""))
    if not text.strip():
        log.record("report_empty")
        return {"status": "failed"}
    review = result.get("recommendation_review") or {}
    notice = review.get("completion_notice") or review_notice(review, review.get("panel_count"))
    report_text = (notice + "\n\n" if notice else "") + text
    if len(report_text) > 500000:
        log.record("report_too_large")
        return {"status": "failed"}
    return {"status": "complete", "report": report_text}


def main(send, receive):
    initial = receive()
    log = journal.OFF
    if initial.get("session"):
        log = journal.Journal(Path("/pilot.jsonl"), initial["session"], initial.get("run"))
    with log.stage("controller"):
        execute(initial, send, receive, log)


def execute(initial, send, receive, log):
    os.environ.update(ASO_LLM_PROVIDER="openrouter", OPENROUTER_MODEL=initial["model"],
                      OPENROUTER_ONLY_PROVIDERS=initial["endpoint"], OPENROUTER_PROVIDER_ORDER=initial["endpoint"],
                      OPENROUTER_REASONING_EFFORT="high", MODAL_ASO_DATA_DIR="/data",
                      ASO_ANALYSIS_LAUNCHER="/app/isolate.py",
                      MODAL_ASO_SKIP_RUNTIME_INSTALL="1", MODAL_ASO_SPACE_QUESTIONS="1")
    if initial.get("no_budget"):
        os.environ.pop("ASO_EVAL_BUDGET_FILE", None)
    else:
        os.environ["ASO_EVAL_BUDGET_FILE"] = "/budget/plan.json"
    if initial.get("check"):
        log.record("checking_runtime")
        from aso_agents.analysis_process import analysis_launcher, run_program
        from aso_agents.runtime_binaries import ensure_run_runtime
        from shutil import which
        if not which("awk"):
            log.record("missing_awk")
            raise RuntimeError("The isolated worker needs awk.")
        if not analysis_launcher() or ensure_run_runtime(install=False)["status"] != "ok":
            raise RuntimeError("Missing runtime or launcher")
        log.record("checking_references")
        from aso_agents.reference_assets import inventory
        from aso_agents.model_assets import inventory as model_inventory
        if any(row["status"] != "verified" for row in inventory("human")):
            raise RuntimeError("Install and verify the human references.")
        log.record("checking_model_files")
        models = {row["name"]: row["status"] for row in model_inventory(["human"])}
        if any(models.get("SpliceTransformer " + item) != "verified" for item in ("checkpoint", "source")):
            raise RuntimeError("Install and verify the splice model.")
        log.record("checking_entrypoint")
        from run_goal_intake import main as intake
        if not callable(intake):
            raise RuntimeError("Missing MODAL-ASO entry point")
        log.record("checking_program_isolation")
        cwd = Path.cwd()
        script = cwd / "probe.py"
        script.write_text("from pathlib import Path\nimport os, socket\n"
                          "assert not Path('/budget').exists() and not Path('/data').exists()\n"
                          "assert not Path('/pilot.jsonl').exists()\n"
                          "assert 'OPENROUTER_API_KEY' not in os.environ\n"
                          "assert all(name == 'lo' for _, name in socket.if_nameindex())\n"
                          "Path('ok').write_text('isolated')\n")
        runtime = Path("/app/aso_agents/analysis_runtime.py")
        completed = run_program([sys.executable, str(runtime), str(script), str(cwd / "error.json")],
                                directory=cwd, timeout=45, stdout_path=cwd / "stdout", stderr_path=cwd / "stderr")
        if completed.returncode or (cwd / "ok").read_text() != "isolated":
            raise RuntimeError("Generated program isolation failed")
        send({"status": "checked"})
        return
    os.environ["OPENROUTER_API_KEY"] = initial["key"]
    from aso_agents.cli import _run
    from aso_agents.telemetry import provider_events

    request = initial["request"]
    path = initial.get("upload_path")
    if path:
        from aso_agents.intake.snapgene import _detect_snapgene_paths
        if not re.fullmatch(r"/work/upload-[a-f0-9]{24}\.dna", path):
            raise ValueError("Invalid staged attachment")
        request += f'\n\nAttached SnapGene file: "{path}"'
        if path not in _detect_snapgene_paths(request):
            raise ValueError("The worker could not open the attachment")
        log.record("attachment_received")

    from aso_agents.design_review import ReviewStop, isolated_review
    history = []

    def resolve(*, questions, context):
        answers = clarify.resolve(questions, context, initial["request"], send, receive)
        history.extend(item["question"] + " " + item["answer"] for item in answers)
        return answers

    def approve(review):
        send({"status": "review", "review": review})
        decision = receive()["decision"]
        if decision["action"] == "approve":
            if review["kind"] == "plan":
                line = "Design plan approved."
            elif review["first"] + len(review["rows"]) == review["total"]:
                from base64 import b64decode
                count = review["retained"] + sum(byte.bit_count() for byte in b64decode(decision["selection"]))
                log.record("candidates_approved", count=count, total=review["total"])
                line = f"Approved {count:,} of {review['total']:,} candidates for screening."
            else:
                line = "Selection saved. Preparing the next set for review."
            send({"status": "progress", "line": line})
        return decision

    revision = 0
    while True:
        result = {}
        output = "/work/runs" + (f"/revision-{revision}" if revision else "")
        prompt = request
        if revision:
            prompt += "\n\nUser clarifications and revisions in order. The latest change takes precedence.\n"
            prompt += "\n".join(history)
        try:
            with (isolated_review(approve) if initial.get("reviews") else nullcontext()) as reviewer:
                with provider_events(activity.provider_observer(log)):
                    _run(["--output-dir", output, "--", prompt], clarification_resolver=resolve,
                         result_callback=result.update, event_callback=activity.relay(log, send))
        except ReviewStop as stop:
            if stop.action != "revise" or not stop.note.strip():
                send({"status": "cancelled" if stop.action == "deny" else "failed"})
                return
            history.append("Requested change: " + stop.note)
            revision += 1
            log.record("plan_revision", count=revision)
            send({"status": "progress", "line": "Preparing a new plan with your changes."})
            continue
        except SystemExit:
            if not result:
                raise
        activity.outcome(log, result)
        delivered = deliver(result, log)
        if reviewer and delivered["status"] == "complete":
            delivered["report"] = reviewer.summary() + delivered["report"]
            if len(delivered["report"]) > 500000:
                delivered = {"status": "failed"}
        send(delivered)
        return


if __name__ == "__main__":
    # Subprocesses and terminal prompts cannot read or write the two private pipes.
    with (os.fdopen(os.dup(1), "w", encoding="utf-8") as output,
          os.fdopen(os.dup(0), "r", encoding="utf-8") as control, open(os.devnull, "r+") as sink):
        os.dup2(sink.fileno(), 0)
        os.dup2(sink.fileno(), 1)
        main(lambda value: print(json.dumps(value, ensure_ascii=False), file=output, flush=True),
             lambda: json.loads(control.readline()))
