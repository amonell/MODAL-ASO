"""Bridge one private job to the normal MODAL-ASO CLI, inside the job namespace."""
import json
import os
from pathlib import Path
import sys


def deliver(result):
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
        return {"status": "failed"}
    text = report.read_text(encoding="utf8").replace(str(root) + "/", "")
    if not text.strip():
        return {"status": "failed"}
    review = result.get("recommendation_review") or {}
    notice = review.get("completion_notice") or review_notice(review, review.get("panel_count"))
    report_text = (notice + "\n\n" if notice else "") + text
    if len(report_text) > 500000:
        return {"status": "failed"}
    return {"status": "complete", "report": report_text}


def main(send, receive):
    initial = receive()
    os.environ.update(ASO_LLM_PROVIDER="openrouter", OPENROUTER_MODEL=initial["model"],
                      OPENROUTER_ONLY_PROVIDERS=initial["endpoint"], OPENROUTER_PROVIDER_ORDER=initial["endpoint"],
                      OPENROUTER_REASONING_EFFORT="high", MODAL_ASO_DATA_DIR="/data",
                      ASO_EVAL_BUDGET_FILE="/budget/plan.json", ASO_ANALYSIS_LAUNCHER="/app/isolate.py",
                      MODAL_ASO_SKIP_RUNTIME_INSTALL="1")
    if initial.get("check"):
        from aso_agents.analysis_process import analysis_launcher, run_program
        from aso_agents.runtime_binaries import ensure_run_runtime
        if not analysis_launcher() or ensure_run_runtime(install=False)["status"] != "ok":
            raise RuntimeError("Missing runtime or launcher")
        from aso_agents.reference_assets import inventory
        from aso_agents.model_assets import inventory as model_inventory
        if any(row["status"] != "verified" for row in inventory("human")):
            raise RuntimeError("Install and verify the human references.")
        models = {row["name"]: row["status"] for row in model_inventory(["human"])}
        if any(models.get("SpliceTransformer " + item) != "verified" for item in ("checkpoint", "source")):
            raise RuntimeError("Install and verify the splice model.")
        from run_goal_intake import main as intake
        if not callable(intake):
            raise RuntimeError("Missing MODAL-ASO entry point")
        cwd = Path.cwd()
        script = cwd / "probe.py"
        script.write_text("from pathlib import Path\nimport os, socket\n"
                          "assert not Path('/budget').exists() and not Path('/data').exists()\n"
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

    def clarify(*, questions, context):
        send({"status": "question", "questions": questions})
        answers = receive()["answers"]
        return [{"question": q, "answer": a} for q, a in zip(questions, answers, strict=True)]

    result = {}
    try:
        _run(["--output-dir", "/work/runs", "--", initial["request"]], clarification_resolver=clarify,
             result_callback=result.update, event_callback=lambda event: False)
    except SystemExit:
        if not result:
            raise
    send(deliver(result))


if __name__ == "__main__":
    # Subprocesses and terminal prompts cannot read or write the two private pipes.
    with (os.fdopen(os.dup(1), "w", encoding="utf-8") as output,
          os.fdopen(os.dup(0), "r", encoding="utf-8") as control, open(os.devnull, "r+") as sink):
        os.dup2(sink.fileno(), 0)
        os.dup2(sink.fileno(), 1)
        main(lambda value: print(json.dumps(value, ensure_ascii=False), file=output, flush=True),
             lambda: json.loads(control.readline()))
