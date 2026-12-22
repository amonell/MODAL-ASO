"""Exercise interruption handling without live calls or changes to gold."""
import json
import shutil

import pytest

from aso_agents.artifact_io import write_json
from evals import run, suite

REV = {"commit": "ab", "changes": []}


def test_runtime_check_precedes_batch_and_does_not_install(monkeypatch, tmp_path):
    from aso_agents import runtime_binaries

    def missing(*, install):
        assert install is False
        assert run.os.environ["MODAL_ASO_DATA_DIR"] == str(tmp_path)
        return {"status": "missing", "message": "RNAfold is missing"}

    monkeypatch.setenv("MODAL_ASO_DATA_DIR", "")
    monkeypatch.setattr(runtime_binaries, "ensure_run_runtime", missing)
    monkeypatch.setattr(run, "run_process", lambda *_: pytest.fail("must not start any workers"))
    path = tmp_path / "missing"
    with pytest.raises(SystemExit) as exit_code:
        run.main(["run", "--out", str(path), "--data-dir", str(tmp_path)])
    assert exit_code.value.code == 2
    assert not path.exists()


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "checkout", lambda: REV)
    monkeypatch.setattr(run, "configuration", lambda path: {
        "provider": "openrouter", "controller_model": "deepseek/deepseek-v4.1-flash-1017",
        "data_dir": str(tmp_path)})
    monkeypatch.setattr(run, "same_tested_code", lambda a, b: True)
    monkeypatch.setattr(run, "git", lambda *args: "ab")
    monkeypatch.setattr(run, "review_case", lambda *args: pytest.fail("must not judge an interruption"))
    return tmp_path / "batch"


def paused(directory, reason="max_output_tokens"):
    write_json(directory / "result.json", {"status": "interrupted", "interruption": {
        "kind": "provider_interruption", "reason": reason, "message": "Incomplete turn"}})
    return 75, False


def completed(directory, passed=True):
    write_json(directory / "result.json", {"status": "needs_user_input", "pending_questions": [
        "Could you upload the CSV file?" if passed else "Wrong question"]})
    return 0, False


def result(batch):
    return json.loads((batch / "report.json").read_text())


def start(batch, *more):
    return run.main(["run", "--out", str(batch), "--case", "missing_readings", *more])


def resume(batch):
    return run.main(["run", "--out", str(batch), "--resume"])


def test_resume_requires_same_automatic_search_threshold(monkeypatch, tmp_path):
    from aso_agents import review_limits, runtime_binaries

    monkeypatch.setattr(runtime_binaries, "ensure_run_runtime", lambda **kw: {"status": "ok"})
    monkeypatch.setattr(run, "checkout", lambda: REV)
    monkeypatch.setattr(run, "git", lambda *args: "ab")
    monkeypatch.setenv("ASO_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-only")
    monkeypatch.setenv("MODAL_ASO_DATA_DIR", str(tmp_path))
    monkeypatch.setenv(review_limits.TILING_ROWS, "15000")
    monkeypatch.setattr(run, "run_process", lambda cmd, directory, timeout: paused(directory))
    directory = tmp_path / "batch"
    assert start(directory) == 75
    config = run.read_object(directory / "batch.json")["config"]
    assert config["environment"][review_limits.TILING_ROWS] == "15000"
    assert "OPENROUTER_API_KEY" not in config["environment"]

    monkeypatch.delenv(review_limits.TILING_ROWS)
    monkeypatch.setattr(run, "run_process", lambda *args: pytest.fail("changed limits cannot start work"))
    with pytest.raises(SystemExit) as fail:
        resume(directory)
    assert fail.value.code == 2
    assert result(directory)["interrupted_attempts"] == 1
    assert result(directory)["trials"][0]["attempt_number"] == 1


@pytest.mark.parametrize("reason", ["max_output_tokens", "provider_rejection", "server_error"])
def test_interruptions_hold_gate_and_only_pending_slots_can_resume(monkeypatch, batch, reason):
    attempts = []

    def process(cmd, directory, timeout):
        assert timeout is None
        attempts.append(directory)
        if len(attempts) == 1:
            return paused(directory, reason)
        return completed(directory)

    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--repeats", "2") == 75
    assert result(batch)["counts"] == {"pass": 1, "interrupted": 1}
    assert result(batch)["assessed"] == 1 and not result(batch)["passed"]
    assert run.main(["grade", str(batch)]) == 75
    pending = result(batch)["trials"][0]
    assert pending["reason"] == reason
    assert any("Interrupted" in e for e in run.gate_errors(
        run.read_object(batch / "batch.json"), {"missing_readings": {}}, "ab", [pending]))
    assert run.main(["review", str(batch), "--model", "no-judge"]) == 75
    original = (attempts[0] / "capture.json").read_bytes()
    assert resume(batch) == 0
    assert len(attempts) == 3 and attempts[2].name == "attempt_02"
    assert (attempts[0] / "capture.json").read_bytes() == original
    report = result(batch)
    assert report["passed"] and report["assessed"] == report["planned"] == 2
    assert report["interrupted_attempts"] == 1
    assert report["trials"][0]["prior_attempts"][0]["reason"] == reason
    assert resume(batch) == 0 and len(attempts) == 3


@pytest.mark.parametrize("reason", ["review_call_limit", "review_time_limit", "run_call_limit", "run_time_limit",
                                    "repeated_controller_action", "automatic_tiling_size"])
def test_local_review_pause_stays_pending_and_is_distinct_from_provider(monkeypatch, batch, reason):
    def process(cmd, directory, timeout):
        write_json(directory / "result.json", {"status": "interrupted", "interruption": {
            "kind": "review_pause", "reason": reason, "message": "Review paused"}})
        return 75, False
    monkeypatch.setattr(run, "run_process", process)
    assert start(batch) == 75
    saved = result(batch)
    assert not saved["assessed"] and saved["counts"] == {"interrupted": 1}
    assert saved["trials"][0]["issues"] == ["Review paused (" + reason + ")"]


def test_explicit_timeout_is_preserved(monkeypatch, batch):
    def process(cmd, directory, timeout):
        assert timeout == 40
        return -9, True
    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--timeout", "40") == 75
    assert result(batch)["trials"][0]["reason"] == "trial_timeout"


@pytest.mark.parametrize("passed", [True, False])
def test_timeout_after_result_cannot_replace_the_returned_answer(monkeypatch, batch, passed):
    def process(cmd, directory, timeout):
        completed(directory, passed)
        return -9, True

    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--timeout", "40") == 1
    first, = batch.glob("*/repeat_*/attempt_01/result.json")
    before = first.read_bytes()
    monkeypatch.setattr(run, "run_process", lambda *_: pytest.fail("already returned"))
    assert resume(batch) == 1
    row, = result(batch)["trials"]
    assert row["status"] == "error" and row["attempt_number"] == 1
    assert "result.json" in row["issues"][0]
    assert first.read_bytes() == before
    # A missing file should not erase the original evidence of delivery.
    first.unlink()
    assert resume(batch) == 1
    assert result(batch)["trials"][0]["attempt_number"] == 1


def test_result_text_and_unrelated_exit_do_not_count_as_provider_evidence(monkeypatch, batch):
    def process(cmd, directory, timeout):
        paused(directory)
        return 1, False
    monkeypatch.setattr(run, "run_process", process)
    assert start(batch) == 1 and result(batch)["counts"] == {"error": 1}
    assert resume(batch) == 1 and result(batch)["trials"][0]["attempt_number"] == 1


def test_modified_result_cannot_be_retried(monkeypatch, batch):
    monkeypatch.setattr(run, "run_process", lambda cmd, directory, timeout: paused(directory))
    assert start(batch) == 75
    attempt = batch / result(batch)["trials"][0]["attempt"]
    paused(attempt, "other_reason")
    assert resume(batch) == 1
    assert result(batch)["counts"] == {"fail": 1}
    assert result(batch)["trials"][0]["attempt_number"] == 1


def test_completed_failure_cannot_be_replaced(monkeypatch, batch):
    monkeypatch.setattr(run, "run_process", lambda cmd, directory, timeout: completed(directory, False))
    assert start(batch) == 1 and result(batch)["counts"] == {"fail": 1}
    assert resume(batch) == 1 and result(batch)["trials"][0]["attempt_number"] == 1
    original = batch / result(batch)["trials"][0]["attempt"]
    replacement = original.with_name("attempt_02")
    shutil.copytree(original, replacement)
    completed(replacement)
    assert resume(batch) == 1
    assert "Earlier attempt was not a verified interruption" in result(batch)["trials"][0]["issues"]


@pytest.mark.parametrize("reason", ["spending_limit", "spending_plan_changed", "pricing_mismatch", "provider_rejection"])
def test_confirmed_account_or_plan_stop_defers_unstarted_cases(monkeypatch, batch, reason):
    dispatched = []

    def process(cmd, directory, timeout):
        dispatched.append(directory)
        if len(dispatched) == 1:
            detail = {"kind": "provider_interruption", "reason": reason, "message": "No answer"}
            if reason == "provider_rejection":
                detail["pause_batch"] = True
            write_json(directory / "result.json", {"status": "interrupted", "interruption": detail})
            return 75, False
        return completed(directory)

    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--repeats", "3") == 75
    assert len(dispatched) == 1
    first = (dispatched[0] / "capture.json").read_bytes()
    saved = result(batch)
    assert saved["planned"] == 3 and saved["assessed"] == 0
    assert saved["interrupted_attempts"] == 1 and saved["counts"] == {"interrupted": 1, "deferred": 2}
    assert all(x["attempt"] is None for x in saved["trials"][1:])
    assert run.main(["grade", str(batch)]) == 75
    assert run.main(["review", str(batch), "--model", "no-judge"]) == 75
    assert resume(batch) == 0
    assert len(dispatched) == 4
    assert [x.name for x in dispatched] == ["attempt_01", "attempt_02", "attempt_01", "attempt_01"]
    assert (dispatched[0] / "capture.json").read_bytes() == first
    assert result(batch)["counts"] == {"pass": 3}
    assert result(batch)["interrupted_attempts"] == 1


def test_unverified_stop_marker_does_not_hide_missing_work(monkeypatch, batch):
    def process(cmd, directory, timeout):
        return paused(directory, "spending_limit")

    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--repeats", "2") == 75
    first = batch / "missing_readings/repeat_01/attempt_01"
    paused(first, "server_error")
    assert run.main(["grade", str(batch)]) == 1
    # Grade inspects the current evidence without overwriting the run receipt.
    report = run.evaluate(batch, run.read_object(batch / "batch.json"), *suite.load_suite())
    assert report["counts"] == {"fail": 1, "missing": 1}
    assert "Unverified provider interruption receipt" in report["trials"][0]["issues"]
    assert result(batch)["counts"] == {"interrupted": 1, "deferred": 1}


def test_repeated_account_pause_keeps_assessed_slots_and_attempts(monkeypatch, batch):
    dispatched = []

    def process(cmd, directory, timeout):
        dispatched.append(directory)
        if len(dispatched) in {2, 3}:
            return paused(directory, "spending_limit")
        return completed(directory)

    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--repeats", "3") == 75
    previous = {d: (d / "capture.json").read_bytes() for d in dispatched}
    assert resume(batch) == 75
    assert result(batch)["counts"] == {"interrupted": 1, "deferred": 1, "pass": 1}
    assert result(batch)["interrupted_attempts"] == 2
    assert resume(batch) == 0
    assert [x["attempt_number"] for x in result(batch)["trials"]] == [1, 3, 1]
    assert result(batch)["interrupted_attempts"] == 2
    assert result(batch)["counts"] == {"pass": 3}
    assert len(dispatched) == 5
    assert all((d / "capture.json").read_bytes() == receipt for d, receipt in previous.items())


@pytest.mark.parametrize('passed', [True, False])
def test_resume_cannot_replay_a_returned_result_missing_its_capture(monkeypatch, batch, passed, capsys):
    monkeypatch.setattr(run, "run_process", lambda cmd, directory, timeout: completed(directory, passed))
    assert start(batch) == (0 if passed else 1)
    attempt = batch / result(batch)["trials"][0]["attempt"]
    (attempt / "capture.json").unlink()
    original = (attempt / "result.json").read_bytes()
    monkeypatch.setattr(run, "run_process", lambda *_: pytest.fail("must not resubmit a returned result"))
    with pytest.raises(SystemExit) as error:
        resume(batch)
    assert error.value.code == 2
    assert "result.json but no capture.json" in capsys.readouterr().err
    assert (attempt / "result.json").read_bytes() == original
    assert not (attempt.parent / "attempt_02").exists()


def test_uncaptured_result_cannot_disappear_from_attempt_history(monkeypatch, batch):
    monkeypatch.setattr(run, "run_process", lambda cmd, directory, timeout: completed(directory, False))
    assert start(batch) == 1
    first = batch / result(batch)["trials"][0]["attempt"]
    replacement = first.with_name("attempt_02")
    shutil.copytree(first, replacement)
    completed(replacement)
    (first / "capture.json").unlink()
    assert resume(batch) == 1
    assert "Earlier attempt was not a verified interruption" in result(batch)["trials"][0]["issues"]


def test_resume_does_not_duplicate_a_live_worker(monkeypatch, batch, capsys):
    import fcntl

    def stopped(cmd, directory, timeout):
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "run_process", stopped)
    with pytest.raises(KeyboardInterrupt):
        start(batch)
    attempt, = batch.glob("*/repeat_*/attempt_01")
    with (attempt / "console.log").open("w") as stdout:
        fcntl.flock(stdout, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(run, "run_process", lambda *_: pytest.fail("must not start a second worker"))
        with pytest.raises(SystemExit) as error:
            resume(batch)
        assert error.value.code == 2
        assert "worker is still running" in capsys.readouterr().err
        assert not (attempt.parent / "attempt_02").exists()
    monkeypatch.setattr(run, "run_process", lambda cmd, directory, timeout: completed(directory))
    assert resume(batch) == 0
    assert result(batch)["trials"][0]["attempt_number"] == 2


def test_worker_holds_its_own_log_lock(tmp_path):
    import sys

    (tmp_path / "work").mkdir()
    probe = '''
import fcntl
try:
    with open("../console.log", "rb") as log:
        fcntl.flock(log.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit(0)
raise SystemExit(1)
'''
    assert run.run_process([sys.executable, "-c", probe], tmp_path, 20) == (0, False)


@pytest.mark.parametrize("cause", ["timeout", "cancel"])
def test_stopping_worker_cleans_up_helpers_in_separate_sessions(tmp_path, monkeypatch, cause):
    """Synchronize at the point where a tool and its grandchild both exist."""
    import fcntl
    import subprocess
    import sys
    import time

    work = tmp_path / "work"
    work.mkdir()
    marker = work / "ready"
    child = """
import fcntl, pathlib, time
with open("held", "wb") as fp:
    fcntl.flock(fp, fcntl.LOCK_EX)
    pathlib.Path("ready").touch()
    time.sleep(12)
"""
    parent = f"""
import subprocess, sys
subprocess.run([sys.executable, "-c", {child!r}], start_new_session=True)
"""
    worker = f"""
import subprocess, sys
subprocess.run([sys.executable, "-c", {parent!r}], start_new_session=True)
"""
    real_wait = subprocess.Popen.wait

    def wait(proc, timeout=None):
        if timeout != 41:
            return real_wait(proc, timeout)
        deadline = time.monotonic() + 8
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()
        if cause == "cancel":
            raise KeyboardInterrupt
        raise subprocess.TimeoutExpired(proc.args, timeout)

    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as sibling:
        try:
            monkeypatch.setattr(subprocess.Popen, "wait", wait)
            command = [sys.executable, "-c", worker]
            if cause == "timeout":
                assert run.run_process(command, tmp_path, 41) == (-9, True)
            else:
                with pytest.raises(KeyboardInterrupt):
                    run.run_process(command, tmp_path, 41)
            deadline = time.monotonic() + 3
            with (work / "held").open("rb") as fp:
                while True:
                    try:
                        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        assert time.monotonic() < deadline, "helper still holds a lock"
                        time.sleep(0.02)
            assert sibling.poll() is None
        finally:
            sibling.kill()


def test_termination_finishes_one_capture_and_starts_no_more_workers(tmp_path):
    import signal
    import subprocess
    import sys
    from pathlib import Path

    # Send the signal only inside a dedicated offline test process.
    child = '''
import os, signal, sys
from evals import run
from aso_agents.artifact_io import write_json

run.checkout = lambda: {"commit": "ab", "changes": []}
run.configuration = lambda path: {"provider": "fixture", "controller_model": "fixture", "data_dir": sys.argv[1]}
def process(command, directory, timeout):
    os.kill(os.getpid(), signal.SIGTERM)
    write_json(directory / "result.json", {"status": "needs_user_input", "pending_questions": ["Upload CSV?"]})
    return 0, False

run.run_process = process
sys.exit(run.main(["run", "--out", sys.argv[2], "--case", "missing_readings", "--repeats", "2"]))
'''
    folder = tmp_path / "attempts"
    result = subprocess.run([sys.executable, "-c", child, str(tmp_path), str(folder)],
                            cwd=Path(run.__file__).resolve().parents[1], timeout=30, capture_output=True)
    assert result.returncode == 128 + signal.SIGTERM
    first, = folder.glob("*/repeat_*/attempt_*")
    assert first.parent.name == "repeat_01"
    receipt = json.loads((first / "capture.json").read_bytes())
    assert receipt["exit_code"] == 0 and receipt["timed_out"] is False
    assert (first / "result.json").is_file()
    assert "finished_at" not in json.loads((folder / "batch.json").read_bytes())
    partial = json.loads((folder / "report.json").read_bytes())
    assert partial["counts"] == {"pass": 1, "missing": 1}
    assert partial["planned"] == 2 and partial["assessed"] == 1
    assert not partial["passed"] and partial["trials"][1]["attempt"] is None
    assert b"Next pending request is missing_readings repeat 2" in result.stdout
    original = (first / "capture.json").read_bytes()
    followup = child.replace('os.kill(os.getpid(), signal.SIGTERM)',
                             'assert directory.parent.name == "repeat_02"')
    followup = followup.replace('"--case", "missing_readings", "--repeats", "2"', '"--resume"')
    subprocess.run([sys.executable, "-c", followup, str(tmp_path), str(folder)],
                   cwd=Path(run.__file__).resolve().parents[1], timeout=30, check=True)
    assert json.loads((folder / "report.json").read_bytes())["counts"] == {"pass": 2}
    assert (first / "capture.json").read_bytes() == original


def test_resume_checks_unresolved_workers_before_retrying_earlier_slots(monkeypatch, batch):
    original = []

    def process(cmd, directory, timeout):
        original.append(directory)
        if len(original) == 1:
            return paused(directory)
        return completed(directory)

    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--repeats", "2") == 75
    orphan = original[1] / "capture.json"
    content = orphan.read_bytes()
    orphan.unlink()
    monkeypatch.setattr(run, "run_process", lambda *_: pytest.fail("must inspect every pending worker first"))
    with pytest.raises(SystemExit) as error:
        resume(batch)
    assert error.value.code == 2
    assert not (original[0].parent / "attempt_02").exists()
    orphan.write_bytes(content)
    resumed = []

    def answer(cmd, directory, timeout):
        resumed.append(directory)
        return completed(directory)

    monkeypatch.setattr(run, "run_process", answer)
    assert resume(batch) == 0
    assert resumed == [original[0].parent / "attempt_02"]
    assert result(batch)["interrupted_attempts"] == 1
