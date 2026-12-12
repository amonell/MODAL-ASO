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


def test_explicit_timeout_is_preserved(monkeypatch, batch):
    def process(cmd, directory, timeout):
        assert timeout == 40
        return -9, True
    monkeypatch.setattr(run, "run_process", process)
    assert start(batch, "--timeout", "40") == 75
    assert result(batch)["trials"][0]["reason"] == "trial_timeout"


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
