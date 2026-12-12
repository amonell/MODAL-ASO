"""Exercise interruption handling without live calls or changes to gold."""
import json
import shutil

import pytest

from aso_agents.artifact_io import write_json
from evals import run, suite

REV = {"commit": "ab", "changes": []}


@pytest.mark.parametrize("setting", ["ASO_EVAL_BUDGET_FILE", "MODAL_ASO_EXON_SOURCE_MANIFEST"])
def test_no_dispatch_if_the_checkout_cannot_honor_a_requested_guard(monkeypatch, tmp_path, setting):
    from aso_agents import llm_provider, runtime_binaries

    monkeypatch.setattr(run, "REPO", tmp_path)
    monkeypatch.setattr(llm_provider, "get_provider_config", lambda: object())
    monkeypatch.setattr(runtime_binaries, "ensure_run_runtime", lambda **kw: {"status": "ok"})
    monkeypatch.delenv("ASO_EVAL_BUDGET_FILE", raising=False)
    monkeypatch.setenv(setting, str(tmp_path / "private.json"))
    monkeypatch.setenv("MODAL_ASO_DATA_DIR", "")
    with pytest.raises(ValueError, match="No evaluation started"):
        run.configuration(tmp_path)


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
