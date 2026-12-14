"""The optional local launcher must run the actual checked-out Python runtime."""
import os
import subprocess
from pathlib import Path

import pytest

from aso_agents import analysis_process
from evals import run


def setup_launcher(tmp_path, monkeypatch, source):
    launcher = tmp_path / "operator launcher"
    launcher.write_text("#!/bin/sh\n" + source + "\n")
    launcher.chmod(0o700)
    monkeypatch.setenv("ASO_ANALYSIS_LAUNCHER", str(launcher))
    config = {"analysis_launcher_sha256": run.file_sha256(launcher)}
    monkeypatch.setattr(run, "configuration", lambda data: config)
    return config


@pytest.mark.parametrize("code", [0, 1])
def test_unusable_launcher_stops_before_calls_and_allows_retry(tmp_path, monkeypatch, code):
    setup_launcher(tmp_path, monkeypatch, "exit 1")
    batch = tmp_path / "batch"
    seen = []

    def reject(command, **options):
        seen.append(command)
        assert Path(command[1]) == run.REPO / "aso_agents" / "analysis_runtime.py"
        assert Path(command[2]).parent == options["directory"]
        return subprocess.CompletedProcess(command, code, stdout="", stderr="")

    monkeypatch.setattr(analysis_process, "run_program", reject)
    monkeypatch.setattr(run, "run_attempt", lambda *args: pytest.fail("Reached a paid worker"))
    with pytest.raises(SystemExit) as e:
        run.main(["run", "--out", str(batch)])
    assert e.value.code == 2
    assert len(seen) == 1 and not batch.exists()


def test_launcher_change_is_detected_before_execution(tmp_path, monkeypatch):
    config = setup_launcher(tmp_path, monkeypatch, "exit 1")
    config["analysis_launcher_sha256"] = "0" * 64
    monkeypatch.setattr(analysis_process, "run_program", lambda *a, **kw: pytest.fail("Launcher changed"))
    with pytest.raises(ValueError, match="launcher changed"):
        run.check_analysis_launcher(tmp_path, config)


def test_no_launcher_needs_no_local_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis_process, "run_program", lambda *a, **kw: pytest.fail("Unexpected launch"))
    run.check_analysis_launcher(tmp_path, {})
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="The test launcher uses a POSIX shell")
def test_operator_launcher_can_run_the_real_probe_and_leave_saved_trials_intact(tmp_path, monkeypatch):
    config = setup_launcher(tmp_path, monkeypatch, 'exec "$@"')
    batch = tmp_path / "operator's batch"
    batch.mkdir()
    old = batch / "saved-evidence"
    old.write_bytes(b"unchanged")
    run.check_analysis_launcher(batch, config)
    assert list(batch.iterdir()) == [old]
    assert old.read_bytes() == b"unchanged"
    monkeypatch.setattr(run, "REPO", tmp_path / "missing")
    with pytest.raises(ValueError, match="launcher check failed"):
        run.check_analysis_launcher(batch, config)
    assert list(batch.iterdir()) == [old]
