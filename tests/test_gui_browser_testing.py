"""The optional Space UI test tool keeps paid runs and Codex judgments explicit."""
import argparse
import json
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


def test_repeated_runs_never_choose_a_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("MODAL_UI_OUTPUT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ui", "run", "--cycles", "4"])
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
    monkeypatch.setattr(sys, "argv", ["ui", "drive", "--live"])
    with pytest.raises(AssertionError, match="billing"):
        cli.main()
    assert not attempts


def test_bad_explanations_and_private_tokens_are_detected():
    row = dict(field="answer0", linked=True, required=True, blank=True, label="Which entry?",
               why="There are two entries. Choose one for the comparison.")
    body = dict(questions=[row], focus="answer0")
    check_copy(body)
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
