"""Offline consistency checks. These tests create no live calls or gold records."""
from collections import Counter
from copy import deepcopy
import json
import shutil

import pytest

from aso_agents.artifact_io import json_sha256, write_json
from evals import compare, run, suite
from test_agent_evals import capture


def load(path):
    return json.loads(path.read_text())


def batch(path, statuses=("pass",), case="condition_summary", provider="openrouter"):
    cases, hashes, fingerprint = suite.load_suite()
    checkout = {"commit": "ab", "changes": []}
    manifest = {
        "version": 1, "mode": "live", "suite_sha256": fingerprint, "created_at": path.name,
        "cases": [case], "repeats": len(statuses), "config": {"provider": provider, "controller_model": "test"},
        "checkout": checkout, "finished_checkout": checkout,
    }
    write_json(path / "batch.json", manifest)
    for repeat, status in enumerate(statuses, 1):
        if status == "missing":
            continue
        attempt = run.response_path(path, case, repeat) / "attempt_01"
        gold = cases[case]["gold"]
        capture(attempt, cases[case], text=gold.get("example"))
        cap = load(attempt / "capture.json")
        cap["repeat"] = repeat
        if gold["type"] == "table":
            rows = ["mean_signal,condition,n_used", "7,treated,4", "4,vehicle,3"]
            if status == "fail":
                rows[2] = "1,vehicle,3"
            if repeat % 2 == 0:
                rows = [rows[0], rows[2], rows[1]]
            suite.delivery(cases[case], attempt / "work").write_text("\n".join(rows) + "\n")
        if status == "interrupted":
            record = {"status": "interrupted", "interruption": {"kind": "provider_interruption", "reason": "transport"}}
            cap.update(exit_code=75, interruption_sha256=json_sha256(record))
            write_json(attempt / "result.json", record)
        elif status == "error":
            cap["exit_code"] = 1
        write_json(attempt / "capture.json", cap)
    report = run.evaluate(path, manifest, cases, hashes, fingerprint)
    assert report["counts"] == Counter(statuses)
    write_json(path / "report.json", report)
    return path


def test_distinguishes_matched_failures_from_unfinished_or_missing_repeats(tmp_path):
    left = batch(tmp_path / "one", ("pass", "fail", "pass", "interrupted", "error", "missing"))
    right = batch(tmp_path / "two", ("pass", "fail", "fail", "pass", "pass"), provider="anthropic")
    result = compare.compare(left, right)
    assert result["settings_changed"] == ["provider"]
    assert result["summary"] == {
        "slots": 6, "both": 1, "left_only": 1, "right_only": 0, "neither": 1,
        "unavailable": 2, "unmatched": 1, "assessed": 3, "same_output": 1,
        "panel_pairs": 0, "same_lead": 0, "same_members": 0, "same_order": 0,
    }
    assert result["pairs"][3]["left"]["excluded"] == "interrupted"
    assert result["pairs"][4]["left"]["excluded"] == "error"
    assert result["pairs"][5]["right"] is None
    assert compare.compare(right, left)["summary"]["right_only"] == 1
    assert str(tmp_path) not in json.dumps(result)


def test_one_batch_checks_distinct_repeats_and_normalizes_tables(tmp_path):
    path = batch(tmp_path / "one", ("pass", "pass", "interrupted"))
    moved = path.rename(tmp_path / "moved")
    result = compare.compare(moved)
    assert result["by_kind"]["table"] == result["summary"]
    assert [t["decision"] for t in result["pairs"]] == ["both", "unavailable", "unavailable"]
    assert result["summary"]["same_output"] == 1
    assert result["summary"]["slots"] == 3


def test_checks_original_grade_without_overwriting_it_and_verifies_inputs(tmp_path):
    a, b = batch(tmp_path / "a"), batch(tmp_path / "b")
    saved = (b / "report.json").read_bytes()
    d = b / "condition_summary/repeat_01/attempt_01"
    (d / "work/inputs/measurements.csv").write_text("replaced")
    record = compare.compare(a, b)
    assert record["summary"]["assessed"] == 0
    assert record["pairs"][0]["right"]["excluded"] == "grade_changed"
    assert (b / "report.json").read_bytes() == saved
    assert record["batches"][1]["counts"] == {"pass": 1}
    assert record["batches"][1]["rechecked_counts"] == {"fail": 1}


@pytest.mark.parametrize("field", ["checkout", "repeat"])
def test_wrong_capture_is_never_a_negative_scientific_result(tmp_path, field):
    a, b = batch(tmp_path / "a"), batch(tmp_path / "b", ("fail",))
    receipt = b / "condition_summary/repeat_01/attempt_01/capture.json"
    cap = load(receipt)
    cap[field] = 17
    write_json(receipt, cap)
    assert compare.compare(a, b)["summary"]["assessed"] == 0


def test_distinct_cases_are_not_matched_by_position(tmp_path):
    a = batch(tmp_path / "a")
    b = batch(tmp_path / "b", case="psi_change")
    record = compare.compare(a, b)
    assert record["summary"]["unmatched"] == 2
    assert record["summary"]["assessed"] == 0


def test_reject_same_batch_or_duplicate_copy(tmp_path):
    a = batch(tmp_path / "a")
    with pytest.raises(ValueError, match="repeated trials"):
        compare.compare(a)
    with pytest.raises(ValueError, match="distinct"):
        compare.compare(a, shutil.copytree(a, tmp_path / "copy"))


@pytest.mark.parametrize("key", ["suite_sha256", "config", "finished_checkout", "trials", "counts", "commit"])
def test_reject_mismatched_plan_or_report(tmp_path, key):
    path = batch(tmp_path / "a", ("pass", "pass"))
    file = path / ("batch.json" if key == "finished_checkout" else "report.json")
    value = load(file)
    value[key] = [] if key == "trials" else {}
    write_json(file, value)
    with pytest.raises(ValueError):
        compare.compare(path)


def test_detects_attempt_added_after_report(tmp_path):
    path = batch(tmp_path / "a", ("interrupted", "pass"))
    repeat = path / "condition_summary/repeat_01"
    shutil.copytree(repeat / "attempt_01", repeat / "attempt_02")
    pair = compare.compare(path)["pairs"][0]
    assert pair["left"]["excluded"] == "attempt_history_changed"
    assert pair["left"]["previous"] == ["interrupted"]


def test_ranking_order_lead_and_physical_membership_are_distinct():
    case = {"id": "sample", "gold": {"type": "native"}}
    a = {"original": "pass", "output_sha256": "report", "members": ["first", "second", "third"]}
    b = deepcopy(a)
    b.update(members=["first", "third", "second"], output_sha256="different")
    result = compare.pair(case, a, b)
    assert result["same_output"] is False
    assert result["panel"] == {
        "shared": 3, "union": 3, "same_members": True, "same_order": False, "same_lead": True,
    }
    b["members"][0] = "different_chemistry"
    result = compare.pair(case, a, b)
    assert result["panel"] == {
        "shared": 2, "union": 4, "same_members": False, "same_order": False, "same_lead": False,
    }


def test_panel_reader_keeps_order_and_uses_physical_hash(tmp_path):
    write_json(tmp_path / "result.json", {"run_dir": "/prior/output/run"})
    records = [{"molecule_specification": {"physical_molecule_sha256": h}, "antisense_5to3": "identical"}
               for h in ("different_b", "different_a")]
    write_json(tmp_path / "output/run/artifacts/candidates/recommended_shortlist.json", {"records": records})
    assert compare.panel_members(tmp_path) == ["different_b", "different_a"]
    write_json(tmp_path / "result.json", {"run_dir": "/prior/output/../elsewhere"})
    with pytest.raises(ValueError):
        compare.panel_members(tmp_path)


def test_interrupted_recovery_preserves_history_without_adding_a_pair(tmp_path):
    left = batch(tmp_path / "a", ("interrupted",))
    right = batch(tmp_path / "b")
    repeat = "condition_summary/repeat_01"
    shutil.copytree(right / repeat / "attempt_01", left / repeat / "attempt_02")
    write_json(left / "report.json", run.evaluate(left, load(left / "batch.json"), *suite.load_suite()))
    report = compare.compare(left, right)
    assert report["summary"]["both"] == report["summary"]["slots"] == 1
    assert report["batches"][0]["prior_interruptions"] == 1
    assert report["pairs"][0]["left"]["previous"] == ["interrupted"]


def test_cli_checks_unmatched_repeats_and_displays_configuration_differences(tmp_path, monkeypatch, capsys):
    a = batch(tmp_path / "a", ("fail", "interrupted", "pass"))
    b = batch(tmp_path / "b", ("pass", "missing"))
    file = b / "batch.json"
    write_json(file, {**load(file), "timeout_seconds": 300})
    monkeypatch.setattr("sys.argv", ["compare.py", str(a), str(b)])
    compare.main()
    output = capsys.readouterr().out
    assert "Settings that differ: timeout_seconds" in output
    assert "unavailable 1, unmatched 1" in output and "right only 1" in output
    monkeypatch.setattr("sys.argv", ["compare.py", str(a), "--json"])
    compare.main()
    assert json.loads(capsys.readouterr().out) == compare.compare(a)


def test_completed_failure_followed_by_replacement_cannot_form_a_pair(tmp_path):
    a, b = batch(tmp_path / "a", ("fail",)), batch(tmp_path / "b")
    root = a / "condition_summary/repeat_01"
    shutil.copytree(root / "attempt_01", root / "attempt_02")
    write_json(a / "report.json", run.evaluate(a, load(a / "batch.json"), *suite.load_suite()))
    pair = compare.compare(a, b)["pairs"][0]
    assert pair["left"]["excluded"] == "earlier_completed_attempt"
    assert pair["decision"] == "unavailable"
