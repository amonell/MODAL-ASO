"""Offline summaries must keep different libraries, reviewers and attempts distinct."""
import json

import pytest

from scripts.summarize_shortlist_timings import summarize


def save(root, identity, elapsed=None, *, status="completed", kind="first", reviewer=None):
    folder = root / "recommendation_review" / "timings"
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "version": 1,
        "input_sha256": identity * 64,
        "reviewer": reviewer or {"provider": "service", "model": "example", "reasoning_effort": "high"},
        "status": status,
        "attempt_type": kind,
        "attempt": 2 if kind == "continuation" else 1,
    }
    if elapsed is not None:
        record.update(wall_seconds=elapsed, stage_wall_seconds={"ranking": 4.0}, other_wall_seconds=0)
    path = folder / ("timing-" + kind + ".json")
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_report_by_input_and_exact_reviewer_keeps_repeats(tmp_path):
    first = tmp_path / "first"
    save(first, "a", 180)
    reordered = {"model": "example", "reasoning_effort": "high", "provider": "service"}
    save(tmp_path / "second", "a", 300, reviewer=reordered)
    save(tmp_path / "third", "b", 650)
    save(tmp_path / "fourth", "a", 650, reviewer={**reordered, "reasoning_effort": "low"})
    save(tmp_path / "fifth", "a", 410, reviewer={**reordered, "provider": "other"})
    save(tmp_path / "sixth", "a", 590, reviewer={**reordered, "model": "other"})
    result = summarize([first, tmp_path, first])
    assert result["groups"]["first"]["attempts"] == len(result["attempts"]) == 6
    split = result["by_input_and_reviewer"]
    assert len(split) == 5
    group, = [row for row in split if row["input_sha256"] == "a" * 64 and row["reviewer"] == reordered]
    first_group = group["groups"]["first"]
    assert first_group["attempts"] == first_group["completed"] == 2
    assert first_group["median_completed_seconds"] == 240
    assert first_group["completed_under_five_minutes"] == 1
    assert first_group["slowest_completed"]["wall_seconds"] == 300
    assert first_group["median_stage_seconds_when_used"] == {"ranking": 4.0}
    assert first_group["completed_using_stage"] == {"ranking": 2}


def test_unfinished_and_later_attempts_cannot_change_first_completion_times(tmp_path):
    save(tmp_path / "started", "a", status="running")
    save(tmp_path / "stopped", "a", 90, status="interrupted")
    save(tmp_path / "incomplete", "a", 70, status="unavailable")
    save(tmp_path / "stopped", "a", 400, kind="continuation")
    save(tmp_path / "old", "a", 200, kind="existing_receipts")
    result = summarize([tmp_path])
    one, = result["by_input_and_reviewer"]
    first = one["groups"]["first"]
    assert first["attempts"] == 3 and first["completed"] == 0
    assert first["statuses"] == {"running": 1, "unavailable": 1, "interrupted": 1}
    assert first["completed_under_five_minutes"] == 0
    assert first["median_completed_seconds"] is None and first["slowest_completed"] is None
    assert first["median_stage_seconds_when_used"] == {}
    assert one["groups"]["continuation"]["median_completed_seconds"] == 400
    assert one["groups"]["existing_receipts"]["median_completed_seconds"] == 200


@pytest.mark.parametrize("bad", [-1, True, float("nan"), float("inf"), "1", None, 10**400])
def test_invalid_completed_times_never_enter_a_speed_claim(tmp_path, bad):
    path = save(tmp_path, "a", bad)
    with pytest.raises(ValueError, match=path.name):
        summarize([tmp_path])


def test_report_rejects_missing_group_identity(tmp_path):
    path = save(tmp_path, "a", 50)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["reviewer"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=path.name):
        summarize([tmp_path])


def test_stage_counts_only_include_completed_attempts_using_that_stage(tmp_path):
    save(tmp_path / "first", "a", 40)
    save(tmp_path / "stopped", "a", 30, status="unavailable")
    path = save(tmp_path / "second", "a", 55)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["stage_wall_seconds"] = {"explanation": 10, "ranking": 20}
    path.write_text(json.dumps(data), encoding="utf-8")
    group = summarize([tmp_path])["by_input_and_reviewer"][0]["groups"]["first"]
    assert group["median_stage_seconds_when_used"] == {"ranking": 12.0, "explanation": 10}
    assert group["completed_using_stage"] == {"ranking": 2, "explanation": 1}
    data["stage_wall_seconds"]["explanation"] = 56
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=path.name):
        summarize([tmp_path])
