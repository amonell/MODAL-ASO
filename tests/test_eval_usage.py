import json
from pathlib import Path
import subprocess
import sys

import pytest

from evals import usage


@pytest.fixture
def batch(tmp_path):
    (tmp_path / "batch.json").write_text(
        json.dumps(
            {
                "version": 1,
                "cases": ["sample"],
                "mode": "live",
                "repeats": 2,
                "config": {"provider": "openrouter"},
                "suite_sha256": "an-earlier-revision",
            }
        )
    )
    return tmp_path


def write_attempt(batch, events, *, attempt=1, closed=True, exit_code=75):
    root = batch / "sample" / "repeat_01" / f"attempt_{attempt:02d}"
    root.mkdir(parents=True)
    if closed:
        (root / "capture.json").write_text(
            json.dumps(
                {
                    "case": "sample",
                    "repeat": 1,
                    "mode": "live",
                    "exit_code": exit_code,
                    "elapsed_seconds": 5.25,
                }
            )
        )
    if events is not None:
        (root / "provider-events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return root


def event(key, status="started", **fields):
    return dict(type="llm_call", provider="openrouter", call_id=key, status=status, **fields)


def test_interleaving_recovery_and_partial_costs(batch):
    write_attempt(
        batch,
        [
            event("a"),
            event("b"),
            event(
                "b",
                "incomplete",
                usage={"cost": 0.1, "output_tokens": 31, "reasoning_tokens": 24},
                requested_max_output_tokens=512,
                dispatched_max_output_tokens=256,
            ),
            event("a", "transport_retry", usage={"cost": None}),
            event("c"),
            event("c", "interrupted"),
        ],
    )
    write_attempt(
        batch,
        [
            event("d"),
            event(
                "d",
                "completed",
                usage={"cost": 0.2, "output_tokens": 24},
                requested_max_output_tokens=512,
                dispatched_max_output_tokens=512,
            ),
            event("e"),
            event("e", "failed", usage={"cost": 0}),
        ],
        attempt=2,
    )
    data = usage.report(batch)
    a, b = data["requests"]
    total = data["total"]
    assert data["captured_slots"] == 1 and data["slots"] == 2
    assert a["captures"] == 2 and a["elapsed_seconds"] == 10.5 and a["latest_captured"]
    assert b["attempts"] == 0 and b["elapsed_seconds"] is None and not b["latest_captured"]
    assert a["reported_cost_usd"] == total["reported_cost_usd"] == "0.3"
    assert total["priced_calls"] == 3 and total["calls"] == 5
    assert total["output_tokens"] == 55 and total["output_tokens_calls"] == 2
    assert total["reasoning_tokens"] == 24 and total["input_tokens"] is None
    assert total["known_allowances"] == 2 and total["changed_allowances"] == 1
    assert all(total[k] == 1 for k in ("completed", "incomplete", "interrupted", "transport_retry", "other"))


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_retry_causes_do_not_overwrite_terminal_calls(batch, provider, capsys):
    plan = batch / "batch.json"
    plan.write_text(json.dumps(json.loads(plan.read_text()) | {"config": {"provider": provider}}))
    states = ("transport_retry", "context_retry", "length_retry", "completed")
    events = [e | {"provider": provider} for key in states for e in (event(key), event(key, key))]
    write_attempt(batch, events)
    data = usage.report(batch)
    assert data["total"]["calls"] == 4
    assert data["total"]["other"] == 0
    assert all(data["total"][status] == 1 for status in states)
    assert data["total"]["reported_cost_usd"] is None
    usage.display(data)
    assert "Retries for transport 1, context 1, length 1" in capsys.readouterr().out


def test_open_attempt_and_closed_missing_receipt(batch):
    root = write_attempt(batch, [event("pending")], closed=False)
    log = root / "provider-events.jsonl"
    with log.open("ab") as stream:
        stream.write(b'{"type":"\xc3')
    a = usage.report(batch)["requests"][0]
    assert a["partial_lines"] == a["unreturned"] == 1
    assert not a["latest_captured"] and a["reported_cost_usd"] is None
    write_attempt(batch, None, attempt=2)
    write_attempt(batch, [], attempt=3)
    a = usage.report(batch)["requests"][0]
    assert a["latest_captured"] and a["captures"] == 2
    assert a["attempts"] == 3 and a["unreturned"] == 1
    assert a["missing_journals"] == a["empty_journals"] == 1
    assert a["reported_cost_usd"] is None


@pytest.mark.parametrize(
    "events",
    [
        [event("a", "completed")],
        [event("a"), event("a")],
        [event("a"), event("a", "completed"), event("a", "failed")],
        [event("a") | {"provider": "another"}],
        [event("a"), event("a", "completed", usage={"cost": True})],
        [event("a"), event("a", "completed", usage={"cost": -1})],
        [event("a"), event("a", "completed", usage={"cost": float("nan")})],
        [event("a"), event("a", "completed", usage={"output_tokens": 1.25})],
    ],
)
def test_malformed_or_unpaired_events(batch, events):
    write_attempt(batch, events)
    with pytest.raises(ValueError):
        usage.report(batch)


def test_closed_truncated_event_and_wrong_capture(batch):
    root = write_attempt(batch, [event("a")])
    log = root / "provider-events.jsonl"
    log.write_text('{"type":')
    with pytest.raises(ValueError):
        usage.report(batch)
    log.write_text("")
    (root / "capture.json").write_text('{"case":"sample","repeat":2,"mode":"live"}')
    with pytest.raises(ValueError):
        usage.report(batch)


@pytest.mark.parametrize(
    "patch",
    [
        {"mode": "mock"},
        {"repeats": True},
        {"version": 2},
        {"cases": ["../other"]},
        {"cases": ["sample", "sample"]},
    ],
)
def test_invalid_plans(batch, patch):
    path = batch / "batch.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | patch))
    with pytest.raises(ValueError):
        usage.report(batch)


@pytest.mark.parametrize("level", ["case", "repeat", "attempt", "file"])
def test_reject_linked_entries(batch, level):
    root = write_attempt(batch, [])
    path = {
        "case": root.parent.parent,
        "repeat": root.parent,
        "attempt": root,
        "file": root / "provider-events.jsonl",
    }[level]
    moved = batch / "other"
    path.rename(moved)
    path.symlink_to(moved)
    with pytest.raises(ValueError):
        usage.report(batch)


def test_private_fields_and_only_standard_library(batch):
    write_attempt(
        batch,
        [
            event("private-id", scope={"prompt": "private-prompt"}),
            event("private-id", "completed", usage={"cost": 0}, response_id="private-response"),
        ],
    )
    cmd = [sys.executable, "-ISB", str(Path(usage.__file__).resolve()), str(batch)]
    before = sorted(batch.rglob("*"))
    for flags in ([], ["--json"]):
        result = subprocess.run(cmd + flags, cwd=batch, capture_output=True, text=True, check=True)
        assert not result.stderr and "private" not in result.stdout
        if flags:
            assert json.loads(result.stdout) == usage.report(batch)
        else:
            assert "Reported USD 0 from 1/1 calls" in result.stdout
            assert "[uncaptured]" in result.stdout
    assert before == sorted(batch.rglob("*"))


def test_progress_separates_attempts_from_call_retries(batch, capsys):
    write_attempt(batch, [event("a"), event("a", "transport_retry")])
    root = write_attempt(batch, [event("b"), event("b", "completed"), event("c")], attempt=2, closed=False)
    with (root / "provider-events.jsonl").open("ab") as f:
        f.write(b'{"incomplete":')
    result = usage.report(batch, progress=True)
    assert result["progress"] == {
        "not_started": 1, "no_capture": 1, "zero_exit": 0,
        "exit_75": 0, "other_exit": 0, "unknown_exit": 0, "extra_attempts": 1,
    }
    assert result["total"]["transport_retry"] == 1
    row = result["requests"][0]
    assert row["latest_status"] == "no_capture" and row["latest_calls"] == 2
    assert row["latest_unreturned"] == 1
    assert result["requests"][1]["latest_status"] == "not_started"
    usage.display_progress(result)
    out = capsys.readouterr().out
    assert "sample" in out and "attempt 2" in out and "2 calls" in out
    assert "transport 1" in out and "not started 1" in out
    assert "retries across attempts" in out.splitlines()[-1]
    assert "running" not in out and "passed" not in out
    assert "progress" not in usage.report(batch)


@pytest.mark.parametrize("code,expected", [(0, "zero_exit"), (75, "exit_75"), (1, "other_exit"), (None, "unknown_exit")])
def test_progress_only_counts_latest_exit(batch, code, expected, capsys):
    write_attempt(batch, [event("old")], closed=False)
    write_attempt(batch, None, attempt=2, exit_code=code)
    data = usage.report(batch, progress=True)
    assert data["total"]["unreturned"] == 1
    assert data["progress"][expected] == data["progress"]["extra_attempts"] == 1
    assert data["progress"]["no_capture"] == 0
    assert data["requests"][0]["latest_unreturned"] == 0
    assert data["requests"][0]["latest_calls"] == 0
    usage.display_progress(data)
    assert "sample repeat 1 attempt 2" in capsys.readouterr().out


def test_progress_cli_never_prints_raw_results(batch):
    open_dir = write_attempt(batch, [event("private-token", recorded_at_utc="private-time")], closed=False)
    (open_dir / "result.json").write_text("private-contents")
    cmd = [sys.executable, "-ISB", str(Path(usage.__file__).resolve()), str(batch), "--progress"]
    before = sorted(batch.rglob("*"))
    for options in ([], ["--json"]):
        run = subprocess.run(cmd + options, cwd=batch, capture_output=True, text=True, check=True)
        assert "private" not in run.stdout and not run.stderr
        if options:
            assert json.loads(run.stdout) == usage.report(batch, progress=True)
        else:
            assert "without capture" in run.stdout
    assert before == sorted(batch.rglob("*"))


def test_progress_marks_unanswered_calls_and_last_contact_without_call_ids(batch, capsys):
    def at(key, second, status="started", **fields):
        stamp = f"2025-01-02T01:00:{second:02d}.123456+01:00"
        return event(key, status, recorded_at_utc=stamp, **fields)

    write_attempt(batch, [at("private-a", 2), at("private-b", 1), at("private-c", 4),
                          at("private-b", 5, "completed"), at("private-d", 9),
                          at("private-d", 10, "transport_retry"), at("private-e", 8)], closed=False)
    data = usage.report(batch, progress=True)
    row = data["requests"][0]
    assert row["latest_unreturned"] == 3
    assert row["oldest_pending_utc"] == "2025-01-02T00:00:02Z"
    assert row["latest_event_utc"] == "2025-01-02T00:00:10Z"
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert "oldest unanswered call" in text and "00:00:02Z" in text
    assert "last event" in text and "00:00:10Z" in text
    assert "private" not in text and "private" not in json.dumps(data)
    assert "latest_event_utc" not in usage.report(batch)["requests"][0]


@pytest.mark.parametrize("stamp", [None, "", "secret text", 1, [], {}, "2025-01-01", "2025-02-30T00:00:00Z",
                                   "2025-01-01T00:00:00", "0001-01-01T00:00:00+01:00"])
def test_progress_never_guesses_the_oldest_start_or_echoes_malformed_times(batch, stamp):
    write_attempt(batch, [event("a", recorded_at_utc=stamp),
                          event("b", recorded_at_utc="2025-01-02T00:00:12Z")], closed=False)
    data = usage.report(batch, progress=True)
    row = data["requests"][0]
    assert row["oldest_pending_utc"] is None
    assert row["latest_event_utc"] == "2025-01-02T00:00:12Z"
    assert row["latest_unreturned"] == 2
    assert "secret text" not in json.dumps(data)


def test_progress_uses_only_latest_attempt_and_keeps_incomplete_lines_private(batch, capsys):
    write_attempt(batch, [event("a", recorded_at_utc="2024-09-12T10:00:10Z")], closed=False)
    path = write_attempt(batch, [event("b", recorded_at_utc="2025-01-01T18:00:00Z"),
                                 event("b", "completed", recorded_at_utc="2025-01-01T18:00:09Z")],
                         attempt=2, closed=False)
    with (path / "provider-events.jsonl").open("a") as f:
        f.write('{"recorded_at_utc":"2025-04-12T00:00:12Z"}')
    data = usage.report(batch, progress=True)
    row, other = data["requests"]
    assert row["latest_event_utc"] == "2025-01-01T18:00:09Z"
    assert row["oldest_pending_utc"] is None
    assert other["oldest_pending_utc"] is other["latest_event_utc"] is None
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert "18:00:09Z" in text and "unanswered call" not in text
    assert "2024-" not in text and "2025-04" not in text


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("reason", ["transport", "length", "context"])
def test_progress_names_a_retry_even_when_the_request_finished_once(batch, capsys, provider, reason):
    plan = batch / "batch.json"
    info = json.loads(plan.read_text())
    info["config"]["provider"] = provider
    plan.write_text(json.dumps(info))
    events = [event("private-1"), event("private-1", reason + "_retry"),
              event("private-2"), event("private-2", "completed")]
    write_attempt(batch, [{**e, "provider": provider} for e in events], exit_code=0)
    data = usage.report(batch, progress=True)
    usage.display_progress(data)
    output = capsys.readouterr().out
    lines = [line for line in output.splitlines() if "sample repeat" in line]
    assert len(lines) == 1
    assert "sample repeat 1 attempt 1 | exit 0 | 2 calls" in lines[0]
    assert "retries across attempts" in lines[0] and f"{reason} 1" in lines[0]
    assert "Extra attempts 0" in output and "private" not in output


def test_progress_does_not_hide_unpaired_calls_in_a_closed_attempt(batch, capsys):
    write_attempt(batch, [event("private-key")], exit_code=0)
    usage.display_progress(usage.report(batch, progress=True))
    text = capsys.readouterr().out
    assert "attempt 1 | exit 0" in text and "1 without a terminal event" in text
    assert "retries across attempts" not in text and "private-key" not in text


def test_progress_keeps_a_first_attempt_without_retries_out_of_the_detail_list(batch, capsys):
    write_attempt(batch, [event("first"), event("first", "completed")], exit_code=0)
    usage.display_progress(usage.report(batch, progress=True))
    assert "sample repeat" not in capsys.readouterr().out


def write_tool_history(directory, events):
    root = directory / "output/goal_123/artifacts/controller/agentic_456"
    root.mkdir(parents=True)
    state = root / "run_state.json"
    history = [{"tool": tool, "status": status} for tool, status in events]
    state.write_text(json.dumps({"tool_history": history, "request": "private text"}))
    return state


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_progress_distinguishes_a_repeated_tool_from_a_restarted_request(batch, capsys, provider):
    plan = batch / "batch.json"
    info = json.loads(plan.read_text())
    info["config"]["provider"] = provider
    plan.write_text(json.dumps(info))
    directory = write_attempt(batch, [], exit_code=0)
    original = usage.report(batch)
    write_tool_history(directory, [
        ("private", "started"), ("private", "retryable_error"),
        ("inspect", "started"), ("inspect", "ok"),
        ("private", "started"), ("private", "ok"), ("private", "started"),
    ])
    assert usage.report(batch) == original
    data = usage.report(batch, progress=True)
    row, other = data["requests"]
    assert row["latest_tool_restarts"] == 1
    assert other["latest_tool_restarts"] is None
    assert row["attempts"] == 1 and row["transport_retry"] == 0
    usage.display_progress(data)
    out = capsys.readouterr().out
    assert "sample repeat 1 attempt 1" in out and "tool restarts after errors 1" in out
    assert "Extra attempts 0" in out and "transport 0" in out
    assert "private" not in out + json.dumps(data)


@pytest.mark.parametrize("second,expected", [
    ([("one", "started"), ("one", "ok"), ("one", "started")], 0),
    ([("one", "retryable_error"), ("other", "started")], 0),
    ([("one", "retryable_error"), ("one", "started"), ("one", "retryable_error")], 1),
    ([("one", "retryable_error"), ("one", "ok"), ("one", "started")], 0),
    ([("one", "retryable_error"), ("one", "started")] * 2, 2),
])
def test_progress_only_pairs_the_same_tool_in_the_latest_attempt(batch, second, expected):
    write_tool_history(write_attempt(batch, []), [("one", "retryable_error"), ("one", "started")])
    write_tool_history(write_attempt(batch, [], attempt=2, closed=False), second)
    assert usage.report(batch, progress=True)["requests"][0]["latest_tool_restarts"] == expected


@pytest.mark.parametrize("kind", ["missing", "ambiguous", "partial", "link", "parent-link", "invalid"])
def test_optional_tool_history_never_reads_a_link_or_guesses_a_restart(batch, kind):
    root = write_attempt(batch, [], exit_code=0)
    state = write_tool_history(root, [("one", "retryable_error"), ("one", "started")])
    if kind == "missing":
        state.unlink()
    elif kind == "ambiguous":
        (state.parent.parent / "agentic_789").mkdir()
    elif kind == "partial":
        state.write_text('{"tool_history":[')
    elif kind == "invalid":
        state.write_text('{"tool_history":[{"tool":[],"status":"started"}]}')
    else:
        path = state if kind == "link" else state.parents[3]
        saved = path.rename(batch / "other")
        path.symlink_to(saved, target_is_directory=saved.is_dir())
    assert usage.report(batch, progress=True)["requests"][0]["latest_tool_restarts"] is None


@pytest.mark.parametrize("provider,code", [("openrouter", 429), ("anthropic", 529)])
def test_progress_identifies_transport_retries_with_missing_costs(batch, capsys, provider, code):
    plan = batch / "batch.json"
    info = json.loads(plan.read_text())
    info["config"]["provider"] = provider
    plan.write_text(json.dumps(info))
    details = {"status_code": code, "headers": {"private": "private content"}}
    for attempt, charge in [(1, None), (2, 0)]:
        events = [
            event(f"private-{attempt}"),
            event(f"private-{attempt}", "transport_retry", transport_details=details, usage={"cost": charge}),
            event(f"private-{attempt}-new"),
            event(f"private-{attempt}-new", "completed", usage={"cost": 0.125}),
        ]
        write_attempt(batch, [{**e, "provider": provider} for e in events], attempt=attempt,
                      exit_code=75 if attempt == 1 else 0)
    data = usage.report(batch, progress=True)
    row = data["requests"][0]
    assert row["transport_retry"] == 2 and row["attempts"] == 2
    assert row["retry_http_statuses"] == {str(code): 2}
    assert row["unpriced_transport_retries"] == 1
    assert row["priced_calls"] == 3 and row["reported_cost_usd"] == "0.250"
    assert data["requests"][1]["retry_http_statuses"] == {}
    assert "retry_http_statuses" not in usage.report(batch)["requests"][0]
    assert "unpriced_transport_retries" not in usage.report(batch)["requests"][0]
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert f"HTTP {code} (2)" in text and "transport retries without a reported cost 1" in text
    assert "private" not in text and "private" not in json.dumps(data)
    assert "free" not in text and "quota" not in text and "capacity" not in text


@pytest.mark.parametrize("details", [None, "private", [], {"status_code": "429"}, {"status_code": True},
                                     {"status_code": 529.0}, {"status_code": 999}, {"status_code": 200}])
def test_progress_only_reports_explicit_http_error_codes_on_transport_retries(batch, capsys, details):
    events = [
        event("a"), event("a", "transport_retry", transport_details=details, usage={"cost": 0}),
        event("b"), event("b", "context_retry", transport_details={"status_code": 429}),
        event("c"), event("c", "completed", transport_details={"status_code": 529}),
    ]
    write_attempt(batch, events, exit_code=0)
    data = usage.report(batch, progress=True)
    assert data["requests"][0]["retry_http_statuses"] == {}
    assert data["requests"][0]["unpriced_transport_retries"] == 0
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert "transport 1" in text and "context 1" in text
    assert "HTTP" not in text and "without a reported cost" not in text and "private" not in text


def test_progress_keeps_all_recorded_transport_statuses_and_uncertain_costs(batch, capsys):
    events = []
    for i, code in enumerate([503, 429, 503, None]):
        events.extend([event(str(i)), event(str(i), "transport_retry", transport_details={"status_code": code})])
    write_attempt(batch, events, closed=False)
    data = usage.report(batch, progress=True)
    assert data["requests"][0]["unpriced_transport_retries"] == 4
    assert data["requests"][0]["retry_http_statuses"] == {"429": 1, "503": 2}
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert "HTTP 429 (1), HTTP 503 (2)" in text and "transport retries without a reported cost 4" in text


def store_interruption(directory, kind="provider_interruption", reason="spending_limit", status="interrupted"):
    from aso_agents.artifact_io import json_sha256
    result = dict(status=status, note="private-α", value=3.25, interruption=dict(
        kind=kind, reason=reason, message="private explanation", tool="private tool"))
    (directory / "result.json").write_text(json.dumps(result))
    path = directory / "capture.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), interruption_sha256=json_sha256(result))))


@pytest.mark.parametrize("provider,code,details", [
    ("openrouter", 429, {"provider_error": {"limit_source": "upstream_provider_shared_pool"}}),
    ("anthropic", 529, {"provider_reason": "overloaded_error"}),
])
def test_progress_reports_capacity_retry_separately_from_stop(batch, provider, code, details, capsys):
    plan = batch / "batch.json"
    config = json.loads(plan.read_text())
    config["config"]["provider"] = provider
    plan.write_text(json.dumps(config))
    attempts = [event("a"), event("a", "transport_retry", transport_details=dict(status_code=code, **details))]
    for ev in attempts:
        ev["provider"] = provider
    path = write_attempt(batch, attempts)
    store_interruption(path)
    assert "latest_pause_reason" not in usage.report(batch)["requests"][0]
    data = usage.report(batch, progress=True)
    row = data["requests"][0]
    assert row["latest_pause_reason"] == "spending_limit"
    assert row["provider_capacity_retries"] == 1
    assert row["unpriced_transport_retries"] == 1
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert "provider capacity 1" in text and "local spending limit" in text
    assert f"HTTP {code} (1)" in text
    assert "private" not in text + json.dumps(data)


@pytest.mark.parametrize("change", ["missing", "tampered", "link", "directory", "bad_json", "unknown",
                                    "wrong_kind", "not_interrupted", "timeout", "old", "success", "invalid"])
def test_progress_never_echoes_unknown_or_unverified_stop_reasons(batch, change, capsys):
    path = write_attempt(batch, [event("b"), event("b", "transport_retry", transport_details={
        "status_code": 429, "provider_error": {"limit_source": "private"}})],
        exit_code=0 if change == "success" else 75)
    store_interruption(path, kind="review_pause" if change == "wrong_kind" else "provider_interruption",
                       reason="private" if change == "unknown" else ["private"] if change == "invalid" else "spending_limit",
                       status="ok" if change == "not_interrupted" else "interrupted")
    result = path / "result.json"
    if change == "tampered":
        result.write_text(result.read_text().replace("3.25", "3.5"))
    elif change == "bad_json":
        result.write_text("{")
    elif change == "link":
        target = result.rename(path / "other")
        result.symlink_to(target)
    elif change in {"missing", "directory"}:
        result.unlink()
        if change == "directory":
            result.mkdir()
    elif change == "old":
        write_attempt(batch, None, closed=False, attempt=2)
    elif change == "timeout":
        cap = path / "capture.json"
        cap.write_text(json.dumps(dict(json.loads(cap.read_text()), timed_out=True)))
    data = usage.report(batch, progress=True)
    row = data["requests"][0]
    assert row["latest_pause_reason"] is None
    assert row["provider_capacity_retries"] == 0 and row["retry_http_statuses"] == {"429": 1}
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert "private" not in text + json.dumps(data)
    assert "local spending limit" not in text and "provider capacity" not in text


@pytest.mark.parametrize("kind,code,label", [
    ("provider_interruption", "provider_credit", "provider credit"),
    ("provider_interruption", "transport", "provider connection"),
    ("review_pause", "run_time_limit", "run time limit"),
    ("review_pause", "review_call_limit", "review call limit"),
])
def test_progress_only_shows_known_reasons_from_the_latest_receipt(batch, kind, code, label, capsys):
    store_interruption(write_attempt(batch, None))
    store_interruption(write_attempt(batch, None, attempt=2), kind, code)
    data = usage.report(batch, progress=True)
    assert data["requests"][0]["latest_pause_reason"] == code
    assert data["requests"][1]["latest_pause_reason"] is None
    usage.display_progress(data)
    out = capsys.readouterr().out
    assert label in out and "local spending limit" not in out


def write_review(directory, **data):
    path = directory / "output/goal_123/artifacts/candidates/recommendation_review/progress.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"message": "private text", **data}))
    return path


@pytest.mark.parametrize("phase,check,label", [
    ("explaining", 0, "drafting explanation"),
    ("revising", 0, "revising explanation before first check"),
    ("revising", 1, "revising explanation after check 1"),
    ("auditing", 1, "evidence check 1"),
    ("auditing", 2, "evidence check 2"),
    ("auditing", None, "checking evidence"),
])
@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_uncaptured_review_shows_the_recorded_stage_without_printing_model_text(batch, capsys, phase, check, label, provider):
    plan = batch / "batch.json"
    info = json.loads(plan.read_text())
    info["config"]["provider"] = provider
    plan.write_text(json.dumps(info))
    directory = write_attempt(batch, [event("a") | {"provider": provider}], closed=False)
    ordinary = usage.report(batch)
    counts = {} if check is None else {"evidence_check": check, "group": 2, "groups": 3}
    write_review(directory, phase=phase, **counts)
    data = usage.report(batch, progress=True)
    assert "private" not in json.dumps(data)
    assert usage.report(batch) == ordinary
    row, other = data["requests"]
    assert row["latest_review"] == {"phase": phase, **counts}
    assert "latest_review" not in other
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert label in text and ("group 2 of 3" in text) == bool(counts)
    assert "private" not in text and "Extra attempts 0" in text


@pytest.mark.parametrize("data", [
    {"phase": "completed"}, {"phase": []}, {"phase": "private"}, {"phase": "auditing", "evidence_check": 0},
    {"phase": "auditing", "evidence_check": False}, {"phase": "revising", "evidence_check": "private"},
    {"phase": "auditing", "group": 1}, {"phase": "revising", "group": 3, "groups": 1},
    {"phase": "auditing", "group": True, "groups": 3}, {"phase": "auditing", "group": 0, "groups": 1},
    {"phase": "explaining", "evidence_check": 2},
])
def test_unreadable_or_unsafe_review_data_cannot_change_the_progress_report(batch, data):
    directory = write_attempt(batch, [], closed=False)
    before = usage.report(batch, progress=True)
    path = write_review(directory, **data)
    assert usage.report(batch, progress=True) == before
    path.write_text('{"phase":"auditing"')
    assert usage.report(batch, progress=True) == before


def test_ignore_review_links_old_attempts_and_closed_requests(batch):
    old = write_attempt(batch, [], attempt=1, exit_code=75)
    write_review(old, phase="auditing", evidence_check=2)
    directory = write_attempt(batch, [], closed=False, attempt=2)
    before = usage.report(batch, progress=True)
    assert "latest_review" not in before["requests"][0]
    (directory / "output").symlink_to(old / "output", target_is_directory=True)
    assert usage.report(batch, progress=True) == before
    (directory / "output").unlink()
    path = write_review(directory, phase="revising", evidence_check=1)
    link = path.with_name("other.json")
    path.rename(link)
    path.symlink_to(link)
    assert usage.report(batch, progress=True) == before
    path.unlink()
    link.rename(path)
    (directory / "capture.json").write_bytes((old / "capture.json").read_bytes())
    assert "latest_review" not in usage.report(batch, progress=True)["requests"][0]


@pytest.mark.parametrize("provider,code,cause", [
    ("openrouter", 429, {"provider_error": {"limit_source": "upstream_provider_shared_pool"}}),
    ("anthropic", 529, {"provider_reason": "overloaded_error"}),
])
def test_progress_distinguishes_released_reservations_from_missing_bills(batch, provider, code, cause, capsys):
    plan = batch / "batch.json"
    config = json.loads(plan.read_text())
    config["config"]["provider"] = provider
    plan.write_text(json.dumps(config))
    events = []
    refusal = dict(status_code=code, reservation="capacity_refused", **cause)
    for i, (status, details, usage_record) in enumerate([
        ("transport_retry", refusal, {}),
        ("transport_retry", dict(status_code=code, **cause), {}),
        ("transport_retry", dict(refusal, reservation="private"), {}),
        ("transport_retry", dict(status_code=code, reservation="capacity_refused"), {}),
        ("transport_retry", refusal, {"cost": 0.002}),
        ("completed", refusal, {}),
        ("interrupted", refusal, {}),
    ]):
        events.extend([event(str(i)), event(str(i), status, transport_details=details, usage=usage_record)])
    for item in events:
        item["provider"] = provider
    write_attempt(batch, events)
    default = usage.report(batch)["requests"][0]
    assert "released_capacity_reservations" not in default
    data = usage.report(batch, progress=True)
    row = data["requests"][0]
    assert row["provider_capacity_retries"] == 4
    assert row["unpriced_transport_retries"] == 4
    assert row["released_capacity_reservations"] == 2
    assert row["priced_calls"] == 1 and row["reported_cost_usd"] == "0.002"
    usage.display_progress(data)
    text = capsys.readouterr().out
    assert "capacity reservations released 2" in text
    assert "private" not in text + json.dumps(data)
