"""The terminal pilot tests are offline and use only temporary state."""
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import httpx
import pytest

from aso_agents import telemetry
from deployment.worker import activity, budget, journal, local, pilot, worker


def rows(log):
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def test_request_history_survives_restart_and_does_not_include_text(tmp_path, monkeypatch, capsys):
    log = journal.Journal.start(tmp_path, "ask_demo")
    private = ["Private-request-cdd8a", "Private-answer-dc7d0"]
    answers = iter(private)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    pilot.interactive(tmp_path, None, None, lambda job: True, log)
    output = capsys.readouterr().out
    run = rows(log)[1]["run"]
    assert run in output and "Demo complete" in output
    assert all(s not in log.path.read_text() for s in private + ["Demo complete"])
    assert log.path.stat().st_mode & 0o777 == 0o600
    assert log.path.parent.stat().st_mode & 0o777 == 0o700
    assert not (tmp_path / "budget").exists()
    other = journal.Journal.start(tmp_path, "check")
    assert other.path != log.path
    pilot.logs(log.path.parent, None, False)
    assert other.session in capsys.readouterr().out
    pilot.logs(log.path.parent, run, False)
    output = capsys.readouterr().out
    assert run in output and "clarification_requested" in output and "status=complete" in output
    assert other.session not in output


def test_provider_attempts_are_observed_without_tracing_or_request_changes(tmp_path):
    log = journal.Journal.start(tmp_path, "ask").request()
    private = "sk-or-v1-private-a43d2776"
    with telemetry.provider_events(activity.provider_observer(log)):
        assert telemetry.current_evaluation_trace() is None
        pending = telemetry.begin_llm_call({"requested_model": private})
        settings = {}
        telemetry.instrument_openrouter_request(settings, pending)
        assert pending is None and settings == {}
        telemetry.fail_llm_call(pending, status="transport_retry", error_type=private, transport_details={
            "provider_reason": "rate_limit_exceeded", "status_code": 429, "attempt": 2,
            "cooldown_seconds": 3.25, "headers": {"Authorization": private}, "body": private,
        })
        telemetry.complete_llm_call(None, {"output": [private], "usage": {"input_tokens": 10, "cost": 0.04}})
        telemetry.fail_llm_call(None, status=private, error_type=private, transport_details={"status_code": private})
    telemetry.begin_llm_call({})
    assert [row["status"] for row in rows(log)[1:]] == ["started", "transport_retry", "completed", "other"]
    assert rows(log)[2]["http"] == 429 and rows(log)[2]["wait_s"] == 3.25
    assert rows(log)[3]["input_tokens"] == 10 and rows(log)[3]["cost"] == 0.04
    assert private not in log.path.read_text()


def test_retry_waits_are_visible_without_forwarding_model_or_server_text(tmp_path):
    from aso_agents.runtime_warnings import warning_handler
    log = journal.Journal.start(tmp_path, "ask").request()
    sent = []
    with warning_handler(activity.relay(log, sent.append)):
        for status, wait in ((429, 15.48), (429, 30.07), (503, "private")):
            telemetry.fail_llm_call(None, status="transport_retry", error_type="private",
                                    transport_details={"status_code": status, "cooldown_seconds": wait})
    assert [message["line"] for message in sent] == [
        "The model service is busy. Retrying in about 16 seconds.",
        "The model service is busy. Retrying in about 31 seconds.",
        "The model service did not respond. Retrying."]
    assert "private" not in log.path.read_text()


def test_log_only_contains_known_tool_and_failure_labels(tmp_path):
    log = journal.Journal.start(tmp_path, "check").request()
    private = "PrivateHeading"
    activity.activity(log, {"type": "request_check", "stage": private})
    activity.activity(log, {"type": "request_check", "stage": "request_workbench_agent", "retry": True})
    activity.activity(log, {"type": "tool_result", "arguments": private, "tool": "read_run_state",
                            "result": {"status": "failed", "error": private}})
    activity.activity(log, {"type": "tool_call_rejected", "tool": private})
    activity.outcome(log, {"status": "interrupted", "interruption": {"tool": private,
                          "reason": "spending_limit", "message": private}})
    with pytest.raises(httpx.HTTPStatusError), log.stage("project_key"):
        response = httpx.Response(401, text=private, request=httpx.Request("GET", "https://example.org/" + private))
        response.raise_for_status()
    events = rows(log)
    assert events[1]["retry"] and events[2]["failed"] and events[2]["tool"] == "read_run_state"
    assert events[3]["tool"] == "other" and events[4]["reason"] == "spending_limit"
    assert events[-1]["http"] == 401
    assert private not in log.path.read_text()


def test_failed_step_keeps_only_known_diagnostics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = journal.Journal.start(tmp_path, "live")
    path = tmp_path / "runs/private-log"
    path.parent.mkdir()
    path.write_text("confidential\n/usr/bin/bash: line 5: awk: command not found")
    activity.activity(log, {"type": "tool_result", "tool": "tool_run_steric_tiling", "result": {
        "error": "failed", "status": "retryable_error", "attempt": 1,
        "message": "snakemake_failed_rc_1", "log_path": str(path)}})
    event = rows(log)[-1]
    assert event["cause"] == "missing_awk" and event["attempt"] == event["returncode"] == 1 and event["retryable"]
    activity.activity(log, {"type": "tool_result", "tool": "tool_parse_goal_request", "result": {
        "error": "request_workbench_invalid_output", "status": "fatal_error",
        "validation_errors": ["confidential", "confidential"]}})
    event = rows(log)[-1]
    assert event["cause"] == "request_workbench_invalid_output" and event["validation_errors"] == 2
    assert "confidential" not in log.path.read_text() and str(path) not in log.path.read_text()


def test_live_modes_refuse_missing_or_reused_project_key(tmp_path, monkeypatch):
    log = journal.Journal.start(tmp_path, "live")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.delenv("MODAL_PROJECT_OPENROUTER_KEY", raising=False)
    with pytest.raises(SystemExit, match="MODAL_PROJECT_OPENROUTER_KEY"):
        pilot.project_key(log)
    assert rows(log)[-1]["event"] == "project_key_missing"
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(pilot, "getpass", lambda prompt: "  ")
    with pytest.raises(SystemExit, match="No key entered"):
        pilot.project_key(log)
    assert rows(log)[-1]["event"] == "project_key_empty"
    monkeypatch.setenv("OPENROUTER_API_KEY", "shared-secret")
    monkeypatch.setenv("MODAL_PROJECT_OPENROUTER_KEY", "shared-secret")
    with pytest.raises(SystemExit, match="matches OPENROUTER_API_KEY"):
        pilot.project_key(log)
    assert rows(log)[-1]["event"] == "project_key_reused"
    assert "shared-secret" not in log.path.read_text()


@pytest.mark.parametrize("code,extra,expected", [
    (401, {}, "rejected"), (403, {}, "rejected"), (503, {}, "unavailable"),
    (200, {"limit": None}, "wrong_limit"), (200, {"limit_reset": "monthly"}, "reset_policy"),
    (200, {"is_management_key": True}, "key_type"),
])
def test_key_diagnostics_distinguish_provider_and_policy(tmp_path, code, extra, expected):
    log = journal.Journal.start(tmp_path, "live")

    def metadata(req):
        assert req.method == "GET" and req.url.path == "/api/v1/key"
        data = dict(is_management_key=False, limit=50, limit_reset=None, label="private-label")
        return httpx.Response(code, json={"data": {**data, **extra}})

    with httpx.Client(transport=httpx.MockTransport(metadata)) as client:
        with pytest.raises(budget.ProjectKeyError) as failure:
            worker.ready(client, "private-key", tmp_path / "plan.json", log)
    assert failure.value.reason == expected
    if code != 200:
        assert rows(log)[-2]["http"] == code
    else:
        assert rows(log)[-2]["reason"] == expected
    for value in ("private-key", "private-label"):
        assert value not in log.path.read_text() and value not in str(failure.value)


def test_live_ask_rechecks_before_dispatch_without_falling_back(tmp_path, monkeypatch):
    log = journal.Journal.start(tmp_path, "ask")
    monkeypatch.setattr("builtins.input", lambda _: "Demo only")
    monkeypatch.setattr(worker, "checked_worker", lambda *a: nullcontext(None))
    monkeypatch.setattr(worker, "ready", lambda *a: False)
    monkeypatch.setattr(worker, "launch", lambda *a, **kw: pytest.fail("Dispatched a request"))
    monkeypatch.setenv("MODAL_PROJECT_OPENROUTER_KEY", "project-secret")
    (tmp_path / "budget").mkdir()
    with pytest.raises(SystemExit):
        pilot.run(SimpleNamespace(command="ask", demo=False, data=None), tmp_path, log)
    assert rows(log)[-1]["status"] == "paused"
    assert "project-secret" not in log.path.read_text()


def test_loopback_access_and_local_errors(tmp_path):
    pytest.importorskip("starlette")
    log = journal.Journal.start(tmp_path, "live")
    token, auth, key = "a" * 64, {"X-Worker-Token": "b" * 64}, "c" * 64
    host = "http://127.0.0.1:7860"
    app = local.local_app(dict(token=auth["X-Worker-Token"], access=token, host=host), log)

    async def check():
        async with httpx.AsyncClient(base_url=host, transport=httpx.ASGITransport(app=app)) as client:
            headers = {"X-Modal-ASO": "1"}
            assert (await client.post("/api/availability", headers=headers, json={})).status_code == 403
            headers["X-Local-Access"] = token
            assert (await client.post("/api/availability", headers={**headers, "Host": "other"}, json={})).status_code == 403
            assert (await client.post("/api/worker", headers=headers, json={"ready": True})).status_code == 403
            assert (await client.post("/api/worker", headers=auth, json={"ready": True})).status_code == 200
            assert (await client.post("/api/availability", headers=headers, json={})).json() == {"status": "ready"}
            result = (await client.post("/api/submit", headers=headers, json={"request": "Private question", "key": key})).json()
            assert (await client.get("/logs/" + log.path.name)).status_code == 404
            assert result["run"] in log.path.read_text()
    asyncio.run(check())
    assert all(v not in log.path.read_text() for v in [token, key, auth["X-Worker-Token"], "Private question"])
    assert any(row.get("http") == 403 for row in rows(log))


def test_log_location_and_files_must_be_private(tmp_path):
    (tmp_path / "logs").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        journal.Journal.start(tmp_path, "demo")
    (tmp_path / "logs").unlink()
    log = journal.Journal.start(tmp_path, "demo")
    original = Path(tmp_path / "test")
    log.path.rename(original)
    log.path.symlink_to(original)
    with pytest.raises(OSError):
        log.record("should_fail")
    assert "should_fail" not in original.read_text()


def test_regular_key_from_private_file_does_not_execute_shell_or_log_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("MODAL_PROJECT_OPENROUTER_KEY", "unrelated")
    path = tmp_path / ".config/modal-aso/llm-credentials.env"
    path.parent.mkdir(parents=True)
    path.write_text(f"touch {tmp_path}/executed\nANTHROPIC_API_KEY=another\n"
                    "export OPENROUTER_API_KEY='private-value' # active\n")
    path.chmod(0o600)
    log = journal.Journal.start(tmp_path, "live")
    assert pilot.project_key(log, no_budget=True) == "private-value"
    assert not (tmp_path / "executed").exists()
    assert rows(log)[-1]["source"] == "credentials_file"
    path.chmod(0o644)
    with pytest.raises(SystemExit, match="0600"):
        pilot.project_key(log, no_budget=True)
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-value")
    assert pilot.project_key(log, no_budget=True) == "env-value"
    assert all(v not in log.path.read_text() for v in ("env-value", "private-value", "another", "unrelated"))


@pytest.mark.parametrize("mode", ["ask", "live"])
def test_uncapped_local_modes_use_normal_key_and_skip_plan(monkeypatch, tmp_path, mode):
    from contextlib import contextmanager

    log = journal.Journal.start(tmp_path, mode)
    monkeypatch.setenv("OPENROUTER_API_KEY", "existing-key")
    monkeypatch.setattr(worker, "checked_worker", lambda *a: nullcontext(None))
    monkeypatch.setattr(budget, "initialize", lambda *a: pytest.fail("Opened a spending plan"))
    monkeypatch.setattr("builtins.input", lambda _: "test")
    monkeypatch.setattr(local, "browser", lambda *a: nullcontext(("http://127.0.0.1", {})))
    calls = []

    def transport(req):
        assert req.method == "GET" and req.url.path == "/api/v1/key"
        assert req.headers["Authorization"] == "Bearer existing-key"
        calls.append(True)
        return httpx.Response(200, json={"data": {"is_management_key": False, "limit": None, "usage": 800}})

    client = httpx.Client(transport=httpx.MockTransport(transport))
    monkeypatch.setattr(httpx, "Client", lambda **kw: client)

    @contextmanager
    def launch(state, data, private, *, log):
        assert private == dict(request="test", key="existing-key", no_budget=True)
        yield None

    monkeypatch.setattr(worker, "launch", launch)
    monkeypatch.setattr(worker, "serve", lambda *a, **kw: {"status": "complete", "report": "Example"})

    def poll(client, state, data, check, auth, credentials, log, *, local, no_budget):
        assert local and no_budget and credentials == ("existing-key",)
        assert check(log) == ("http://127.0.0.1", True)

    monkeypatch.setattr(worker, "poll", poll)
    pilot.run(SimpleNamespace(command=mode, demo=False, no_budget=True, data=None, port=0), tmp_path, log)
    assert calls == [True] and not (tmp_path / "budget").exists()
    assert "existing-key" not in log.path.read_text()
