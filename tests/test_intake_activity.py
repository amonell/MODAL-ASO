"""Request checks are temporary UI status. Their content stays private."""
import asyncio
from io import StringIO
from types import SimpleNamespace

import pytest

from aso_agents import pipeline_tools as pipeline
from aso_agents.runtime_warnings import warning_handler

AUDIT = "goal_contract_audit_agent"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "integer"}},
          "required": ["answer"], "additionalProperties": False}


def exercise(monkeypatch, stage, observer, replies):
    requests = []
    responses = iter(replies)

    async def run(agent, *, input, max_steps):
        requests.append((input, max_steps))
        reply = next(responses)
        if isinstance(reply, BaseException):
            raise reply
        return SimpleNamespace(final_output=reply)

    monkeypatch.setattr(pipeline.Runner, "run", run)
    with warning_handler(observer):
        result = asyncio.run(pipeline._run_schema_validated_agent_once(
            agent=object(), prompt="private request", schema=SCHEMA,
            error_prefix=stage, max_attempts=len(replies),
        ))
    return requests, result


@pytest.mark.parametrize("stage", [
    "request_workbench_agent", "request_clarification_review_agent",
    "request_execution_completeness_review_agent", "request_graph_review_agent",
    "design_goal_synthesis_agent", AUDIT, "resolved_target_consistency_agent",
    "resolved_target_consistency_verification_agent", "resolved_target_consistency_adjudication_agent",
    "clarification_request_scope_agent", "goal_unresolved_adjudication_agent",
    "goal_validation_issue_localization_agent", "goal_contract_repair_agent",
])
def test_fixed_statuses_clear_and_mark_retries_without_changing_requests(monkeypatch, stage):
    events = []
    replies = ['{"answer":"private response"}', '{"answer":4}']
    requests, result = exercise(monkeypatch, stage, events.append, replies)
    assert result == {"answer": 4}
    assert len(requests) == 2
    assert ("private request", 4) == requests[0]
    assert exercise(monkeypatch, stage, None, replies) == (requests, result)
    assert [e["type"] for e in events] == ["request_check"] * 4
    assert "private" not in repr(events)
    assert events[0]["stage"] == events[2]["stage"] == stage
    assert events[0]["retry"] is False and events[2]["retry"] is True
    assert events[1] == events[3] == {"type": "request_check", "stage": None}
    from aso_agents.runtime_warnings import request_check_label
    assert request_check_label(events[0]) and "Retrying" not in request_check_label(events[0])
    assert "Retrying" in request_check_label(events[2])
    assert request_check_label(events[1]) is None


def test_graph_checks_are_distinct_and_restore_the_default_after_errors():
    from aso_agents.runtime_warnings import graph_review_stage, request_check, request_check_label
    events = []
    with warning_handler(events.append):
        for name in ("request_graph_coverage", "request_graph_adjudication", "request_graph_evidence"):
            with pytest.raises(ValueError), graph_review_stage(name):
                with request_check("request_graph_review_agent", retry=False):
                    raise ValueError("private cause")
        with request_check("request_graph_review_agent", retry=False):
            pass
        with graph_review_stage("some private stage"), request_check("request_graph_review_agent", retry=False):
            pass
    labels = [request_check_label(event) for event in events if event["stage"]]
    assert len(labels) == len(set(labels)) == 4
    assert labels[-1] == "Checking the inputs and order of the requested tasks"
    assert "private" not in repr(events)


def test_unknown_steps_are_quiet_and_cannot_inject_messages(monkeypatch, capsys):
    events = []
    exercise(monkeypatch, "some private step", events.append, ['{"answer":4}'])
    assert events == []
    exercise(monkeypatch, AUDIT, None, ['{"answer":4}'])
    assert not capsys.readouterr().out
    from aso_agents.runtime_warnings import request_check_label
    assert request_check_label({"stage": "some private step", "message": "private"}) is None
    assert request_check_label({"stage": []}) is None


@pytest.mark.parametrize("error", [RuntimeError("private"), asyncio.CancelledError()])
def test_failed_or_cancelled_call_does_not_leave_a_stale_label(monkeypatch, error):
    events = []
    with pytest.raises(type(error)):
        exercise(monkeypatch, AUDIT, events.append, [error])
    assert events[-1] == {"type": "request_check", "stage": None}
    assert "private" not in repr(events)


def test_live_terminal_status_is_ephemeral_and_visible_when_redirected():
    import run_goal_intake as runtime
    from aso_agents.cli_progress import TerminalProgress
    now = [0.]
    output = StringIO()
    narrator = runtime._CliNarrator(stream=output, enable_spinner=False)
    narrator._progress = TerminalProgress(output, clock=lambda: now[0])
    try:
        narrator.on_runner_event({"type": "request_check", "stage": AUDIT, "message": "private"})
        assert not output.getvalue()
        now[0] += 30
        narrator._progress._tick()
        assert "Checking the plan against your request" in output.getvalue()
        narrator.on_runner_event({"type": "request_check", "stage": None})
        now[0] += 30
        narrator._progress._tick()
        assert "Checking the plan" not in output.getvalue().splitlines()[-1]
        assert "private" not in output.getvalue()
    finally:
        narrator.stop_spinner()


def test_app_only_inserts_escaped_activity_in_the_live_indicator():
    from aso_agents.gui.presentation import TYPING_HTML, request_indicator
    assert request_indicator(None) == TYPING_HTML
    body = request_indicator("Checking <record> & values")
    assert "<record>" not in body and "&lt;record&gt; &amp; values" in body
    assert 'role="status"' in body and 'aria-live="polite"' in body


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_worker_forwards_only_a_fixed_label_and_a_clear_event(monkeypatch, provider):
    import os
    import sys
    from queue import Queue
    from aso_agents.gui.config import Settings
    from aso_agents.gui.worker import run

    def controller(*, event_callback, result_callback, **kwargs):
        event_callback({"type": "request_check", "stage": AUDIT, "message": "private data"})
        event_callback({"type": "request_check", "stage": None})
        result_callback({"status": "run_complete"})

    events = Queue()
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setitem(sys.modules, "run_goal_intake", SimpleNamespace(main=controller))
    run(Settings(provider, "test-key"), "private request", events, Queue())
    history = [events.get_nowait() for _ in range(events.qsize())]
    assert [value for kind, value in history if kind == "request_check"] == [
        "Checking the plan against your request", None]
    assert "private" not in repr(history)
