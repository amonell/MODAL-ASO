"""A review pause must never count as a decision or a provider fault."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json

import pytest

from agents import Runner
from aso_agents import agentic_runner, llm_provider, review_limits as limits
from aso_agents import safeguard_review, shortlist_review
from aso_agents.provider_recovery import ProviderInterruption, interruptible_turn
from test_safeguard_plan_review import case, reviewer
from test_shortlist_review import pool, selector


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_concurrent_requests_share_review_limit_and_pause_once(monkeypatch, provider):
    monkeypatch.setenv(limits.TURNS, "3")
    seen = []
    monkeypatch.setattr(llm_provider, "create_response", lambda payload, config: seen.append(config))

    def request():
        try:
            Runner._responses({}, config=provider)
        except ProviderInterruption as exc:
            return exc.reason

    with limits.review_window("Review"):
        with ThreadPoolExecutor(max_workers=6) as workers:
            replies = [workers.submit(copy_context().run, request) for _ in range(30)]
        assert [r.result() for r in replies].count("review_call_limit") == 27
        assert limits.review_usage()["model_requests"] == 3
        with limits.review_window("Nested"):
            assert request() == "review_call_limit"
    assert seen == [provider] * 3
    assert request() is None
    with limits.review_window("New review"):
        assert request() is None
    assert seen == [provider] * 5


def test_elapsed_clock_starts_at_first_new_call_and_pauses_before_next(monkeypatch):
    clock = [0]
    monkeypatch.setattr(limits, "monotonic", lambda: clock[0])
    monkeypatch.setenv(limits.SECONDS, "7")
    with limits.review_window("Review"):
        clock[0] = 80
        limits.check_wave(32)
        limits.before_model_request()
        clock[0] += 7
        with pytest.raises(ProviderInterruption, match="after 7 seconds") as paused:
            with interruptible_turn():
                try:
                    limits.before_model_request()
                except Exception:
                    pytest.fail("A generic repair must not intercept the pause")
        assert paused.value.reason == "review_time_limit"
        assert limits.review_usage()["model_requests"] == 1
    assert not limits.review_usage()


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("operator, seconds", [(None, 27.0), ("12", 12.0), ("80", 27.0)])
def test_one_stalled_read_stops_without_retries(monkeypatch, provider, operator, seconds):
    from test_deepseek_recovery import FakeClient, PAYLOAD
    import httpx

    monkeypatch.setenv(limits.IDLE, "27")
    monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "3")
    env = {"ASO_LLM_PROVIDER": provider, provider.upper() + "_API_KEY": "test"}
    if operator:
        env[provider.upper() + "_TIMEOUT_SECONDS"] = operator
    config = llm_provider.get_provider_config(env)
    seen = []
    client = FakeClient()
    client.answers = [httpx.ReadTimeout("test")]
    monkeypatch.setattr(llm_provider, "_get_client", lambda cfg: seen.append(cfg) or client)
    monkeypatch.setattr("aso_agents.anthropic_messages.send_messages",
                        lambda *args, **kwargs: client.create())
    original = llm_provider._client_cache_key(config)
    with limits.review_window("Review"):
        with pytest.raises(ProviderInterruption, match="timed out") as pause:
            Runner._responses(PAYLOAD, config)
        assert limits.review_usage()["model_requests"] == 1
        assert original != llm_provider._client_cache_key(config)
    assert pause.value.reason == "transport"
    assert original == llm_provider._client_cache_key(config)
    assert len(seen) == len(client.posts) == 1
    assert seen[0].request_timeout_seconds == seconds and seen[0].max_retries == 0


def test_waiting_past_a_deadline_releases_ticket_without_spending_a_retry(monkeypatch, tmp_path):
    from aso_agents import resource_limits as resources
    clock = [0]
    monkeypatch.setattr(limits, "monotonic", lambda: clock[0])
    monkeypatch.setenv("ASO_RESOURCE_LOCK_ROOT", str(tmp_path))
    monkeypatch.setenv(limits.SECONDS, "3")
    monkeypatch.setattr(resources, "resource_cooldown_seconds", lambda key: 10)
    monkeypatch.setattr(resources.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    assert limits.remaining_wait(99) == 99
    with limits.pipeline_window(), limits.review_window("Checking"):
        limits.before_model_request()
        assert limits.remaining_wait(99) == 3
        with pytest.raises(ProviderInterruption) as paused:
            with resources.acquire_resource("test", check_wait=limits.check_wait):
                pytest.fail("Resource should stay unavailable")
        assert paused.value.reason == "review_time_limit"
        assert limits.review_usage()["model_requests"] == 1
        assert limits.remaining_wait(99) == 0 and clock[0] == 3
        assert not list((tmp_path / "test.waiters").iterdir())


def test_request_expires_while_waiting_for_admission(monkeypatch):
    from contextlib import contextmanager
    from test_deepseek_recovery import FakeClient, PAYLOAD
    clock = [0]
    monkeypatch.setattr(limits, "monotonic", lambda: clock[0])
    monkeypatch.setenv(limits.SECONDS, "2")
    client = FakeClient()
    monkeypatch.setattr(llm_provider, "_get_client", lambda cfg: client)
    monkeypatch.setattr(llm_provider, "resource_cooldown_seconds", lambda key: 10)

    @contextmanager
    def stalled(resource, *, check_wait):
        check_wait()
        clock[0] += 3
        yield

    monkeypatch.setattr(llm_provider, "acquire_resource", stalled)
    config = llm_provider.get_provider_config({"ASO_LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "test"})
    with limits.review_window("Review"), pytest.raises(ProviderInterruption, match="after 3 seconds"):
        Runner._responses(PAYLOAD, config)
    assert not client.posts


def test_transport_retries_spend_review_allowance(monkeypatch):
    from test_deepseek_recovery import FakeClient, PAYLOAD, http_error
    monkeypatch.setenv(limits.TURNS, "1")
    monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "2")
    monkeypatch.setenv("ASO_LLM_RETRY_BASE_SECONDS", "0.001")
    client = FakeClient()
    client.answers = [http_error(503)]
    monkeypatch.setattr(llm_provider, "_get_client", lambda cfg: client)
    config = llm_provider.get_provider_config({"ASO_LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "test"})
    with limits.review_window("Review"), pytest.raises(ProviderInterruption, match="after 1 model"):
        Runner._responses(PAYLOAD, config)
    assert len(client.posts) == 1


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan", "bad"])
def test_invalid_limits_cannot_silently_disable_the_guard(monkeypatch, value):
    monkeypatch.setenv(limits.SECONDS, value)
    with pytest.raises(ValueError, match=limits.SECONDS):
        with limits.review_window("Review"):
            pytest.fail("No dispatch")


def test_guard_batches_count_cache_misses_before_parallel_dispatch(tmp_path, monkeypatch):
    items = [case(i) for i in range(1, 33)]
    calls = []

    def answer(payload, traces=None):
        limits.before_model_request()
        calls.append(len(payload["cases"]))
        return reviewer(payload, traces)

    monkeypatch.setattr(safeguard_review, "_review_batch", answer)
    monkeypatch.setenv(limits.TURNS, "1")
    with pytest.raises(ProviderInterruption, match="at least 2 more"):
        safeguard_review.review_plan({}, items, checkpoint_directory=tmp_path)
    assert calls == []
    safeguard_review.review_plan({}, items[:16], checkpoint_directory=tmp_path)
    report = safeguard_review.review_plan({}, items, checkpoint_directory=tmp_path)
    assert calls == [16, 16]
    assert report["reviewed_count"] == 32
    assert report["batches"][0]["attempts"][0]["reused"]


def test_auto_review_stops_before_excessive_paging_and_retains_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv(limits.TURNS, "1")
    monkeypatch.setattr(shortlist_review, "_model_call", lambda *a: pytest.fail("unexpected charge"))
    monkeypatch.setattr("aso_agents.shortlist_paging.needs_paging", lambda *a: True)
    rows = pool(4)
    with pytest.raises(ProviderInterruption, match="at least 4 more"):
        shortlist_review.recommend_panel(rows, {}, tmp_path, select_panel=selector(tmp_path), allow_model_calls=True)
    assert not (tmp_path / "recommendation_review.json").exists()
    timing, = (tmp_path / "recommendation_review/timings").glob("*.json")
    record = json.loads(timing.read_bytes())
    assert record["status"] == "interrupted" and record["pause_reason"] == "review_call_limit"
    assert record["model_requests"] == 0
    assert not limits.review_usage()
    state = tmp_path / "run_state.json"
    state.write_text(json.dumps({"request": "test", "status": "initialized", "phase": "initialized"}))
    pause = agentic_runner._provider_pause(state, ProviderInterruption(record["pause_reason"], "Paused."))
    assert pause["status"] == "interrupted" and pause["interruption"]["kind"] == "review_pause"


def test_preflight_count_and_actual_request_are_independent(monkeypatch):
    monkeypatch.setenv(limits.TURNS, "2")
    with limits.review_window("Review"):
        limits.check_wave(100, cached=98)
        limits.before_model_request()
        limits.before_model_request()
        with pytest.raises(ProviderInterruption):
            limits.before_model_request()
    with limits.review_window("Explicit", enabled=False):
        limits.check_wave(100)


def test_single_entry_with_too_many_pages_pauses_before_first_request(monkeypatch, tmp_path):
    from test_shortlist_page_workers import entry
    monkeypatch.setattr("aso_agents.shortlist_paging.needs_paging", lambda *a: True)
    monkeypatch.setattr(shortlist_review, "_call", lambda *a: pytest.fail("unexpected charge"))
    monkeypatch.setenv(limits.TURNS, "1")
    with limits.review_window("Source review"):
        with pytest.raises(ProviderInterruption, match="at least"):
            shortlist_review._page_large_evidence({"A": entry("A", 235_000)}, {}, tmp_path, {})
        assert limits.review_usage()["model_requests"] == 0


def test_count_all_audit_pages_before_reviewing_fields(monkeypatch, tmp_path):
    monkeypatch.setenv(limits.TURNS, "5")
    entries = [{"evidence_review": {"source_pages_reviewed": n}} for n in (2, 3)]
    with limits.review_window("Source audit"):
        with pytest.raises(ProviderInterruption, match="at least 6"):
            shortlist_review._audit_draft(["field"], lambda *_: pytest.fail("unexpected charge"),
                                           entries, {}, {}, tmp_path, {})
        assert limits.review_usage()["model_requests"] == 0


def test_parent_and_stage_check_before_spending_either_allowance(monkeypatch):
    monkeypatch.setenv(limits.RUN_TURNS, "2")
    monkeypatch.setenv(limits.TURNS, "1")
    allowance = limits.run_allowance()
    with limits.pipeline_window(allowance):
        with limits.review_window("First stage"):
            limits.before_model_request()
            with pytest.raises(ProviderInterruption) as pause:
                limits.before_model_request()
            assert pause.value.reason == "review_call_limit"
            assert allowance.calls == limits.review_usage()["model_requests"] == 1
        with limits.pipeline_window(), limits.review_window("Next stage"):
            limits.before_model_request()
            assert allowance.calls == 2
        with limits.review_window("Third stage"):
            with pytest.raises(ProviderInterruption) as pause:
                limits.check_wave(4, cached=3)
            assert pause.value.reason == "run_call_limit"
            assert limits.review_usage()["model_requests"] == 0
    assert limits.idle_timeout() is None


@pytest.mark.parametrize("key", [limits.RUN_TURNS, limits.RUN_SECONDS, limits.RUN_IDLE])
def test_invalid_pipeline_limits_rejected(key):
    with pytest.raises(ValueError, match=key):
        limits.run_allowance({key: "0"})


def test_pipeline_threads_use_stricter_nested_deadline_and_global_count(monkeypatch):
    monkeypatch.setenv(limits.RUN_TURNS, "5")
    monkeypatch.setenv(limits.RUN_IDLE, "25")
    monkeypatch.setenv(limits.IDLE, "30")
    allowance = limits.run_allowance()

    def call():
        assert limits.idle_timeout() == 25
        try:
            limits.before_model_request()
        except ProviderInterruption as exc:
            return exc.reason

    with limits.pipeline_window(allowance), limits.review_window("Child"):
        with ThreadPoolExecutor(max_workers=5) as workers:
            replies = [workers.submit(copy_context().run, call) for _ in range(40)]
        assert [r.result() for r in replies].count("run_call_limit") == 35
        assert limits.review_usage()["model_requests"] == allowance.calls == 5


def test_cli_counts_active_time_across_passes_and_excludes_user_delay(tmp_path, monkeypatch):
    import run_goal_intake as runtime
    clock = [0]
    monkeypatch.setattr(limits, "monotonic", lambda: clock[0])
    monkeypatch.setenv(limits.RUN_SECONDS, "10")
    path = tmp_path / "run_state.json"
    path.write_text(json.dumps({"request": "test", "status": "initialized", "phase": "initialized"}))
    calls, receipts = [], []

    def controller(**kwargs):
        try:
            with limits.pipeline_window(), interruptible_turn():
                limits.before_model_request()
        except ProviderInterruption as exc:
            return agentic_runner._provider_pause(path, exc)
        calls.append(clock[0])
        clock[0] += 5
        if len(calls) == 1:
            return {"status": "needs_user_input", "state_path": str(path), "pending_questions": ["Continue?"]}
        return {"status": "in_progress", "state_path": str(path)}

    def answer(questions, context):
        assert limits.idle_timeout() is None
        clock[0] += 900
        return [{"question": questions[0], "answer": "Yes"}]

    monkeypatch.setattr(agentic_runner, "run_agentic_pipeline", controller)
    with pytest.raises(SystemExit) as end:
        runtime.main(argv=["--raw-cli", "Explain a saved result"], clarification_resolver=answer,
                     result_callback=receipts.append)
    assert end.value.code == 75
    assert calls == [0, 905]
    assert receipts[0]["state_path"] == str(path)
    detail = receipts[0]["interruption"]
    assert detail["kind"] == "review_pause" and detail["reason"] == "run_time_limit"
    assert "10 seconds" in detail["message"]
    assert limits.idle_timeout() is None


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_gui_shows_effective_pipeline_and_automatic_review_timeouts(provider):
    from aso_agents.gui.config import Settings, configuration_preview
    settings = Settings(provider, "unused", timeout_seconds=80)
    view = configuration_preview(settings, {limits.RUN_IDLE: "47", limits.IDLE: "33"})
    assert view["Network timeout (seconds)"] == 47
    assert "33 seconds of network inactivity" in view["Automatic review limits"]
