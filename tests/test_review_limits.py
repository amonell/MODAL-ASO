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
