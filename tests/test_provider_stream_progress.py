"""A network heartbeat can hide a stalled generation from an SDK read timeout."""
import json
import sqlite3
from dataclasses import replace

import httpx
import pytest

from aso_agents import llm_provider as provider, review_limits as limits
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.telemetry import evaluation_trace
from test_deepseek_recovery import CATALOG, DONE
from test_provider_interruption_parity import PAYLOAD, message, message_events
from test_structured_stream import completed, events, payload


class Stream(httpx.SyncByteStream):
    def __init__(self, clock, packets):
        self.clock = clock
        self.packets = packets
        self.closed = False
        self.used = 0

    def __iter__(self):
        for packet in self.packets:
            self.used += 1
            self.clock[0] += 1
            yield packet

    def close(self):
        self.closed = True


@pytest.fixture
def clock(monkeypatch):
    current = [0.0]
    monkeypatch.setattr(limits, "monotonic", lambda: current[0])
    monkeypatch.setenv(limits.IDLE, "3")
    monkeypatch.setenv("ASO_LLM_TRANSPORT_RETRIES", "2")
    provider.reset_provider_runtime_for_tests()
    yield current
    provider.reset_provider_runtime_for_tests()


def setup_stream(monkeypatch, clock, name, chunks, *, events=False):
    posts = []
    stream = Stream(clock, chunks)

    def answer(self, request):
        if request.method == "GET":
            if name == "anthropic":
                return httpx.Response(404, json={"error": {"type": "not_found_error", "message": "No catalog"}})
            return httpx.Response(200, json=CATALOG)
        posts.append(request.url.path)
        return httpx.Response(200, headers={"content-type": "text/event-stream" if events else "application/json"},
                              stream=stream)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
    config = provider.get_provider_config({"ASO_LLM_PROVIDER": name, name.upper() + "_API_KEY": "test-only"})
    return config, posts, stream


def body(name):
    data = message(content=[{"type": "text", "text": "OK"}]) if name == "anthropic" else DONE
    return json.dumps(data).encode()


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_delayed_json_after_keepalives_is_pending_and_never_retried(monkeypatch, clock, name):
    config, posts, stream = setup_stream(monkeypatch, clock, name, [b" ", b"\r\n", b" ", b" ", body(name)])
    with limits.review_window("progress"), pytest.raises(ProviderInterruption) as stopped:
        limits.before_model_request()
        provider.create_response(PAYLOAD, config)
    assert stopped.value.reason == "transport"
    assert len(posts) == 1 and stream.closed and stream.used <= 4


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_partial_payload_does_not_outlive_active_allowance(monkeypatch, clock, name):
    raw = body(name)
    cfg, posts, stream = setup_stream(monkeypatch, clock, name, [raw[:1], raw[1:2], raw[2:3], raw[3:4], raw[4:]])
    with limits.pipeline_window(limits.run_allowance({limits.RUN_SECONDS: "6"})), limits.review_window("progress"):
        limits.before_model_request()
        clock[0] += 3
        with pytest.raises(ProviderInterruption) as stopped:
            provider.create_response(PAYLOAD, cfg)
    assert stopped.value.reason == "run_time_limit"
    assert len(posts) == 1 and stream.closed and stream.used <= 4


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_slow_progressing_payload_completes(monkeypatch, clock, name):
    raw = body(name)
    cfg, posts, stream = setup_stream(monkeypatch, clock, name, [b" ", raw[:1], raw[1:2], raw[2:3], raw[3:]])
    with limits.review_window("progress"):
        limits.before_model_request()
        answer = provider.create_response(PAYLOAD, cfg)
    assert len(posts) == 1 and answer["status"] == "completed" and stream.closed


@pytest.mark.parametrize("keepalive", [b": keepalive\n\n", b'event: ping\ndata: {"type":"ping"}\n\n'])
def test_stream_heartbeat_does_not_count_as_a_model_event(monkeypatch, clock, keepalive):
    cfg, posts, stream = setup_stream(monkeypatch, clock, "anthropic",
        [keepalive] * 5 + [message_events()], events=True)
    with limits.review_window("progress"), pytest.raises(ProviderInterruption) as stopped:
        limits.before_model_request()
        provider.create_response({**PAYLOAD, "max_output_tokens": 90000}, cfg)
    assert stopped.value.reason == "transport"
    assert len(posts) == 1 and stream.closed and stream.used <= 4


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_unmanaged_request_keeps_standalone_policy(monkeypatch, clock, name):
    cfg, posts, stream = setup_stream(monkeypatch, clock, name, [b"\n"] * 5 + [body(name)])
    answer = provider.create_response(PAYLOAD, replace(cfg, max_retries=0))
    assert len(posts) == 1 and answer["status"] == "completed" and stream.closed


def stream_inputs(name):
    if name == "openrouter":
        text = '{"items":[1,2]}'
        request = {**payload(), "model": "modal-default"}
        packets = [b"data: " + json.dumps(e).encode() + b"\n\n" for e in events(text, completed(text))]
        return request, packets
    return {**PAYLOAD, "max_output_tokens": 90000}, [v + b"\n\n" for v in message_events().split(b"\n\n") if v]


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_deltas_between_heartbeats_reset_activity(monkeypatch, clock, name):
    request, records = stream_inputs(name)
    # Include an SSE comment between every pair of records.
    chunks = [v for entry in records for v in (entry, b": heartbeat\n\n")]
    config, posts, stream = setup_stream(monkeypatch, clock, name, chunks, events=True)
    with limits.review_window("progress"):
        limits.before_model_request()
        answer = provider.create_response(request, config)
    assert len(posts) == 1 and stream.closed and answer["status"] == "completed"
    assert stream.used > 6


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_stream_stalls_mid_answer_keeps_charge_and_no_partial_result(monkeypatch, clock, name, tmp_path):
    request, records = stream_inputs(name)
    pulses = [b": keep", b"alive\r", b"\n\r\nevent: pi", b'ng\ndata: {"type":', b'"ping"}\n\n']
    cfg, posts, stream = setup_stream(monkeypatch, clock, name, records[:3] + pulses + records[3:], events=True)
    model = provider.prepare_responses_payload(request, cfg)[1]["resolved_model"]
    rates = {"maximum_input_tokens": 1000, "maximum_output_tokens": 2000,
             "input_per_million": 1, "output_per_million": 2}
    plan = tmp_path / "test.json"
    plan.write_text(json.dumps({"maximum_usd": 1, "rates": {name + "/" + model: rates}}))
    monkeypatch.setenv("ASO_EVAL_BUDGET_FILE", str(plan))
    with evaluation_trace({}) as trace, limits.review_window("progress"), pytest.raises(ProviderInterruption) as stopped:
        limits.before_model_request()
        provider.create_response(request, cfg)
    assert stopped.value.reason == "transport" and stream.closed and len(posts) == 1
    assert [x["status"] for x in trace.calls] == ["interrupted"]
    assert trace.calls[0]["transport_details"]["will_retry"] is False
    with sqlite3.connect(plan.with_suffix(".json.sqlite3")) as db:
        assert db.execute("SELECT settled, accounted_nusd, reserved_nusd FROM calls").fetchall() == [
            (0, 5_000_000, 5_000_000)]


def test_one_cached_client_respects_new_remaining_time(monkeypatch, clock):
    seen = []

    def dispatch(self, request):
        if request.method == "GET":
            return httpx.Response(200, json=CATALOG)
        seen.append((self, request.extensions["timeout"]["read"]))
        return httpx.Response(200, stream=Stream(clock, [body("openrouter")]))

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", dispatch)
    config = provider.get_provider_config({"ASO_LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "test-only"})
    for age in (8, 1, 8.5):
        with limits.review_window("cached", seconds=10):
            limits.before_model_request()
            clock[0] += age
            assert provider.create_response(PAYLOAD, config)["status"] == "completed"
    assert len({id(t) for t, _ in seen}) == 1
    assert [s for _, s in seen] == [2, 3, 1.5]


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_operator_idle_limit_still_wins(monkeypatch, clock, name):
    cfg, posts, stream = setup_stream(monkeypatch, clock, name, [b"\n", b" ", body(name)])
    with limits.review_window("progress"), pytest.raises(ProviderInterruption) as stopped:
        limits.before_model_request()
        provider.create_response(PAYLOAD, replace(cfg, request_timeout_seconds=1.5))
    assert stopped.value.reason == "transport"
    assert len(posts) == 1 and stream.closed and stream.used == 2


@pytest.mark.parametrize("name", ["openrouter", "anthropic"])
def test_sibling_call_limit_keeps_accepted_request(monkeypatch, clock, name):
    def packets():
        yield b" "
        with pytest.raises(ProviderInterruption, match="model requests"):
            limits.before_model_request()
        yield body(name)

    cfg, posts, stream = setup_stream(monkeypatch, clock, name, packets())
    with limits.review_window("siblings", calls=1):
        limits.before_model_request()
        answer = provider.create_response(PAYLOAD, cfg)
    assert len(posts) == 1 and stream.closed and answer["status"] == "completed"


def test_fragmented_ping_does_not_reset_progress():
    from aso_agents.provider_read import _Events

    ping = b': keepalive\r\n\r\nevent: ping\r\ndata: { "type": "ping" }\r\n\r\n'
    for step in (1, 2, 9, len(ping)):
        monitor = _Events()
        assert not any(monitor.progress(ping[i:i+step]) for i in range(0, len(ping), step))
        assert monitor.progress(b'data: {"type":"content_block_delta","text":"ping"}\n')
        assert not monitor.progress(b": " + b"a" * 4096)
        assert len(monitor.prefix) <= 512 and not monitor.progress(b"a" * 4096 + b"\n")
        assert monitor.progress(b'data: {"delta":"' + b"a" * 4096)
        assert monitor.progress(b'b" }\n')
        assert not monitor.progress(ping)
