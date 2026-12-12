"""Exercise the last query and the tool-free decision without a provider call."""
import json
from types import SimpleNamespace

import pytest

from agents import Agent, Runner, function_tool
from aso_agents import llm_provider as provider
from aso_agents import shortlist_exploration as explore


@pytest.fixture(params=["openrouter", "anthropic"])
def adapter(request, monkeypatch):
    vendor = request.param
    config = provider.get_provider_config({"ASO_LLM_PROVIDER": vendor}, require_credentials=False)
    monkeypatch.setattr(provider, "get_provider_config", lambda: config)
    posts, replies = [], []

    def respond(payload, config):
        outgoing, _ = provider.prepare_responses_payload(payload, config)
        posts.append(outgoing)
        return replies.pop(0)

    monkeypatch.setattr(Runner, "_responses", staticmethod(respond))
    return vendor, posts, replies


def selection(request):
    choice = request.get("tool_choice", "auto")
    return choice["type"] if isinstance(choice, dict) else choice


def tool_request(n):
    query = {"field_ids": [], "terms": [], "offset": n, "limit": 1, "scope_offset": 0}
    return {"type": "function_call", "call_id": f"query-{n}", "name": "survey_candidates",
            "arguments": json.dumps({"query": query})}


def output(*items):
    return {"status": "completed", "output": list(items)}


def message(text):
    return output({"type": "message", "content": [{"type": "output_text", "text": text}]})


def session(phase, included, extra, log):
    def lookup(**query):
        return {"note": "saved observation " + str(query["offset"])}

    index = SimpleNamespace(survey=lookup, filter=lookup, compare=lookup, read_evidence=lookup,
                            operations=[], compared_ids=set(), read_ids=set())
    seed = {"working_limit": 64, "outsider_ids": ["one"],
            "outsider_evidence": {"ids": ["one"] if included else []}, "needs_more_queries": extra}
    return explore._run_model(phase, seed, index, log, lambda: None, {"screening_reasoning_effort": "low"})


@pytest.mark.parametrize("phase,included,extra,n", [
    ("explore", False, False, 4), ("challenge", True, False, 1),
    ("challenge", False, False, 2), ("challenge", True, True, 2),
])
def test_final_turn_accepts_the_decision_with_every_prior_tool_result(adapter, phase, included, extra, n):
    vendor, posts, replies = adapter
    replies.extend(output(tool_request(i)) for i in range(n - 1))
    replies.extend([output(tool_request(n - 1), tool_request(n)), message('{"summary":"final"}')])
    log = []
    result, history = session(phase, included, extra, log)
    assert result == {"summary": "final"} and len(history) == len(posts) == n + 1
    assert [r["outcome"] for r in log] == ["success"] * (n + 1)
    assert [selection(p) for p in posts] == ["auto"] * n + ["none"]
    assert all(p["tools"] == posts[0]["tools"] for p in posts)
    assert all(p["model"] == posts[0]["model"] for p in posts)
    key = "messages" if vendor == "anthropic" else "input"
    content = json.dumps(posts[-1][key])
    for i in range(n + 1):
        assert content.count("saved observation " + str(i)) == 1
    assert not replies


@pytest.mark.parametrize("declined", [False, True])
def test_last_turn_still_recovers_from_prose_or_an_unserved_call(adapter, declined):
    _, posts, replies = adapter
    replies.extend([output(tool_request(0)),
                    output(tool_request(1)) if declined else message("Ready to decide."),
                    message('{"summary":"recovered"}')])
    records = []
    result, history = session("challenge", True, False, records)
    assert result == {"summary": "recovered"} and len(history) == len(posts) == 3
    assert selection(posts[1]) == "none"
    assert "tools" not in posts[2] and "saved observation 0" in json.dumps(posts[2])
    assert "query-1" not in json.dumps(posts[2]) and len(records) == 1 and not replies


def test_final_nudge_cannot_offer_another_query(adapter):
    _, posts, replies = adapter
    replies.extend([output(), message('{"summary":"from evidence"}')])
    result, _ = session("challenge", True, False, [])
    assert result["summary"] == "from evidence"
    assert [selection(p) for p in posts] == ["auto", "none"]
    assert "call the next tool" not in json.dumps(posts[-1])


def test_ordinary_agent_keeps_its_tool_settings_and_early_reply(adapter):
    _, posts, replies = adapter

    @function_tool
    def check():
        return "ok"

    replies.extend([output({"type": "function_call", "name": "check", "arguments": "{}", "call_id": "1"}),
                    message("done")])
    assert Runner._run_sync(Agent("test", "check", [check]), input="test", max_steps=1).final_output == "done"
    assert [selection(p) for p in posts] == ["auto", "auto"]
    replies.append(message('{"summary":"accepted early"}'))
    early, _ = session("explore", False, False, [])
    assert early == {"summary": "accepted early"} and len(posts) == 3 and selection(posts[2]) == "auto"


def test_no_tool_allowance_keeps_the_initial_answer_and_a_tool_free_agent_has_no_choice(adapter):
    _, posts, replies = adapter

    @function_tool
    def check():
        raise AssertionError("unexpected call")

    replies.extend([message("answered"), message("second")])
    agent = Agent("test", "check", [check], final_message_only=True)
    assert Runner._run_sync(agent, input="test", max_steps=0).final_output == "answered"
    assert selection(posts[0]) == "none"
    plain = Agent("test", "check", final_message_only=True)
    assert Runner._run_sync(plain, input="test", max_steps=0).final_output == "second"
    assert "tool_choice" not in posts[1]
