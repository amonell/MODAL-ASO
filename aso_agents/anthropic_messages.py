"""Translate the runner's conversation to native Claude Messages."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json

from .structured_stream import RootArrayGuard, StreamInterrupted


class MessageResponse(dict):
    """Keep signed continuation blocks in memory, outside JSON receipts."""

    def __init__(self, public, blocks):
        super().__init__(public)
        self.replay_item = {"type": "anthropic_replay", "content": blocks}


def prepare_messages(payload, config):
    if "previous_response_id" in payload:
        raise ValueError("Claude continuation requires conversation history")
    messages = []
    system = [payload["instructions"]] if payload.get("instructions") else []
    inputs = payload.get("input")
    if isinstance(inputs, str):
        inputs = [{"role": "user", "content": inputs}]
    for item in inputs or []:
        kind, role = item.get("type"), item.get("role")
        content = item.get("content", [])
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if kind == "anthropic_replay":
            role, blocks = "assistant", content
        elif kind == "function_call":
            args = item["arguments"]
            role, blocks = "assistant", [{"type": "tool_use", "id": item["call_id"], "name": item["name"],
                                          "input": json.loads(args) if isinstance(args, str) else args}]
        elif kind == "function_call_output" or role == "tool":
            role = "user"
            result = item if kind == "function_call_output" else content[0]
            blocks = [{"type": "tool_result", "tool_use_id": result.get("call_id") or result["tool_call_id"],
                       "content": result["output"]}]
        else:
            if role not in {"system", "developer", "user", "assistant"}:
                raise ValueError(f"Unsupported Claude message item {kind!r}")
            blocks = [{"type": "text", "text": part["text"]} for part in content if part.get("text")]
            if role in {"system", "developer"}:
                system.extend(part["text"] for part in blocks)
                continue
        if blocks:
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": list(blocks)})

    request = {"model": payload["model"], "messages": messages}
    default_limit = 8192
    tools = []
    for tool in payload.get("tools") or []:
        if tool.get("type") == "function":
            tools.append({"name": tool["name"], "description": tool.get("description", ""),
                          "input_schema": tool["parameters"]})
        elif tool.get("name") == "web_search":
            tools.append(tool)
        else:
            raise ValueError(f"Unsupported Claude tool {tool.get('type')!r}")
    if tools:
        request["tools"] = tools
        choice = payload.get("tool_choice", "auto")
        if isinstance(choice, dict):
            choice = {"type": "tool", "name": choice["name"]}
        else:
            choice = {"type": "any" if choice == "required" else choice}
        if payload.get("parallel_tool_calls") is False and choice["type"] != "none":
            choice["disable_parallel_tool_use"] = True
        request["tool_choice"] = choice

    fmt = (payload.get("text") or {}).get("format") or {}
    if fmt.get("type") == "json_schema":
        from anthropic import transform_schema
        schema = fmt["schema"]
        # Large intake schemas exceed hosted grammar complexity limits. Carry
        # the canonical constraints in the prompt and validate at the caller.
        from .schema_prompt import compact_audit_input, compact_schema_for_prompt, schema_nodes
        audit = fmt.get("name") == "aso_goal_contract_audit_evidence_bound"
        if audit:
            for record in messages:
                if record["role"] == "user":
                    for part in record["content"]:
                        if part.get("type") == "text" and isinstance(part.get("text"), str):
                            part["text"] = compact_audit_input(part["text"])
        canonical = json.dumps(compact_schema_for_prompt(schema, share_choices=audit),
                               ensure_ascii=False, separators=(",", ":"))
        system.append("Return exactly one JSON value satisfying this schema. Use compact JSON without indentation.\n" + canonical)
        if len(canonical) > 7000:
            default_limit = 32768
        elif not tools and all(node.get("enum") != [] for node in schema_nodes(schema)):
            try:
                grammar = transform_schema(schema)
            except (AssertionError, ValueError):
                # Valid canonical schemas such as list-valued types can fall
                # outside the SDK grammar subset. The prompt and local validator
                # still use the full schema, as they do for large contracts.
                from jsonschema import Draft202012Validator
                Draft202012Validator.check_schema(schema)
            else:
                request["output_config"] = {"format": {"type": "json_schema", "schema": grammar}}
    elif fmt.get("type") == "json_object":
        system.append("Return exactly one JSON object without commentary or Markdown.")
    effort = (payload.get("reasoning") or {}).get("effort")
    if effort and effort != "none" and payload["model"].startswith(("claude-sonnet-5-", "claude-opus-5-")):
        request.setdefault("output_config", {})["effort"] = {"minimal": "low", "xhigh": "high"}.get(effort, effort)
    if system:
        request["system"] = "\n\n".join(system)
    limit = payload.get("max_output_tokens", payload.get("max_tokens", default_limit))
    if type(limit) is not int or limit < 1:
        raise ValueError("Claude max_output_tokens must be a positive integer")
    request["max_tokens"] = min(limit, config.max_output_tokens_cap or limit)
    return request


def normalize_message(message, *, model_output_limit=None):
    raw = message if isinstance(message, dict) else message.model_dump(exclude_none=True)
    blocks = raw["content"]
    reason = raw.get("stop_reason")
    output = []
    for block in blocks:
        if block["type"] == "text":
            text = {"type": "output_text", "text": block["text"]}
            if block.get("citations"):
                text["annotations"] = [{"type": "url_citation", "url": c["url"], "title": c.get("title")}
                                       for c in block["citations"] if c.get("url")]
            output.append({"type": "message", "role": "assistant", "content": [text]})
        elif block["type"] == "tool_use":
            output.append({"type": "function_call", "call_id": block["id"], "name": block["name"],
                           "arguments": json.dumps(block["input"])})
    usage = dict(raw.get("usage") or {})
    if "input_tokens" in usage:
        usage["input_tokens"] += (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
    data = {"id": raw["id"], "model": raw["model"], "output": output,
            "stop_reason": reason, "status": "completed", "usage": usage}
    if model_output_limit is not None:
        data["model_output_token_limit"] = model_output_limit
    if reason == "refusal":
        data.update(status="failed", output=[], error={"code": "refusal"})
    elif reason not in {"end_turn", "stop_sequence", "tool_use"}:
        data.update(status="incomplete", output=[], incomplete_details={
            "reason": "max_output_tokens" if reason == "max_tokens" else str(reason)})
    elif (reason == "tool_use") != any(item["type"] == "function_call" for item in output):
        # A server-side tool is not a request for a client action.
        data.update(status="incomplete", output=[], incomplete_details={"reason": "inconsistent_tool_use"})
    return MessageResponse(data, blocks)


@lru_cache(maxsize=64)
def _model_output_limit(client, model):
    """Resolve large output budgets once per authenticated client and model."""
    from anthropic import APIStatusError

    try:
        return client.models.retrieve(model).max_tokens
    except APIStatusError as exc:
        # Some compatible endpoints expose Messages without the Models API.
        if exc.status_code in {403, 404, 405}:
            return None
        raise


def send_messages(client, request, constraints, *, report_model_limit=False, on_dispatch_limit=None):
    catalog_cap = None
    if request["max_tokens"] > 8192:
        maximum = _model_output_limit(client, request["model"])
        if maximum and maximum <= request["max_tokens"]:
            request = {**request, "max_tokens": maximum}
            if report_model_limit:
                catalog_cap = maximum
    if on_dispatch_limit is not None:
        on_dispatch_limit(request["max_tokens"])
    if not constraints and request["max_tokens"] <= 8192:
        return normalize_message(client.messages.create(**request), model_output_limit=catalog_cap)
    # The SDK requires streaming for long requests. Close the stream promptly
    # when the same irreversible schema violation as on OpenRouter is observed.
    guard = RootArrayGuard(constraints)
    with client.messages.stream(**request) as stream:
        digest, size = sha256(), 0
        # The SDK's accumulated snapshot can contain end_turn or tool_use
        # before the server confirms message_stop. Never replay that snapshot.
        for event in stream:
            if event.type == "message_stop":
                return normalize_message(event.message, model_output_limit=catalog_cap)
            if event.type != "content_block_delta" or event.delta.type != "text_delta":
                continue
            delta = event.delta.text
            digest.update(delta.encode())
            size += len(delta)
            violation = guard.feed(delta) if constraints else None
            if violation:
                return {"status": "incomplete", "output": [],
                        "incomplete_details": {"reason": "invalid_structured_output"},
                        "structured_output_rejection": {**violation, "observed_text_characters": size,
                            "observed_text_sha256": digest.hexdigest(), "usage_available": False}}
        raise StreamInterrupted("Claude stream ended without message_stop")
