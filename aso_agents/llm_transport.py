"""Bounded transport retries and diagnostic metadata, without request content."""

from __future__ import annotations

from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import math
import os
import random
import re
import time
from typing import Any, Mapping


def avoid_failed_provider(
    prepared: dict[str, Any], details: Mapping[str, Any],
) -> list[str]:
    """Move a retry past an identified failed endpoint within an explicit allowlist.

    A response can report a server failure after routing succeeds. A new client
    attempt can select that endpoint again unless it is excluded. Never
    widen a caller's provider pool, override disabled fallbacks, or guess an
    endpoint when its display name does not identify one configured slug.
    """

    extra = prepared.get("extra_body")
    preferences = extra.get("provider") if isinstance(extra, dict) else None
    if not isinstance(preferences, dict) or preferences.get("allow_fallbacks") is False:
        return []
    allowed = preferences.get("only")
    if (
        not isinstance(allowed, list) or len(allowed) < 2
        or not all(isinstance(slug, str) for slug in allowed)
    ):
        return []
    router = details.get("openrouter_metadata") or {}
    endpoints = router.get("endpoints") if isinstance(router, Mapping) else None
    available = endpoints.get("available") if isinstance(endpoints, Mapping) else None
    names = [
        item.get("provider") for item in available
        if isinstance(item, Mapping) and item.get("selected") is True
    ] if isinstance(available, list) else []
    attempts = router.get("attempts") if isinstance(router, Mapping) else None
    if isinstance(attempts, list) and attempts and isinstance(attempts[-1], Mapping):
        names.append(attempts[-1].get("provider"))
    provider_error = details.get("provider_error")
    if isinstance(provider_error, Mapping):
        names.append(provider_error.get("provider_name"))
    def normalized(value: str) -> str:
        return re.sub(r"[^a-z0-9]", "", value.casefold())

    excluded: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not normalized(name):
            continue
        matches = [slug for slug in allowed if normalized(slug) == normalized(name)]
        if len(matches) == 1:
            excluded.add(matches[0])
    remaining = [slug for slug in allowed if slug not in excluded]
    if not excluded or not remaining:
        return []
    preferences["only"] = remaining
    order = preferences.get("order")
    if isinstance(order, list):
        preferences["order"] = [slug for slug in order if slug not in excluded]
        if not preferences["order"]:
            preferences.pop("order")
    return sorted(excluded)


@dataclass(frozen=True)
class TransportRetryPolicy:
    retries: int = 0
    base_seconds: float = 15.0
    max_seconds: float = 120.0
    budget_seconds: float = 900.0

    @classmethod
    def from_env(cls, *, default_retries: int = 0) -> "TransportRetryPolicy":
        policy = cls(
            retries=int(os.environ.get("ASO_LLM_TRANSPORT_RETRIES", str(default_retries))),
            base_seconds=float(os.environ.get("ASO_LLM_RETRY_BASE_SECONDS", "15")),
            max_seconds=float(os.environ.get("ASO_LLM_RETRY_MAX_SECONDS", "120")),
            budget_seconds=float(os.environ.get("ASO_LLM_RETRY_BUDGET_SECONDS", "900")),
        )
        if not 0 <= policy.retries <= 20:
            raise ValueError("transport retries must be between 0 and 20")
        if not all(math.isfinite(v) and v > 0 for v in (
            policy.base_seconds, policy.max_seconds, policy.budget_seconds
        )) or policy.base_seconds > policy.max_seconds:
            raise ValueError("transport retry delays must be finite, positive, and ordered")
        return policy

    def final_provider_pause(self, delay: float, status: int | None, reason: str | None) -> bool:
        """Let peers observe the last rate limit, even when this caller is done."""
        return delay <= self.budget_seconds and (
            status in {429, 529}
            or reason in {"rate_limit_error", "rate_limit_exceeded", "provider_overloaded", "overloaded_error"}
        )

    def delay(self, attempt: int, details: Mapping[str, Any]) -> float:
        headers = details.get("headers", {})
        hint = retry_after_seconds(headers)
        backoff = min(self.max_seconds, self.base_seconds * 2 ** min(attempt, 20))
        # Add only positive jitter: never retry earlier than the server asked.
        return max(backoff, hint or 0.0) + random.uniform(0, min(1.0, backoff / 10))


def retry_after_seconds(headers: Mapping[str, Any]) -> float | None:
    """Support delta seconds, HTTP dates, and millisecond hints, including >60s."""

    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            result = float(value) * scale
        except (TypeError, ValueError):
            if name != "retry-after":
                continue
            try:
                result = parsedate_to_datetime(str(value)).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(result) and result >= 0:
            return result
    return None


def transport_error_details(exc: Exception) -> dict[str, Any]:
    """Allowlist diagnostic fields; exclude bodies/messages that can echo prompts."""

    from aso_agents.telemetry import _safe_openrouter_metadata, _safe_value
    from aso_agents.provider_recovery import provider_diagnostics

    details: dict[str, Any] = {}
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        details["status_code"] = status
    body = getattr(exc, "body", None)
    envelope = None
    if response is not None:
        wanted = {
            "retry-after", "retry-after-ms", "x-generation-id", "x-request-id",
            "request-id", "x-should-retry", "date",
        }
        details["headers"] = {
            k.lower(): str(v) for k, v in response.headers.items()
            if k.lower() in wanted or k.lower().startswith("x-ratelimit-")
        }
        try:
            envelope = response.json()
        except Exception:
            pass
    details.update(provider_diagnostics(envelope if isinstance(envelope, Mapping) else body))
    if isinstance(envelope, Mapping):
        body = envelope.get("error", body)
        router = _safe_openrouter_metadata(envelope.get("openrouter_metadata"))
        if router:
            details["openrouter_metadata"] = router
    if isinstance(body, Mapping):
        for key in ("code", "type"):
            if isinstance(body.get(key), (str, int)):
                details["error_" + key] = body[key]
        metadata = body.get("metadata")
        if isinstance(metadata, Mapping):
            details["provider_error"] = {
                key: metadata[key] for key in (
                    "provider_name", "provider_error_code", "provider_code",
                    "limit_source", "error_type", "is_byok"
                ) if isinstance(metadata.get(key), (str, int, bool))
            }
    return _safe_value(details)


def _local_tools_only(request, claude):
    """Server tools, file parsing and plug-ins can bill separately from inference."""
    tools = request.get("tools", [])
    if not isinstance(tools, list):
        return False
    if claude:
        return all(isinstance(t, Mapping) and "input_schema" in t and "type" not in t for t in tools)
    if any(not isinstance(t, Mapping) or t.get("type") != "function" for t in tools):
        return False
    extra = request.get("extra_body", {})
    if not isinstance(extra, Mapping) or extra.keys() - {"provider", "trace", "reasoning"}:
        return False
    if (str(request.get("model")).endswith(":online") or any(
        k in request for k in ("plugins", "web_search_options", "models", "previous_response_id", "transforms")
    )):
        return False
    inputs = request.get("input")
    if isinstance(inputs, str):
        return True
    if not isinstance(inputs, list):
        return False
    for item in inputs:
        if not isinstance(item, Mapping):
            return False
        if item.get("type") == "function_call":
            continue
        content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or any(
            not isinstance(block, Mapping) or block.get("type") not in ("input_text", "output_text", "text")
            for block in content
        ):
            return False
    return True


def capacity_refusal_id(exc, config, request, details):
    """Match only an explicit HTTP refusal before generation, never a stream event."""
    from .provider_progress import capacity_rejection

    if config.max_retries != 0 or not capacity_rejection(config.name, details):
        return None
    claude = config.name == "anthropic"
    if claude:
        from anthropic import APIStatusError
        base, path = "https://api.anthropic.com", "/v1/messages"
    else:
        from openai import APIStatusError
        base, path = "https://openrouter.ai/api/v1", "/responses"
    if not isinstance(exc, APIStatusError) or config.base_url.rstrip("/") != base:
        return None
    response = exc.response
    try:
        sent = response.request
        body = response.json()
    except (ValueError, RuntimeError):
        return None
    if (response.status_code != details["status_code"] or response.history or sent.method != "POST"
            or str(sent.url) != base + path or sent.headers.get("x-stainless-retry-count", "0") != "0"
            or not isinstance(body, Mapping) or not isinstance(body.get("error"), Mapping)
            or not _local_tools_only(request, claude)):
        return None
    error = body["error"]
    if claude:
        uid = response.headers.get("request-id", "")
        if (not body.keys() - {"type", "error", "request_id"} and body.get("type") == "error"
                and error.get("type") == "overloaded_error" and not error.keys() - {"type", "message"}
                and re.fullmatch(r"req_[a-zA-Z0-9]+", uid) and uid == body.get("request_id")):
            return uid
        return None

    uid = response.headers.get("x-generation-id", "")
    meta, router = error.get("metadata"), body.get("openrouter_metadata")
    if (body.keys() - {"error", "openrouter_metadata", "user_id"} or error.get("code") != 429
            or error.keys() - {"message", "code", "metadata"} or not re.fullmatch(r"gen-\d+-[a-zA-Z0-9]+", uid)
            or not isinstance(meta, Mapping) or meta.get("provider_error_code") != "no_capacity"
            or not isinstance(meta.get("provider_name"), str) or not meta["provider_name"]
            or meta.get("is_byok") is not False or meta.get("limit_source") != "upstream_provider_shared_pool"
            or not isinstance(router, Mapping) or router.get("strategy") != "direct"
            or router.get("requested") != request.get("model") or router.get("is_byok") is not False
            or type(router.get("attempt")) is not int or router["attempt"] != 1
            or router.get("attempts") or router.get("pipeline")
            or any(k in data for data in (meta, router) for k in ("usage", "cost", "output"))):
        return None
    endpoints = router.get("endpoints")
    available = endpoints.get("available") if isinstance(endpoints, Mapping) else None
    if (isinstance(available, list) and len(available) == 1 and isinstance(available[0], Mapping)
            and not available[0].keys() & {"usage", "cost", "output"}
            and available[0].get("selected") is False and available[0].get("provider") == meta["provider_name"]):
        return uid
    return None


def anthropic_request_diagnostic(exc: Exception) -> tuple[str, str] | None:
    body = getattr(exc, "body", None)
    if getattr(exc, "status_code", None) != 400 or not isinstance(body, Mapping):
        return None
    detail = body.get("error", body)
    if not isinstance(detail, Mapping) or detail.get("type") != "invalid_request_error":
        return None
    message = str(detail.get("message", "")).casefold()
    if "credit balance is too low" in message:
        return "Billing", "Anthropic reports insufficient API credits for the selected account. Check Plans & Billing in Claude Console."
    if "not scoped to a workspace" in message and "anthropic-workspace-id" in message:
        return "Workspace", "Set ANTHROPIC_WORKSPACE_ID to the Claude Console workspace ID for this organization-scoped API key."
    return None


def openrouter_credit_error_hint(details: Mapping[str, Any]) -> str:
    """Explain a credit rejection using only allowlisted provider metadata."""
    if details.get("status_code") != 402:
        return ""
    source = (details.get("provider_error") or {}).get("limit_source")
    if source == "openrouter_in_flight_budget":
        delay = retry_after_seconds(details.get("headers", {}))
        wait = f"Wait at least {math.ceil(delay)} seconds before retrying." if delay else "Wait for other requests to settle before retrying."
        return "OpenRouter's budget for in-flight requests is temporarily full. " + wait
    if source == "openrouter_key_limit":
        return "This request exceeds the remaining budget for the selected API key. Check its spending limit in OpenRouter's API Keys settings."
    if source == "openrouter_credits":
        return "OpenRouter could not reserve enough credits for this request. Check your account credits and the estimated cost of the request."
    return "OpenRouter rejected this request on credit or budget grounds. Check the account credits and the selected API key's remaining spending limit."


def reservation_retry_delay(details: Mapping[str, Any]) -> float | None:
    """Read OpenRouter's explicit temporary reservation limit and release time."""
    if details.get("status_code") != 402 or details.get("headers", {}).get("x-should-retry") == "false":
        return None
    provider = details.get("provider_error")
    if not isinstance(provider, Mapping) or provider.get("limit_source") != "openrouter_in_flight_budget":
        return None
    return retry_after_seconds(details.get("headers", {}))


def retryable_transport_error(exc: Exception, details: Mapping[str, Any]) -> bool:
    if details.get("headers", {}).get("x-should-retry") == "false":
        return False
    return details.get("status_code") in {408, 409, 429, 500, 502, 503, 504} or (
        type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "ReadTimeout", "ReadError",
                               "RemoteProtocolError", "StreamInterrupted"}
    )
