"""OpenRouter generation boundaries. Keep requests, credentials and partial output out of diagnostics."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import re
from typing import Any, NoReturn
from urllib.parse import quote

from openai import APIError


BATCH_SPENDING_STOPS = frozenset({"spending_limit", "spending_plan_changed", "pricing_mismatch"})


def unconfirmed_response(data: Mapping[str, Any]) -> bool:
    """Detect an unfinished Responses batch before settling usage or reading a prefix.

    A terminal failure or explicit length stop has its own accounting and
    recovery path. Some compatible endpoints omit status on completed items.
    """
    status = str(data.get("status") or "").strip().lower()
    if status in {"failed", "incomplete"}:
        return False
    if data.get("error"):
        # A missing or successful status cannot authorize output alongside
        # an error. Explicit failures take their normal recovery path above.
        return True

    def unfinished(item):
        state = str(item.get("status") or "").strip().lower()
        return state not in {"", "completed"} or bool(item.get("incomplete_details"))

    if unfinished(data):
        return True
    body = data
    if data.get("output") is None and isinstance(data.get("response"), Mapping):
        body = data["response"]
        if unfinished(body) or body.get("error"):
            return True
    outputs = body.get("output")
    return isinstance(outputs, list) and any(
        isinstance(item, Mapping)
        and item.get("type") in {"function_call", "tool_call", "message", "output_text", "text"}
        and unfinished(item)
        for item in outputs
    )


class ProviderInterruption(RuntimeError):
    """An unanswered model turn. Never interpret this as a model decision."""

    def __init__(self, reason: str, message: str, *, pause_batch: bool = False):
        self.reason = reason
        self.pause_batch = pause_batch or reason in BATCH_SPENDING_STOPS
        super().__init__(message)


class _PauseTurn(BaseException):
    """Scoped control signal so a stage's catch-all cannot turn a pause into a tool failure."""


INTERRUPTION_SIGNALS = (ProviderInterruption, _PauseTurn)
_PAUSE_TURN = ContextVar("pause_provider_turn", default=False)


@contextmanager
def interruptible_turn():
    """Unwind a controller turn to its saved state through nested tool and JSON repair handlers."""
    token = _PAUSE_TURN.set(True)
    try:
        yield
    except _PauseTurn as pause:
        raise pause.args[0] from None
    finally:
        _PAUSE_TURN.reset(token)


def interrupt(reason: str, message: str, *, pause_batch: bool = False) -> NoReturn:
    interruption = ProviderInterruption(reason, message, pause_batch=pause_batch)
    if _PAUSE_TURN.get():
        raise _PauseTurn(interruption) from None
    raise interruption from None


def propagate_worker_interruptions(results) -> None:
    """Preserve control flow after gathering all independent report workers.

    Wait for accepted siblings to reach disk. Cancellation takes precedence
    over a pending turn, and a pending turn must reach the controller before
    ordinary validation errors are combined or logged as a failed report.
    """
    pending = None
    blocked = False
    for result in results:
        if isinstance(result, INTERRUPTION_SIGNALS):
            # If a concurrent call hit an account block, the next case
            # cannot run either. Keep that signal ahead of per-call errors.
            cause = result.args[0] if isinstance(result, _PauseTurn) else result
            if pending is None or (cause.pause_batch and not blocked):
                pending = result
                blocked = cause.pause_batch
        elif isinstance(result, BaseException) and not isinstance(result, Exception):
            raise result
    if isinstance(pending, _PauseTurn):
        raise pending
    if isinstance(pending, ProviderInterruption):
        if _PAUSE_TURN.get():
            raise _PauseTurn(pending) from None
        raise pending


@contextmanager
def guard_provider_workers(pending):
    """Preserve provider pauses even when another worker raises first.

    The caller supplies the live futures, including the work still queued.
    Stop queued calls on error. Running calls must settle before deciding
    whether the parent turn, or the entire batch, needs to pause.
    """
    try:
        yield
    except (Exception, _PauseTurn) as first:
        remaining = tuple(pending)
        for future in remaining:
            future.cancel()
        failures = [first]
        for future in remaining:
            try:
                error = future.exception()
            except CancelledError:
                continue
            if error is not None:
                failures.append(error)
        propagate_worker_interruptions(failures)
        raise


@lru_cache(maxsize=64)
def endpoint_limits(client, model):
    """Cache advertised limits rather than assuming one snapshot fits every endpoint."""
    catalog = client.get("/models/" + quote(model, safe="/:") + "/endpoints",
                         cast_to=object, options={"timeout": 5.0})
    data = catalog.get("data") if isinstance(catalog, Mapping) else None
    rows = data.get("endpoints") if isinstance(data, Mapping) else None
    if not isinstance(rows, list):
        return ()
    return tuple((row["tag"].lower(), row["max_completion_tokens"], row.get("context_length"))
                 for row in rows if isinstance(row, Mapping) and isinstance(row.get("tag"), str)
                 and type(row.get("max_completion_tokens")) is int and row["max_completion_tokens"] > 0)


def set_output_allowance(client, prepared: dict[str, Any]) -> int | None:
    """Request the largest published allowance compatible with this route and explicit caps.

    Return a context window only if unambiguous. The gateway counts the actual
    input, including tool schemas. A byte estimate would clip valid long replies.
    """
    if not callable(getattr(client, "get", None)) or "max_tokens" in prepared:
        return None
    try:
        endpoints = endpoint_limits(client, prepared["model"])
    except (APIError, ValueError, TypeError):
        # Custom gateways may omit the catalog. Leave sizing to the endpoint.
        return None
    prefs = prepared.get("extra_body", {}).get("provider", {})
    only = {s.lower() for s in prefs.get("only", ())}
    ignore = {s.lower() for s in prefs.get("ignore", ())}
    order = {s.lower() for s in prefs.get("order", ())} if prefs.get("allow_fallbacks") is False else set()
    matches = []
    for tag, tokens, context in endpoints:
        slugs = {tag, tag.partition("/")[0]}
        if (not only or only & slugs) and (not order or order & slugs) and not ignore & slugs:
            matches.append((tokens, context))
    if not matches:
        return None
    ceiling = max(n for n, _ in matches)
    requested = prepared.get("max_output_tokens")
    if requested is None or (type(requested) is int and requested > ceiling):
        prepared["max_output_tokens"] = ceiling
    contexts = {n for _, n in matches if type(n) is int and n > 0}
    if len(contexts) == 1 and all(type(n) is int and n > 0 for _, n in matches):
        return contexts.pop()
    return None


LENGTH_CODES = frozenset({"context_length_exceeded", "max_tokens_exceeded", "token_limit_exceeded",
                          "string_too_long", "max_output_tokens"})
TRANSIENT_CODES = frozenset({"rate_limit_exceeded", "provider_overloaded", "provider_unavailable",
                             "timeout", "server", "server_error"})
REJECTION_CODES = frozenset({
    "authentication", "invalid_api_key", "permission_denied", "invalid_request", "invalid_prompt",
    "insufficient_credits", "payment_required", "not_found", "model_not_found", "provider_not_found",
    "precondition_failed", "payload_too_large", "unprocessable",
})


def transport_interruption(details, retryable):
    """An HTTP rejection needs investigation even when its specific cause is unknown."""
    reason = details.get("provider_reason")
    if reason in LENGTH_CODES | TRANSIENT_CODES | REJECTION_CODES:
        return reason
    status = details.get("status_code")
    if status == 402:
        return "provider_credit"
    if retryable or (type(status) is int and (status >= 500 or status in (408, 409, 429))):
        return "transport"
    if type(status) is int and 400 <= status < 500:
        return "provider_rejection"
    return None


def provider_diagnostics(envelope: Any) -> dict[str, Any]:
    """A native server_error can represent e.g. authentication. Prefer the router's canonical type."""
    if not isinstance(envelope, Mapping):
        return {}
    error = envelope.get("error") if isinstance(envelope.get("error"), Mapping) else envelope
    metadata = error.get("metadata") if isinstance(error.get("metadata"), Mapping) else {}
    code = (envelope.get("error_type") or error.get("error_type") or metadata.get("error_type")
            or error.get("code") or error.get("type"))
    details = {}
    if isinstance(code, str) and re.fullmatch("[a-z_]{1,64}", code):
        details["provider_reason"] = code
    if code != "context_length_exceeded":
        return details
    # Never persist raw provider messages or their echoed prompt strings.
    for key, names in (("input_tokens", ("input_tokens", "prompt_tokens")),
                       ("context_length", ("context_length", "max_context_length"))):
        for src in (metadata, error, envelope):
            for name in names:
                if type(src.get(name)) is int and src[name] > 0:
                    details.setdefault(key, src[name])
    text = str(error.get("message") or "").replace(",", "")
    for key, pattern in (
            ("input_tokens", r"(\d+)\s+(?:(?:tokens? )?(?:in|for) (?:your |the )?(?:prompt|messages|input)\b|(?:input|prompt) tokens)"),
            ("context_length", r"(?:maximum |max )?context (?:length|window)(?: is| of|:)?\s+(\d+)\s+tokens")):
        match = re.search(pattern, text, re.I)
        if match:
            details.setdefault(key, int(match[1]))
    return details


def fit_context(prepared, details, context) -> bool:
    """Only adjust on a confirmed prompt count. Keep every input and tool result intact."""
    if details.get("provider_reason") != "context_length_exceeded":
        return False
    window = details.get("context_length", context)
    count = details.get("input_tokens")
    current = prepared.get("max_output_tokens")
    if not all(type(n) is int and n > 0 for n in (window, count, current)):
        return False
    remaining = window - count
    if not 0 < remaining < current:
        return False
    prepared["max_output_tokens"] = remaining
    details["adjusted_max_output_tokens"] = remaining
    return True


def request_compact_completion(prepared):
    """Regenerate only the unfinished turn. Never feed a truncated tool call back to the model."""
    guidance = (
        "The preceding generation ran out of space. Complete this turn directly, without rechecking "
        "the same points. Preserve the original instructions and every required field and constraint. "
        "Return one complete compact answer or the next necessary tool call."
    )
    if isinstance(prepared.get("messages"), list):
        # Claude receives conversation history, including signed tool blocks, unchanged.
        prepared["system"] = guidance + "\n\n" + prepared.get("system", "")
        return True
    messages = prepared.get("input")
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, list):
        return False
    prepared["input"] = [{"role": "system", "content": guidance}, *messages]
    return True
