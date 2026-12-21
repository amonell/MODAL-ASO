"""Bound time without a response even if the HTTP connection stays busy.

HTTPX applies a fresh read timeout to each socket operation. A gateway can
continue to send whitespace or SSE heartbeats while the model never replies.
These hooks run on the SDK's synchronous client inside an active review.
"""
from __future__ import annotations

import json

import httpx

from . import review_limits as limits


def _start(request: httpx.Request) -> None:
    idle = limits.idle_timeout()
    if idle is None:
        return
    timeouts = request.extensions.get("timeout", {})
    read = timeouts.get("read")
    idle = min(idle, read) if read is not None else idle
    now = limits.monotonic()
    deadline = limits.response_deadline()
    left = min(idle, deadline - now)
    if left <= 0:
        raise httpx.ReadTimeout("The active time allowance expired before dispatch")
    request.extensions["modal_read"] = (now, idle, deadline)
    # The per-operation SDK timeout still covers a completely silent socket.
    # Preserve any shorter connect/write/pool limits and avoid mutating a
    # timeout mapping shared with another request.
    request.extensions["timeout"] = {**timeouts, "read": left}
    request.headers["accept-encoding"] = "identity"


class _Events:
    """Recognize SSE comments and small ping records across packet boundaries."""
    def __init__(self):
        self.prefix = b""
        self.continuation = False

    def progress(self, chunk: bytes) -> bool:
        advanced = False
        for line in chunk.splitlines(keepends=True):
            complete = line.endswith((b"\n", b"\r"))
            if not self.continuation:
                self.prefix += line[:512 - len(self.prefix)]
                if complete or len(self.prefix) >= 512:
                    self.continuation = True
                    payload = self.prefix.strip()
                    if payload.startswith(b"data:"):
                        data = payload[5:].strip()
                        if data and not _ping(data):
                            advanced = True
            elif self.prefix.startswith(b"data:") and line.strip():
                advanced = True
            if complete:
                self.prefix = b""
                self.continuation = False
        return advanced


def _ping(data):
    if b"ping" not in data:
        return False
    try:
        record = json.loads(data)
    except (ValueError, RecursionError):
        return False
    return isinstance(record, dict) and record.get("type") == "ping"


class _ResponseStream(httpx.SyncByteStream):
    def __init__(self, response, last, idle, deadline):
        self.source = response.stream
        self.last = last
        self.idle = idle
        self.deadline = deadline
        self.closed = False
        self.events = _Events() if response.headers.get("content-type", "").lower().startswith(
            "text/event-stream") else None

    def __iter__(self):
        try:
            for chunk in self.source:
                now = limits.monotonic()
                if now - self.last >= self.idle or now >= self.deadline:
                    raise httpx.ReadTimeout("Provider response stopped making progress")
                progress = self.events.progress(chunk) if self.events else bool(chunk.strip())
                if progress:
                    self.last = now
                yield chunk
        except httpx.ReadTimeout:
            self.close()
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            self.source.close()


def _observe(response: httpx.Response) -> None:
    active = response.request.extensions.get("modal_read")
    if active and not response.is_closed:
        response.stream = _ResponseStream(response, *active)


def guarded_client(provider, timeout):
    """Retain each SDK's connection pool, proxy and TLS defaults."""
    if provider == "anthropic":
        from anthropic import DefaultHttpxClient
    else:
        from openai import DefaultHttpxClient
    return DefaultHttpxClient(timeout=timeout, event_hooks={"request": [_start], "response": [_observe]})
