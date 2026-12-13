"""Unexpected SDK transport calls must fail locally, even with a custom endpoint."""
import asyncio
import httpx
import pytest


def test_offline_httpx_rejects_sync_and_async_transport(monkeypatch):
    monkeypatch.setenv("ASO_RUN_API_SMOKE", "1")
    req = httpx.Request("POST", "https://custom-provider.invalid/fixture")
    with httpx.HTTPTransport() as transport, pytest.raises(pytest.fail.Exception, match="Unmocked HTTPX"):
        transport.handle_request(req)

    async def attempt():
        async with httpx.AsyncHTTPTransport() as transport:
            with pytest.raises(pytest.fail.Exception, match="Unmocked HTTPX"):
                await transport.handle_async_request(req)

    asyncio.run(attempt())


def test_offline_httpx_still_accepts_simulated_responses():
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"demo": True}))) as client:
        assert client.get("https://custom-provider.invalid/fixture").json() == {"demo": True}
