"""Tests for BaseAsyncClient retry, cache integration, error classification."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from leadgen.cache import ResponseCache
from leadgen.clients.base import (
    APIError,
    BaseAsyncClient,
    RateLimiter,
    TransientAPIError,
)


class _TestClient(BaseAsyncClient):
    source = "apollo"  # reuse an existing cache TTL bucket


@pytest.fixture()
def cache(tmp_path: Path) -> ResponseCache:
    c = ResponseCache(tmp_path / "cache.sqlite", ttl_hours={"apollo": 1})
    yield c
    c.close()


def _make_client(
    cache: ResponseCache,
    handler,
    *,
    max_retries: int = 3,
    rpm: int = 10_000,
    concurrency: int = 5,
) -> _TestClient:
    transport = httpx.MockTransport(handler)
    return _TestClient(
        cache=cache,
        base_url="https://example.test",
        rpm=rpm,
        concurrency=concurrency,
        max_retries=max_retries,
        initial_wait=0.0,
        max_wait=0.01,
        transport=transport,
    )


@pytest.mark.asyncio
async def test_2xx_returns_parsed_json(cache: ResponseCache):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    client = _make_client(cache, handler)
    try:
        result = await client._cached_request("POST", "/x", json={"a": 1})
        assert result == {"ok": True}
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_cache_hit_skips_network(cache: ResponseCache):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"v": calls["n"]})

    client = _make_client(cache, handler)
    try:
        r1 = await client._cached_request("POST", "/x", json={"a": 1})
        r2 = await client._cached_request("POST", "/x", json={"a": 1})
        assert r1 == r2 == {"v": 1}
        assert calls["n"] == 1
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_different_body_is_different_cache_key(cache: ResponseCache):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"n": calls["n"]})

    client = _make_client(cache, handler)
    try:
        await client._cached_request("POST", "/x", json={"a": 1})
        await client._cached_request("POST", "/x", json={"a": 2})
        assert calls["n"] == 2
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_5xx_retries_then_succeeds(cache: ResponseCache):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"ok": True})

    client = _make_client(cache, handler, max_retries=5)
    try:
        result = await client._cached_request("GET", "/x")
        assert result == {"ok": True}
        assert calls["n"] == 3
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_429_is_retried(cache: ResponseCache):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 2:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, json={"ok": 1})

    client = _make_client(cache, handler, max_retries=5)
    try:
        await client._cached_request("GET", "/x")
        assert calls["n"] == 2
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_4xx_is_not_retried_and_not_cached(cache: ResponseCache):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    client = _make_client(cache, handler, max_retries=5)
    try:
        with pytest.raises(APIError) as exc:
            await client._cached_request("POST", "/x", json={"a": 1})
        assert exc.value.status == 400
        assert calls["n"] == 1
        # Failed call must NOT be cached.
        assert cache.get("apollo", "/x", {
            "method": "POST", "params": {}, "json": {"a": 1},
        }) is None
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_retries_exhausted_raises_transient(cache: ResponseCache):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="nope")

    client = _make_client(cache, handler, max_retries=2)
    try:
        with pytest.raises(TransientAPIError):
            await client._cached_request("GET", "/x")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_missing_source_rejected(cache: ResponseCache):
    class NoSource(BaseAsyncClient):
        source = ""

    with pytest.raises(ValueError):
        NoSource(cache=cache, base_url="https://x")


@pytest.mark.asyncio
async def test_rate_limiter_caps_window(monkeypatch):
    limiter = RateLimiter(rpm=2)

    times: list[float] = [0.0]

    def fake_monotonic() -> float:
        return times[0]

    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        times[0] += sec

    monkeypatch.setattr("leadgen.clients.base.time.monotonic", fake_monotonic)
    monkeypatch.setattr("leadgen.clients.base.asyncio.sleep", fake_sleep)

    await limiter.acquire()
    times[0] = 1.0
    await limiter.acquire()
    times[0] = 2.0
    await limiter.acquire()  # third request -> must wait

    assert sleeps, "expected the third acquire to sleep"
    assert sleeps[0] == pytest.approx(58.0, abs=0.01)
