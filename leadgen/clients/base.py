"""Shared async HTTP client primitives.

Every API client in `leadgen.clients` builds on `BaseAsyncClient`:

- one `httpx.AsyncClient` per client instance
- per-client async semaphore for concurrency cap
- per-client token-bucket-style rate limiter (requests per minute)
- tenacity retry with exponential backoff on transient errors
- every response goes through `ResponseCache.aget_or_set`

Clients should subclass `BaseAsyncClient` and expose typed methods that
build (endpoint, params) tuples and call `self._cached_request(...)`.
They must NOT call httpx directly for anything that hits an API — the
cache layer is mandatory.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from loguru import logger
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from leadgen.cache import ResponseCache


class APIError(Exception):
    """Non-retryable API error (4xx other than 429)."""

    def __init__(self, status: int, body: str, url: str) -> None:
        super().__init__(f"{status} from {url}: {body[:200]}")
        self.status = status
        self.body = body
        self.url = url


class TransientAPIError(Exception):
    """Retryable API error (5xx, 429, network failures)."""


class RateLimiter:
    """Simple async rate limiter: at most `rpm` requests per 60-second window."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, rpm)
        self._window: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            cutoff = now - 60.0
            self._window = [t for t in self._window if t > cutoff]
            if len(self._window) >= self.rpm:
                sleep_for = 60.0 - (now - self._window[0])
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
            self._window.append(time.monotonic())


class BaseAsyncClient:
    """Base class for async API clients with caching, retries, and rate limiting."""

    #: Must match a SourceTag value and a key in Settings.cache.ttl_hours.
    source: str = ""

    def __init__(
        self,
        cache: ResponseCache,
        base_url: str,
        headers: dict[str, str] | None = None,
        rpm: int = 60,
        concurrency: int = 3,
        timeout: float = 30.0,
        max_retries: int = 5,
        initial_wait: float = 1.0,
        max_wait: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not self.source:
            raise ValueError(f"{type(self).__name__} must set a `source` class attr")
        self.cache = cache
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers or {},
            timeout=timeout,
            transport=transport,
        )
        self._limiter = RateLimiter(rpm)
        self._semaphore = asyncio.Semaphore(concurrency)
        self._max_retries = max_retries
        self._initial_wait = initial_wait
        self._max_wait = max_wait

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "BaseAsyncClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        """Issue a single HTTP call with concurrency + rate-limit gating.

        Classifies responses:
          - 2xx                  -> return parsed JSON
          - 429 or 5xx or network -> raise TransientAPIError (tenacity retries)
          - other 4xx            -> raise APIError (no retry)
        """
        async with self._semaphore:
            await self._limiter.acquire()
            try:
                resp = await self._client.request(
                    method, endpoint, params=params, json=json
                )
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                raise TransientAPIError(f"network error: {exc!r}") from exc

            if resp.status_code >= 500 or resp.status_code == 429:
                raise TransientAPIError(
                    f"{resp.status_code} {resp.reason_phrase} from {resp.request.url}"
                )
            if resp.status_code >= 400:
                raise APIError(resp.status_code, resp.text, str(resp.request.url))
            if not resp.content:
                return None
            return resp.json()

    async def _cached_request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        """Route a request through the response cache.

        Cache key is (source, endpoint, {method, params, json}). Body params
        are included so POST bodies are part of the key — Apollo's enrich
        endpoints take JSON bodies, not query strings.
        """
        cache_params = {
            "method": method.upper(),
            "params": params or {},
            "json": json or {},
        }

        async def fetch() -> Any:
            logger.debug(
                "{}: {} {} params={} json_keys={}",
                self.source,
                method,
                endpoint,
                params,
                list((json or {}).keys()),
            )
            async for attempt in AsyncRetrying(
                reraise=True,
                stop=stop_after_attempt(self._max_retries),
                wait=wait_random_exponential(
                    multiplier=self._initial_wait, max=self._max_wait
                ),
                retry=retry_if_exception_type(TransientAPIError),
            ):
                with attempt:
                    return await self._request(
                        method, endpoint, params=params, json=json
                    )
            # Unreachable: reraise=True guarantees a return or an exception above.
            raise RuntimeError("unreachable")

        return await self.cache.aget_or_set(
            self.source, endpoint, cache_params, fetch
        )


@asynccontextmanager
async def aclosing(client: BaseAsyncClient):
    try:
        yield client
    finally:
        await client.aclose()
