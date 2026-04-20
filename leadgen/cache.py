"""SQLite response cache.

Every external API call is routed through `ResponseCache.get_or_set`. Entries
are keyed by (source, endpoint, params_hash) where params_hash is a stable
SHA-256 over the JSON-serialized request params. TTL is per-source.

Thread-safe via a per-connection lock. The cache also works in a pure
dry-run mode where `get` returns cached hits but `set` is a no-op — useful
for `leadgen run --dry-run`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_cache (
    source      TEXT NOT NULL,
    endpoint    TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    params_json TEXT NOT NULL,
    response    TEXT NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (source, endpoint, params_hash)
);
CREATE INDEX IF NOT EXISTS api_cache_created_at_idx ON api_cache(created_at);
"""


def _hash_params(params: Any) -> str:
    """Stable SHA-256 over JSON-serialized params. Sort keys for determinism."""
    payload = json.dumps(params, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite-backed cache with per-source TTL."""

    def __init__(
        self,
        path: str | Path,
        ttl_hours: dict[str, int] | None = None,
        read_only: bool = False,
    ) -> None:
        self.path = Path(path)
        self.ttl_hours = ttl_hours or {}
        self.read_only = read_only
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.path),
            check_same_thread=False,
            isolation_level=None,  # autocommit; we manage transactions explicitly
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "ResponseCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _ttl_seconds(self, source: str) -> int:
        hours = self.ttl_hours.get(source, 0)
        return hours * 3600 if hours > 0 else 0

    def get(self, source: str, endpoint: str, params: Any) -> Any | None:
        """Return cached response or None if missing / expired."""
        key = _hash_params(params)
        with self._lock:
            row = self._conn.execute(
                "SELECT response, created_at FROM api_cache "
                "WHERE source=? AND endpoint=? AND params_hash=?",
                (source, endpoint, key),
            ).fetchone()
        if row is None:
            return None
        response_json, created_at = row
        ttl = self._ttl_seconds(source)
        if ttl and time.time() - created_at > ttl:
            return None
        return json.loads(response_json)

    def set(self, source: str, endpoint: str, params: Any, response: Any) -> None:
        if self.read_only:
            return
        key = _hash_params(params)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO api_cache "
                "(source, endpoint, params_hash, params_json, response, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    source,
                    endpoint,
                    key,
                    json.dumps(params, sort_keys=True, default=str),
                    json.dumps(response, default=str),
                    time.time(),
                ),
            )

    def get_or_set(
        self,
        source: str,
        endpoint: str,
        params: Any,
        fetch: Callable[[], Any],
    ) -> Any:
        """Synchronous variant: return cached value or call `fetch()` and cache it."""
        cached = self.get(source, endpoint, params)
        if cached is not None:
            return cached
        if self.read_only:
            raise CacheMiss(source, endpoint, params)
        value = fetch()
        self.set(source, endpoint, params, value)
        return value

    async def aget_or_set(
        self,
        source: str,
        endpoint: str,
        params: Any,
        fetch: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Async variant: identical semantics to get_or_set but awaits `fetch`."""
        cached = self.get(source, endpoint, params)
        if cached is not None:
            return cached
        if self.read_only:
            raise CacheMiss(source, endpoint, params)
        value = await fetch()
        self.set(source, endpoint, params, value)
        return value

    def invalidate(self, source: str | None = None) -> int:
        """Delete entries. Returns number of rows removed."""
        if self.read_only:
            return 0
        with self._lock:
            if source is None:
                cur = self._conn.execute("DELETE FROM api_cache")
            else:
                cur = self._conn.execute(
                    "DELETE FROM api_cache WHERE source=?", (source,)
                )
            return cur.rowcount or 0

    def stats(self) -> dict[str, int]:
        """Row count per source — handy for debugging dry-run setups."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source, COUNT(*) FROM api_cache GROUP BY source"
            ).fetchall()
        return {src: n for src, n in rows}


class CacheMiss(Exception):
    """Raised in read_only mode when a value is not cached."""

    def __init__(self, source: str, endpoint: str, params: Any) -> None:
        super().__init__(f"cache miss: {source}:{endpoint} params={params!r}")
        self.source = source
        self.endpoint = endpoint
        self.params = params


# Convenience for tests: ensure the async path works even in loops without
# a running event loop when awaited directly.
def _run_async(coro: Awaitable[Any]) -> Any:  # pragma: no cover - trivial
    return asyncio.get_event_loop().run_until_complete(coro)
