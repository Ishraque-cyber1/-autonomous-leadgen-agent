"""Tests for the SQLite response cache."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from leadgen.cache import CacheMiss, ResponseCache, _hash_params


@pytest.fixture()
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "cache.sqlite"


@pytest.fixture()
def cache(cache_path: Path) -> ResponseCache:
    c = ResponseCache(cache_path, ttl_hours={"apollo": 1})
    yield c
    c.close()


def test_hash_is_order_independent():
    a = _hash_params({"q": "k8s", "page": 1})
    b = _hash_params({"page": 1, "q": "k8s"})
    assert a == b


def test_set_and_get_roundtrip(cache: ResponseCache):
    params = {"domain": "acme.io"}
    assert cache.get("apollo", "/orgs", params) is None
    cache.set("apollo", "/orgs", params, {"name": "Acme"})
    assert cache.get("apollo", "/orgs", params) == {"name": "Acme"}


def test_keys_are_isolated_per_source_and_endpoint(cache: ResponseCache):
    cache.set("apollo", "/a", {"k": 1}, {"v": "apollo-a"})
    cache.set("pdl", "/a", {"k": 1}, {"v": "pdl-a"})
    cache.set("apollo", "/b", {"k": 1}, {"v": "apollo-b"})
    assert cache.get("apollo", "/a", {"k": 1}) == {"v": "apollo-a"}
    assert cache.get("pdl", "/a", {"k": 1}) == {"v": "pdl-a"}
    assert cache.get("apollo", "/b", {"k": 1}) == {"v": "apollo-b"}


def test_get_or_set_caches_fetch_result(cache: ResponseCache):
    calls = {"n": 0}

    def fetch():
        calls["n"] += 1
        return {"hello": "world"}

    v1 = cache.get_or_set("apollo", "/x", {"a": 1}, fetch)
    v2 = cache.get_or_set("apollo", "/x", {"a": 1}, fetch)
    assert v1 == v2 == {"hello": "world"}
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_aget_or_set_caches_fetch_result(cache: ResponseCache):
    calls = {"n": 0}

    async def fetch():
        calls["n"] += 1
        return [1, 2, 3]

    v1 = await cache.aget_or_set("pdl", "/people", {"id": "abc"}, fetch)
    v2 = await cache.aget_or_set("pdl", "/people", {"id": "abc"}, fetch)
    assert v1 == v2 == [1, 2, 3]
    assert calls["n"] == 1


def test_ttl_expiry(cache_path: Path, monkeypatch):
    c = ResponseCache(cache_path, ttl_hours={"apollo": 1})
    c.set("apollo", "/x", {}, {"v": 1})
    # Jump clock forward past the 1-hour TTL.
    original_time = time.time
    monkeypatch.setattr(time, "time", lambda: original_time() + 3600 * 2)
    assert c.get("apollo", "/x", {}) is None


def test_zero_ttl_means_never_expire(cache_path: Path, monkeypatch):
    c = ResponseCache(cache_path, ttl_hours={"anthropic": 0})
    c.set("anthropic", "/score", {}, {"v": 1})
    original_time = time.time
    monkeypatch.setattr(time, "time", lambda: original_time() + 10**9)
    assert c.get("anthropic", "/score", {}) == {"v": 1}


def test_read_only_cache_raises_on_miss(cache_path: Path):
    writer = ResponseCache(cache_path)
    writer.set("apollo", "/y", {"k": 1}, {"v": 1})
    writer.close()

    reader = ResponseCache(cache_path, read_only=True)
    assert reader.get("apollo", "/y", {"k": 1}) == {"v": 1}

    with pytest.raises(CacheMiss):
        reader.get_or_set("apollo", "/y", {"k": 2}, lambda: {"should": "not run"})


def test_read_only_set_is_noop(cache_path: Path):
    reader = ResponseCache(cache_path, read_only=True)
    reader.set("apollo", "/z", {}, {"v": 1})
    assert reader.get("apollo", "/z", {}) is None


def test_invalidate_by_source(cache: ResponseCache):
    cache.set("apollo", "/a", {}, 1)
    cache.set("apollo", "/b", {}, 2)
    cache.set("pdl", "/a", {}, 3)
    removed = cache.invalidate(source="apollo")
    assert removed == 2
    assert cache.get("apollo", "/a", {}) is None
    assert cache.get("pdl", "/a", {}) == 3


def test_stats_reports_row_counts(cache: ResponseCache):
    cache.set("apollo", "/a", {}, 1)
    cache.set("apollo", "/b", {}, 2)
    cache.set("pdl", "/a", {}, 3)
    assert cache.stats() == {"apollo": 2, "pdl": 1}
