"""Tests for ApolloClient.

Uses httpx.MockTransport for deterministic HTTP stubs. Real HTTP fixtures
(VCR cassettes) belong to integration tests that hit the Apollo sandbox.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from leadgen.cache import ResponseCache
from leadgen.clients.apollo import ApolloClient


@pytest.fixture()
def cache(tmp_path: Path) -> ResponseCache:
    c = ResponseCache(tmp_path / "cache.sqlite", ttl_hours={"apollo": 1})
    yield c
    c.close()


def _make_client(cache: ResponseCache, handler) -> ApolloClient:
    return ApolloClient(
        api_key="test-key",
        cache=cache,
        rpm=10_000,
        concurrency=5,
        max_retries=3,
        initial_wait=0.0,
        max_wait=0.01,
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
async def test_enrich_organization_returns_org_dict(cache: ResponseCache):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["body"] = json.loads(request.content)
        captured["api_key_header"] = request.headers.get("X-Api-Key")
        return httpx.Response(
            200,
            json={
                "organization": {
                    "id": "org_123",
                    "name": "Acme",
                    "primary_domain": "acme.io",
                    "estimated_num_employees": 200,
                }
            },
        )

    client = _make_client(cache, handler)
    try:
        org = await client.enrich_organization("acme.io")
    finally:
        await client.aclose()

    assert org is not None
    assert org["name"] == "Acme"
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/v1/organizations/enrich")
    assert captured["body"] == {"domain": "acme.io"}
    assert captured["api_key_header"] == "test-key"


@pytest.mark.asyncio
async def test_enrich_organization_returns_none_when_unmatched(cache: ResponseCache):
    def handler(request: httpx.Request) -> httpx.Response:
        # Apollo returns 200 with no `organization` key for misses.
        return httpx.Response(200, json={"organization": None})

    client = _make_client(cache, handler)
    try:
        assert await client.enrich_organization("does-not-exist.example") is None
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_search_people_builds_payload(cache: ResponseCache):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "people": [{"id": "p1", "name": "Ada Lovelace"}],
                "pagination": {"page": 1, "per_page": 25, "total_entries": 1},
            },
        )

    client = _make_client(cache, handler)
    try:
        result = await client.search_people(
            company_domains=["acme.io", "beta.io"],
            person_titles=["VP Engineering"],
            person_seniorities=["vp"],
            page=1,
            per_page=25,
        )
    finally:
        await client.aclose()

    assert result["pagination"]["total_entries"] == 1
    assert captured["url"].endswith("/v1/mixed_people/search")
    assert captured["body"] == {
        "page": 1,
        "per_page": 25,
        "q_organization_domains": "acme.io\nbeta.io",
        "person_titles": ["VP Engineering"],
        "person_seniorities": ["vp"],
    }


@pytest.mark.asyncio
async def test_search_people_clamps_per_page(cache: ResponseCache):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"people": [], "pagination": {}})

    client = _make_client(cache, handler)
    try:
        await client.search_people(person_titles=["CTO"], per_page=9999)
    finally:
        await client.aclose()

    assert captured["body"]["per_page"] == 100


@pytest.mark.asyncio
async def test_match_person_requires_identifier(cache: ResponseCache):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"person": {}})

    client = _make_client(cache, handler)
    try:
        with pytest.raises(ValueError):
            await client.match_person(first_name="Ada")  # not enough info
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_match_person_by_email(cache: ResponseCache):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "person": {
                    "id": "p_1",
                    "email": "ada@acme.io",
                    "email_status": "verified",
                }
            },
        )

    client = _make_client(cache, handler)
    try:
        person = await client.match_person(email="ada@acme.io")
    finally:
        await client.aclose()

    assert person is not None
    assert person["email"] == "ada@acme.io"
    assert captured["body"] == {
        "reveal_personal_emails": False,
        "email": "ada@acme.io",
    }


@pytest.mark.asyncio
async def test_match_person_returns_none_on_empty_match(cache: ResponseCache):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"person": None})

    client = _make_client(cache, handler)
    try:
        result = await client.match_person(
            first_name="X", last_name="Y", domain="nowhere.example"
        )
    finally:
        await client.aclose()

    assert result is None


@pytest.mark.asyncio
async def test_cache_short_circuits_second_call(cache: ResponseCache):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={"organization": {"id": f"org_{calls['n']}", "name": "Acme"}},
        )

    client = _make_client(cache, handler)
    try:
        a = await client.enrich_organization("acme.io")
        b = await client.enrich_organization("acme.io")
    finally:
        await client.aclose()

    assert a == b
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_api_key_not_in_cache_key(cache: ResponseCache, tmp_path: Path):
    """Rotating the API key must still hit the cache — key lives only in headers."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"organization": {"id": "1", "name": "A"}})

    client1 = ApolloClient(
        api_key="key-A",
        cache=cache,
        rpm=10_000,
        concurrency=5,
        max_retries=2,
        initial_wait=0.0,
        max_wait=0.01,
        transport=httpx.MockTransport(handler),
    )
    try:
        await client1.enrich_organization("acme.io")
    finally:
        await client1.aclose()

    calls = {"n": 0}

    def handler2(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, text="should not be called")

    client2 = ApolloClient(
        api_key="key-B",
        cache=cache,
        rpm=10_000,
        concurrency=5,
        max_retries=2,
        initial_wait=0.0,
        max_wait=0.01,
        transport=httpx.MockTransport(handler2),
    )
    try:
        result = await client2.enrich_organization("acme.io")
    finally:
        await client2.aclose()

    assert result == {"id": "1", "name": "A"}
    assert calls["n"] == 0
