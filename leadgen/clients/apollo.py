"""Apollo API client.

Apollo is the primary source for contact info, firmographics, and verified
org charts. Docs: https://apolloio.github.io/apollo-api-docs/

Endpoints used by the pipeline:
  POST /v1/organizations/enrich       company firmographics by domain
  POST /v1/mixed_people/search        find people by company + title filters
  POST /v1/people/match               resolve email/phone for a known person

The client returns raw dict payloads. Mapping to `Company` / `Person`
pydantic models happens in the enrichment and people_finder stages, not
here — keeps the client thin and payload shape changes localized.
"""

from __future__ import annotations

from typing import Any

from leadgen.cache import ResponseCache
from leadgen.clients.base import BaseAsyncClient

APOLLO_BASE_URL = "https://api.apollo.io"


class ApolloClient(BaseAsyncClient):
    source = "apollo"

    def __init__(
        self,
        api_key: str,
        cache: ResponseCache,
        *,
        rpm: int = 100,
        concurrency: int = 3,
        max_retries: int = 5,
        initial_wait: float = 1.0,
        max_wait: float = 30.0,
        base_url: str = APOLLO_BASE_URL,
        transport: Any = None,
    ) -> None:
        super().__init__(
            cache=cache,
            base_url=base_url,
            headers={
                "Cache-Control": "no-cache",
                "Content-Type": "application/json",
                "Accept": "application/json",
                # Apollo accepts the key either in the header or as a body field.
                # The header form is cleaner and keeps it out of cache keys.
                "X-Api-Key": api_key,
            },
            rpm=rpm,
            concurrency=concurrency,
            max_retries=max_retries,
            initial_wait=initial_wait,
            max_wait=max_wait,
            transport=transport,
        )

    async def enrich_organization(self, domain: str) -> dict[str, Any] | None:
        """Firmographics for a single company by domain.

        Returns the `organization` dict from the response, or None if Apollo
        has no record. Matches the shape expected by enrichment/apollo.py.
        """
        payload = {"domain": domain}
        data = await self._cached_request(
            "POST", "/v1/organizations/enrich", json=payload
        )
        if not data:
            return None
        return data.get("organization")

    async def search_people(
        self,
        *,
        company_domains: list[str] | None = None,
        person_titles: list[str] | None = None,
        person_seniorities: list[str] | None = None,
        page: int = 1,
        per_page: int = 25,
    ) -> dict[str, Any]:
        """Search Apollo's people database.

        At least one filter should be provided; Apollo silently returns junk
        for unscoped queries. Returns the full payload so callers can read
        pagination fields (`pagination.total_entries`, etc.).
        """
        payload: dict[str, Any] = {
            "page": page,
            "per_page": min(max(per_page, 1), 100),
        }
        if company_domains:
            payload["q_organization_domains"] = "\n".join(company_domains)
        if person_titles:
            payload["person_titles"] = person_titles
        if person_seniorities:
            payload["person_seniorities"] = person_seniorities

        return await self._cached_request(
            "POST", "/v1/mixed_people/search", json=payload
        )

    async def match_person(
        self,
        *,
        first_name: str | None = None,
        last_name: str | None = None,
        email: str | None = None,
        domain: str | None = None,
        linkedin_url: str | None = None,
        reveal_personal_emails: bool = False,
    ) -> dict[str, Any] | None:
        """Resolve a single person's contact info.

        Apollo's /people/match is the canonical email resolver. It expects
        at least one of (email, linkedin_url) or (first+last+domain).
        Returns the `person` dict or None if unmatched.
        """
        payload: dict[str, Any] = {
            "reveal_personal_emails": reveal_personal_emails,
        }
        if first_name:
            payload["first_name"] = first_name
        if last_name:
            payload["last_name"] = last_name
        if email:
            payload["email"] = email
        if domain:
            payload["domain"] = domain
        if linkedin_url:
            payload["linkedin_url"] = linkedin_url

        if not any([email, linkedin_url, (first_name and last_name and domain)]):
            raise ValueError(
                "match_person needs email, linkedin_url, or "
                "(first_name + last_name + domain)"
            )

        data = await self._cached_request(
            "POST", "/v1/people/match", json=payload
        )
        if not data:
            return None
        return data.get("person")
