"""Pydantic contracts shared between pipeline stages.

Each stage consumes and produces these models, so they define the
interface between discovery, enrichment, people_finder, scoring, and
export. Keep them source-agnostic: raw API payloads belong in the
`raw` dicts, not promoted into typed fields, unless every source can
populate them.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, EmailStr, Field, HttpUrl, field_validator


class Region(str, Enum):
    US = "US"
    EU = "EU"
    UK = "UK"
    APAC = "APAC"
    LATAM = "LATAM"
    MEA = "MEA"
    OTHER = "OTHER"


class FundingStage(str, Enum):
    BOOTSTRAPPED = "bootstrapped"
    PRE_SEED = "pre_seed"
    SEED = "seed"
    SERIES_A = "series_a"
    SERIES_B = "series_b"
    SERIES_C = "series_c"
    SERIES_D_PLUS = "series_d_plus"
    PUBLIC = "public"
    UNKNOWN = "unknown"


class SourceTag(str, Enum):
    """Which pipeline data source contributed a record or field."""

    GITHUB = "github"
    APOLLO = "apollo"
    PDL = "pdl"
    PROXYCURL = "proxycurl"
    GOOGLE_SEARCH = "google_search"
    ANTHROPIC = "anthropic"
    MANUAL = "manual"
    CACHE = "cache"


class ICP(BaseModel):
    """Ideal Customer Profile — drives discovery, enrichment filters, and scoring.

    All fields are optional filters; an empty ICP matches everything. The
    scoring stage uses `description` as the qualitative prompt for the LLM.
    """

    name: str = Field(..., description="Human-readable label for this ICP")
    description: str = Field(
        ...,
        description="Free-text ICP definition fed to the LLM scorer",
    )

    # Firmographic filters
    employee_count_min: int | None = Field(default=None, ge=0)
    employee_count_max: int | None = Field(default=None, ge=0)
    funding_stages: list[FundingStage] = Field(default_factory=list)
    regions: list[Region] = Field(default_factory=list)
    industries: list[str] = Field(default_factory=list)

    # Technographic / behavioral signals
    tech_stack_any: list[str] = Field(
        default_factory=list,
        description="Match companies using ANY of these technologies",
    )
    tech_stack_all: list[str] = Field(
        default_factory=list,
        description="Match companies using ALL of these technologies",
    )
    github_signals: list[str] = Field(
        default_factory=list,
        description="GitHub search queries / topics / stargazed repos to seed discovery",
    )

    # People targeting
    target_titles: list[str] = Field(
        default_factory=list,
        description="Decision-maker titles to find, e.g. 'VP Engineering'",
    )
    target_seniorities: list[str] = Field(
        default_factory=list,
        description="Seniority levels, e.g. 'director', 'vp', 'c_level'",
    )

    # Scoring
    min_score: int = Field(default=0, ge=0, le=100)

    @field_validator("employee_count_max")
    @classmethod
    def _max_ge_min(cls, v: int | None, info) -> int | None:
        lo = info.data.get("employee_count_min")
        if v is not None and lo is not None and v < lo:
            raise ValueError("employee_count_max must be >= employee_count_min")
        return v


class Company(BaseModel):
    """A single company record, hydrated across any number of sources."""

    domain: str = Field(..., description="Canonical domain, lowercased, no scheme")
    name: str | None = None
    website: HttpUrl | None = None
    description: str | None = None

    # Firmographics
    employee_count: int | None = Field(default=None, ge=0)
    industry: str | None = None
    founded_year: int | None = Field(default=None, ge=1800, le=2100)
    funding_stage: FundingStage | None = None
    total_funding_usd: int | None = Field(default=None, ge=0)
    hq_country: str | None = None
    hq_region: Region | None = None

    # Technographic signals
    tech_stack: list[str] = Field(default_factory=list)
    github_org: str | None = None
    github_repo_count: int | None = Field(default=None, ge=0)
    hiring_signals: list[str] = Field(default_factory=list)

    # Provenance
    sources: list[SourceTag] = Field(default_factory=list)
    raw: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-source raw payloads, keyed by SourceTag value",
    )
    discovered_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("domain")
    @classmethod
    def _normalize_domain(cls, v: str) -> str:
        v = v.strip().lower()
        for prefix in ("http://", "https://", "www."):
            if v.startswith(prefix):
                v = v[len(prefix):]
        return v.rstrip("/")


class Person(BaseModel):
    """A decision-maker at a Company."""

    full_name: str
    first_name: str | None = None
    last_name: str | None = None
    title: str | None = None
    seniority: str | None = None
    department: str | None = None

    company_domain: str = Field(..., description="Links back to Company.domain")

    email: EmailStr | None = None
    email_verified: bool = False
    phone: str | None = None
    linkedin_url: HttpUrl | None = None

    location: str | None = None
    sources: list[SourceTag] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class Lead(BaseModel):
    """Final scored output unit — one company + one person + a fit score."""

    company: Company
    person: Person
    score: int = Field(..., ge=0, le=100)
    score_rationale: str = Field(
        default="",
        description="LLM-generated explanation of the qualitative fit score",
    )
    score_breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Named sub-scores, e.g. {'firmographic': 0.8, 'tech_fit': 0.9}",
    )
    scored_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("person")
    @classmethod
    def _person_matches_company(cls, v: Person, info) -> Person:
        company: Company | None = info.data.get("company")
        if company is not None and v.company_domain != company.domain:
            raise ValueError(
                f"Person.company_domain ({v.company_domain}) "
                f"!= Company.domain ({company.domain})"
            )
        return v
