"""Config loader: merges config.yaml with .env secrets into a single Settings object."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from leadgen.models import ICP


class Secrets(BaseModel):
    """API keys pulled from .env. None means 'not configured' — callers must check."""

    github_token: str | None = None
    apollo_api_key: str | None = None
    pdl_api_key: str | None = None
    proxycurl_api_key: str | None = None
    google_search_api_key: str | None = None
    google_search_cx: str | None = None
    anthropic_api_key: str | None = None
    google_sheets_credentials_path: str | None = None
    google_sheets_spreadsheet_id: str | None = None

    @classmethod
    def from_env(cls) -> "Secrets":
        return cls(
            github_token=os.getenv("GITHUB_TOKEN"),
            apollo_api_key=os.getenv("APOLLO_API_KEY"),
            pdl_api_key=os.getenv("PDL_API_KEY"),
            proxycurl_api_key=os.getenv("PROXYCURL_API_KEY"),
            google_search_api_key=os.getenv("GOOGLE_SEARCH_API_KEY"),
            google_search_cx=os.getenv("GOOGLE_SEARCH_CX"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            google_sheets_credentials_path=os.getenv("GOOGLE_SHEETS_CREDENTIALS_PATH"),
            google_sheets_spreadsheet_id=os.getenv("GOOGLE_SHEETS_SPREADSHEET_ID"),
        )


class ConcurrencyConfig(BaseModel):
    github: int = 5
    apollo: int = 3
    pdl: int = 3
    proxycurl: int = 2
    google_search: int = 3


class PipelineConfig(BaseModel):
    dry_run: bool = False
    max_companies: int = 200
    max_people_per_company: int = 3
    concurrency: ConcurrencyConfig = Field(default_factory=ConcurrencyConfig)


class RateLimits(BaseModel):
    github: int = 60
    apollo: int = 100
    pdl: int = 100
    proxycurl: int = 60
    google_search: int = 100
    anthropic: int = 50


class RetryConfig(BaseModel):
    max_attempts: int = 5
    initial_wait_seconds: float = 1.0
    max_wait_seconds: float = 30.0


class CacheTTL(BaseModel):
    github: int = 168
    apollo: int = 720
    pdl: int = 720
    proxycurl: int = 720
    google_search: int = 168
    anthropic: int = 0


class CacheConfig(BaseModel):
    path: str = ".leadgen_cache.sqlite"
    ttl_hours: CacheTTL = Field(default_factory=CacheTTL)


class ScoringWeights(BaseModel):
    firmographic: float = 0.35
    technographic: float = 0.25
    qualitative_llm: float = 0.40


class ScoringConfig(BaseModel):
    model: str = "claude-sonnet-4-5"
    max_tokens: int = 1024
    temperature: float = 0.0
    weights: ScoringWeights = Field(default_factory=ScoringWeights)


class ExportConfig(BaseModel):
    csv_path: str = "leads.csv"
    google_sheets_enabled: bool = False
    google_sheets_worksheet: str = "Leads"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    json_format: bool = Field(
        default=False,
        alias="json",
        description="Emit JSON-formatted logs",
    )

    model_config = {"populate_by_name": True}


class Settings(BaseModel):
    """Root config — one Settings instance is threaded through the whole pipeline."""

    icp: ICP
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    rate_limits: RateLimits = Field(default_factory=RateLimits)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    secrets: Secrets = Field(default_factory=Secrets)


def load_settings(
    config_path: str | Path = "config.yaml",
    env_path: str | Path | None = ".env",
    load_env: bool = True,
) -> Settings:
    """Load YAML config, merge with env-derived secrets, validate into Settings."""
    if load_env and env_path is not None and Path(env_path).exists():
        load_dotenv(env_path)

    data: dict[str, Any] = {}
    path = Path(config_path)
    if path.exists():
        with path.open("r") as f:
            data = yaml.safe_load(f) or {}

    data["secrets"] = Secrets.from_env().model_dump()
    return Settings.model_validate(data)
