"""Tests for config loading (yaml + .env merge)."""

from __future__ import annotations

from pathlib import Path

import pytest

from leadgen.config import Secrets, Settings, load_settings


@pytest.fixture()
def sample_yaml(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
icp:
  name: "test"
  description: "saas companies"
  employee_count_min: 10
  employee_count_max: 100
  regions: [US]
pipeline:
  dry_run: true
  max_companies: 5
cache:
  path: ".cache.sqlite"
  ttl_hours:
    apollo: 24
"""
    )
    return path


def test_load_settings_validates_into_settings(
    sample_yaml: Path, monkeypatch
):
    monkeypatch.setenv("APOLLO_API_KEY", "secret-apollo")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    settings = load_settings(config_path=sample_yaml, env_path=None)

    assert isinstance(settings, Settings)
    assert settings.icp.name == "test"
    assert settings.pipeline.dry_run is True
    assert settings.pipeline.max_companies == 5
    assert settings.cache.ttl_hours.apollo == 24
    assert settings.secrets.apollo_api_key == "secret-apollo"
    assert settings.secrets.github_token is None


def test_secrets_from_env(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "gh")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "an")
    s = Secrets.from_env()
    assert s.github_token == "gh"
    assert s.anthropic_api_key == "an"


def test_missing_config_uses_defaults_but_requires_icp(tmp_path, monkeypatch):
    monkeypatch.delenv("APOLLO_API_KEY", raising=False)
    # ICP is required; loading a nonexistent config should raise a validation error.
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        load_settings(config_path=tmp_path / "missing.yaml", env_path=None)
