"""Contract tests for the pydantic models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from leadgen.models import (
    Company,
    FundingStage,
    ICP,
    Lead,
    Person,
    Region,
    SourceTag,
)


def _company(domain: str = "Acme.IO") -> Company:
    return Company(
        domain=domain,
        name="Acme",
        employee_count=200,
        funding_stage=FundingStage.SERIES_B,
        hq_region=Region.US,
        tech_stack=["kubernetes", "terraform"],
        sources=[SourceTag.APOLLO, SourceTag.GITHUB],
    )


def _person(domain: str = "acme.io") -> Person:
    return Person(
        full_name="Ada Lovelace",
        title="VP Engineering",
        seniority="vp",
        company_domain=domain,
        email="ada@acme.io",
        sources=[SourceTag.APOLLO],
    )


class TestICP:
    def test_minimal_icp(self):
        icp = ICP(name="test", description="any saas")
        assert icp.min_score == 0
        assert icp.regions == []

    def test_employee_range_validated(self):
        with pytest.raises(ValidationError):
            ICP(
                name="t",
                description="d",
                employee_count_min=500,
                employee_count_max=100,
            )

    def test_score_bounded(self):
        with pytest.raises(ValidationError):
            ICP(name="t", description="d", min_score=101)


class TestCompany:
    def test_domain_normalized(self):
        c = _company(domain="HTTPS://www.Acme.IO/")
        assert c.domain == "acme.io"

    def test_employee_count_non_negative(self):
        with pytest.raises(ValidationError):
            Company(domain="a.com", employee_count=-1)

    def test_raw_payload_per_source(self):
        c = _company()
        c.raw[SourceTag.APOLLO.value] = {"id": "x"}
        assert c.raw["apollo"] == {"id": "x"}


class TestPerson:
    def test_email_validated(self):
        with pytest.raises(ValidationError):
            Person(full_name="x", company_domain="a.com", email="not-an-email")

    def test_required_fields(self):
        with pytest.raises(ValidationError):
            Person(full_name="x")  # missing company_domain


class TestLead:
    def test_score_bounded(self):
        with pytest.raises(ValidationError):
            Lead(company=_company(), person=_person(), score=150)

    def test_person_must_match_company_domain(self):
        with pytest.raises(ValidationError):
            Lead(
                company=_company(domain="acme.io"),
                person=_person(domain="other.com"),
                score=80,
            )

    def test_happy_path(self):
        lead = Lead(
            company=_company(),
            person=_person(),
            score=75,
            score_rationale="strong fit",
            score_breakdown={"firmographic": 0.8, "tech_fit": 0.9},
        )
        assert lead.score == 75
        assert lead.score_breakdown["firmographic"] == 0.8
