"""LLM output models for the Profile agent (spec section 9.4).

Strict-safe: every field required, optional values are ``X | None`` with no
default, no dict fields, no size limits. Code (builder.py) turns these into the
shared ``CandidateProfile`` and adds ids, evidence links and the esco mapping.
"""
from schemas.base import StrictBase


class ExperienceOut(StrictBase):
    title: str  # job title, or the project name for projects
    organization: str  # employer / university / "" when the CV names none
    start: str | None  # "YYYY-MM" or "YYYY"
    end: str | None  # null = present or not stated
    bullets: list[str]  # verbatim lines
    tech_stack: list[str]  # a line that only lists tools ("Python, Streamlit, DuckDB"), one tool per item
    links: list[str]  # verbatim link lines ("GitHub: https://...", "LinkedIn: View Post")


class EducationOut(StrictBase):
    degree: str
    institution: str
    start: str | None
    end: str | None
    details: list[str]  # GPA, honors, coursework, thesis (verbatim)


class SkillGroupOut(StrictBase):
    category: str | None  # the CV's heading for the group ("Machine Learning & Deep Learning"), null if none
    skills: list[str]  # one skill per item


class CertificationOut(StrictBase):
    name: str
    issuer: str | None
    date: str | None  # "YYYY-MM" or "YYYY"


class ProfileExtractionOut(StrictBase):
    headline: str | None
    summary: str | None
    experiences: list[ExperienceOut]
    projects: list[ExperienceOut]
    education: list[EducationOut]
    skill_groups: list[SkillGroupOut]
    certifications: list[CertificationOut]
