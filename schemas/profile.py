"""
profile.py  —  output of the Profile agent (Member 2): the CV as structured data.

Every bullet has an ID (for example "exp1_b2"), so the Writer can link
each new bullet to the original line it came from.

The newer fields (tech_stack, links, category, Certification) have defaults, so a profile
saved before they existed still loads. This is not an LLM schema (those are in
agents/profile/llm_schemas.py), so defaults are allowed here.
"""

from pydantic import Field, field_validator

from schemas.base import StrictBase


class Bullet(StrictBase):
    id: str                       # e.g. "exp1_b2"
    text: str


class Experience(StrictBase):
    id: str                       # e.g. "exp1"
    title: str
    organization: str
    start: str | None             # "2024-03"
    end: str | None               # None means "present"
    bullets: list[Bullet]
    tech_stack: list[str] = Field(default_factory=list)   # "Python, Streamlit, DuckDB" line of a project
    links: list[str] = Field(default_factory=list)        # as written: "GitHub: https://github.com/..."


class Education(StrictBase):
    id: str
    degree: str
    institution: str
    start: str | None
    end: str | None


class Skill(StrictBase):
    raw: str                      # as written in the CV
    esco_id: str | None           # None means "not mapped yet"
    label: str | None             # the standard name
    evidence_ids: list[str]       # bullets that prove this skill
    category: str | None = None   # the CV's group heading, e.g. "Machine Learning & Deep Learning"


class Certification(StrictBase):
    name: str                     # "Machine Learning"
    issuer: str | None            # "NVIDIA"
    date: str | None              # "2025-08" or "2025"


class CandidateProfile(StrictBase):
    headline: str | None
    summary: str | None
    experiences: list[Experience]
    projects: list[Experience]
    education: list[Education]
    skills: list[Skill]
    certifications: list[Certification]
    parse_confidence: float = Field(ge=0, le=1)   # 0 = unreadable, 1 = perfect

    @field_validator("certifications", mode="before")
    @classmethod
    def plain_strings_are_names(cls, value: object) -> object:
        """An older profile stored certifications as plain strings: keep them as names."""
        if isinstance(value, list):
            return [{"name": item, "issuer": None, "date": None} if isinstance(item, str) else item
                    for item in value]
        return value
