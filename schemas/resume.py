"""
resume.py  —  output of the Resume Writer agent (Member 4).

The zero-fabrication rule: every bullet must point to at least one
original bullet in the CandidateProfile (source_ids).

Only the bullet text is written by the LLM. Every header fact (role title, organization,
dates, tech stack, links, education, skills, certifications) is copied from the profile by
code (agents/writer/agent.py:assemble_resume).

Draft bullet ids ("summary", "role_0_b_1", "project_2_b_0") are made in ONE place,
TailoredResume.bullet_items(): the Writer's repair loop and the Critic both use it.
"""

from pydantic import Field, field_validator

from schemas.base import StrictBase
from schemas.profile import Certification, Education


class TailoredBullet(StrictBase):
    text: str
    source_ids: list[str]

    @field_validator("source_ids")
    @classmethod
    def must_have_a_source(cls, source_ids: list[str]) -> list[str]:
        # Checked in Python, not with min_length, because Groq's strict mode
        # does not support size limits (spec, section 9.4).
        if not source_ids:
            raise ValueError("every tailored bullet needs at least one source_id")
        return source_ids


class TailoredRole(StrictBase):
    source_id: str                             # the profile experience id, e.g. "exp1"
    title: str
    organization: str
    date_range: str | None                     # "Sep 2026 – Present"
    bullets: list[TailoredBullet]


class TailoredProject(StrictBase):
    source_id: str                             # the profile project id, e.g. "proj1"
    title: str
    organization: str | None                   # "Individual Project", "Team Project"
    date_range: str | None
    tech_stack: list[str]
    links: list[str]                           # as written in the CV: "GitHub: https://..."
    bullets: list[TailoredBullet]


class SkillGroup(StrictBase):
    category: str | None                       # None: the CV had no category headings
    skills: list[str]


class TailoredResume(StrictBase):
    version: int                               # 1, 2, 3: one per writer round
    headline: str | None
    summary: TailoredBullet
    experience: list[TailoredRole]
    projects: list[TailoredProject]
    education: list[Education] = Field(default_factory=list)
    technical_skills: list[SkillGroup] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)

    def bullet_items(self) -> list[tuple[str, TailoredBullet]]:
        """Every tailored bullet with its draft id, in reading order."""
        items: list[tuple[str, TailoredBullet]] = [("summary", self.summary)]
        for kind, entries in (("role", self.experience), ("project", self.projects)):
            for e, entry in enumerate(entries):
                items.extend((f"{kind}_{e}_b_{b}", bullet) for b, bullet in enumerate(entry.bullets))
        return items

    def replace_bullets(self, repaired: dict[str, TailoredBullet]) -> "TailoredResume":
        """A copy with the bullets of the given draft ids replaced (unknown ids are ignored)."""
        def entries(kind: str, items: list) -> list:
            return [
                entry.model_copy(update={"bullets": [
                    repaired.get(f"{kind}_{e}_b_{b}", bullet) for b, bullet in enumerate(entry.bullets)
                ]})
                for e, entry in enumerate(items)
            ]

        return self.model_copy(update={
            "summary": repaired.get("summary", self.summary),
            "experience": entries("role", self.experience),
            "projects": entries("project", self.projects),
        })
