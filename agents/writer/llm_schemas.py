"""Strict-safe output schemas for the Resume Writer LLM calls.

Rules (spec section 9.4):
- Inherit from StrictBase (extra="forbid").
- No dynamic dict fields.
- No field-level size limits (min_length, max_length, minItems).
- No default values on structured output fields.
"""

from __future__ import annotations

from pydantic import Field

from schemas.base import StrictBase


class WriterBulletOut(StrictBase):
    """A single tailored resume bullet point with deterministic provenance tracking."""

    text: str = Field(
        description="One impact-first bullet: action verb + what + how + result. Never starts with 'Accomplished'."
    )
    source_ids: list[str] = Field(
        description="List of raw bullet IDs from candidate profile serving as factual basis."
    )


class WriterEntryOut(StrictBase):
    """The tailored bullets of ONE role or project. Its header (title, dates, tech stack)
    is copied from the profile by code, so the LLM only names the entry by its id."""

    entry_id: str = Field(
        description="The profile id of the role or project, e.g. 'exp1' or 'proj2'."
    )
    bullets: list[WriterBulletOut] = Field(
        description="Tailored bullets for this entry, most relevant to the job first."
    )


class WriterResumeOut(StrictBase):
    """Complete tailored resume draft returned by the Groq LLM."""

    summary: WriterBulletOut = Field(
        description="Tailored executive summary with explicit source_ids grounding."
    )
    experience: list[WriterEntryOut] = Field(
        description="One item per work-experience role of the profile (every exp id)."
    )
    projects: list[WriterEntryOut] = Field(
        description="The projects most relevant to the job, best first (proj ids)."
    )


class RepairedBullet(StrictBase):
    """Repaired bullet returned by the LLM during critic delta-repair loops."""

    bullet_id: str = Field(
        description="Target bullet identifier being repaired (e.g., 'summary' or 'role_0_b_1')."
    )
    text: str = Field(
        description="Repaired bullet text adhering strictly to source facts and critique."
    )
    source_ids: list[str] = Field(
        description="List of verified profile bullet IDs supporting this repaired bullet."
    )


class DeltaRepairOutput(StrictBase):
    """Structured LLM output for surgical repair of critic-rejected bullets."""

    repaired_bullets: list[RepairedBullet] = Field(
        description="List of surgically repaired bullets mapped to their identifiers."
    )
