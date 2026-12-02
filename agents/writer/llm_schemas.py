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
        description="The bullet point text formulated with Google X-Y-Z active framing."
    )
    source_ids: list[str] = Field(
        description="List of raw bullet IDs from candidate profile serving as factual basis."
    )


class WriterSectionOut(StrictBase):
    """A section of the tailored resume (e.g., Experience, Projects, Education)."""

    title: str = Field(
        description="Section heading, e.g., 'Experience', 'Projects', or 'Education'."
    )
    bullets: list[WriterBulletOut] = Field(
        description="Tailored bullet points belonging to this section."
    )


class WriterResumeOut(StrictBase):
    """Complete tailored resume draft returned by the Groq LLM."""

    version: int = Field(description="Schema or iteration version number.")
    summary: WriterBulletOut = Field(
        description="Tailored executive summary with explicit source_ids grounding."
    )
    sections: list[WriterSectionOut] = Field(
        description="List of tailored sections (Experience, Projects, Education, etc.)."
    )


class RepairedBullet(StrictBase):
    """Repaired bullet returned by the LLM during critic delta-repair loops."""

    bullet_id: str = Field(
        description="Target bullet identifier being repaired (e.g., 'summary' or 'sec_0_b_1')."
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
