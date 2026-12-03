"""Strict structured-output schemas for the Critic Agent."""

from typing import Literal

from pydantic import Field

from schemas.base import StrictBase


class ClaimCheckOut(StrictBase):
    bullet_id: str = Field(description="The claim's bullet_id, copied exactly (summary, sec_0_b_1, ...).")
    bullet_text: str = Field(description="Exact tailored resume text being checked.")
    verdict: Literal["supported", "partial", "unsupported"]
    reason: str = Field(description="Evidence-based explanation tied to profile source IDs.")


class CriticReviewOut(StrictBase):
    claim_checks: list[ClaimCheckOut]
    feedback: list[str] = Field(description="Numbered, actionable Critic feedback.")
    writing_quality_notes: list[str] = Field(
        description="Concise clarity, tone, grammar, and relevance observations."
    )
