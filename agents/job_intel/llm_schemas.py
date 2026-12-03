"""
llm_schemas.py: what the Job Intelligence LLM call must return (Groq strict mode).

The agent turns JobAnalysisOut into schemas.job.JobAnalysis. esco_id is not asked from the
LLM (ids come from code, never the model), and "implied" importance is code-only.
"""

from typing import Literal

from pydantic import Field

from schemas.base import StrictBase


class RequirementOut(StrictBase):
    raw: str = Field(description="The words of the post that name the skill, copied exactly.")
    label: str = Field(description="Short standard skill name, e.g. 'Python', 'Scikit-learn', 'A/B testing'.")
    importance: Literal["must", "nice"]


class JobAnalysisOut(StrictBase):
    is_valid_job_post: bool
    title: str
    seniority: Literal["intern", "junior", "mid", "senior", "lead"]
    min_years: int | None
    requirements: list[RequirementOut]
    responsibilities: list[str]
