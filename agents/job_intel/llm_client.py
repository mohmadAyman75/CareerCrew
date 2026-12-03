"""
llm_client.py: the Job Intelligence agent's LLM access, a thin adapter over core/llm.py.

One public function: structured_call(schema, system, user).
Settings: configs/settings.yaml -> models.job_intel. Tests replace agents.job_intel.agent.structured_call,
so no test ever calls Groq.

Every model failing raises LLMUnavailableError (no key: LLMConfigurationError). The agent does
not catch it: without the LLM there is no job analysis, so the API must catch it.
"""

from typing import TypeVar

from pydantic import BaseModel

from config import model_ids, model_settings
from core import llm
from core.llm import LLMUnavailableError

__all__ = ["LLMUnavailableError", "MODEL", "structured_call"]

T = TypeVar("T", bound=BaseModel)

MODEL = model_settings("job_intel")


def structured_call(schema: type[T], system: str, user: str) -> T:
    """One strict structured call. Tries the primary model, then the fallback."""
    return llm.structured_call(
        schema,
        system,
        user,
        models=model_ids(MODEL),
        temperature=float(MODEL["temperature"]),
        reasoning_effort=MODEL.get("reasoning_effort"),
        max_tokens=MODEL["max_completion_tokens"],
        fallback_on="any",
        wrap_errors=True,
        coerce=True,
        user_role="user",
        agent="job_intel",
    )
