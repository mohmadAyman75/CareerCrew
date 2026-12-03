"""
llm_client.py: the Resume Writer's LLM access, a thin adapter over the shared core/llm.py.

One public function: structured_call(schema, system, user).
Tests replace `agents.writer.agent.structured_call` with a stub, so no test ever calls Groq.

Model settings: configs/settings.yaml -> models.writer. With fallback: null there is one model:
the error is raised unchanged. A fallback is tried only after a 429 or a bad/truncated JSON answer.
A missing GROQ_API_KEY raises LLMConfigurationError (core.llm.require_groq_key).
"""

from typing import TypeVar

from pydantic import BaseModel

from config import model_ids, model_settings
from core import llm
from core.llm import LLMConfigurationError

__all__ = ["LLMConfigurationError", "structured_call"]

T = TypeVar("T", bound=BaseModel)

MODEL = model_settings("writer")


def structured_call(schema: type[T], system: str, user: str) -> T:
    """One strict structured call. Returns an instance of `schema`."""
    return llm.structured_call(
        schema,
        system,
        user,
        models=model_ids(MODEL),
        temperature=float(MODEL["temperature"]),
        reasoning_effort=MODEL.get("reasoning_effort"),
        max_tokens=MODEL["max_completion_tokens"],
        fallback_on="transient",
        wrap_errors=False,
        coerce=True,
        user_role="user",
        agent="writer",
    )
