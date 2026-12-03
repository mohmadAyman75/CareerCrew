"""
llm_client.py: the Resume Writer's LLM access, a thin adapter over the shared core/llm.py.

One public function: structured_call(schema, system, user).
Tests replace `agents.writer.agent.structured_call` with a stub, so no test ever calls Groq.

Model settings: configs/writer.yaml -> model. There is one model and no fallback:
a 429 or any other error is raised unchanged, the same as before this adapter existed.
A missing GROQ_API_KEY raises LLMConfigurationError (core.llm.require_groq_key).
"""

from typing import TypeVar

from pydantic import BaseModel

from config import load_yaml
from core import llm
from core.llm import LLMConfigurationError

__all__ = ["LLMConfigurationError", "structured_call"]

T = TypeVar("T", bound=BaseModel)

MODEL = load_yaml("writer.yaml")["model"]


def structured_call(schema: type[T], system: str, user: str) -> T:
    """One strict structured call. Returns an instance of `schema`."""
    return llm.structured_call(
        schema,
        system,
        user,
        models=[MODEL["primary"]],
        temperature=float(MODEL["temperature"]),
        reasoning_effort=MODEL.get("reasoning_effort"),
        fallback_on="rate_limit",
        wrap_errors=False,
        coerce=True,
        user_role="user",
        agent="writer",
    )
