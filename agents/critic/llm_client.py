"""
llm_client.py: the Critic's LLM access, a thin adapter over the shared core/llm.py.

One public function: structured_call(schema, system, user).
Settings: configs/critic.yaml -> model (primary, fallback, temperature, reasoning_effort).
Tests replace agents.critic.agent.structured_call, so no test ever calls Groq.

Any failure (no key, 429, timeout, bad output on every model) raises LLMUnavailableError;
the agent catches it and returns a code-only review (see agent.py).
"""

from typing import TypeVar

from pydantic import BaseModel

from config import load_yaml
from core import llm
from core.llm import LLMUnavailableError

__all__ = ["LLMUnavailableError", "MODEL", "structured_call"]

T = TypeVar("T", bound=BaseModel)

MODEL = load_yaml("critic.yaml")["model"]


def structured_call(schema: type[T], system: str, user: str) -> T:
    """One strict structured call. Tries the primary model, then the fallback."""
    return llm.structured_call(
        schema,
        system,
        user,
        models=[MODEL["primary"], MODEL["fallback"]],
        temperature=float(MODEL["temperature"]),
        reasoning_effort=MODEL.get("reasoning_effort"),
        fallback_on="any",
        wrap_errors=True,
        coerce=True,
        user_role="user",
        agent="critic",
    )
