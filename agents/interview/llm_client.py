"""
llm_client.py: the Interview Coach's LLM access, a thin adapter over the shared core/llm.py.

One public function: structured_call(role, schema, system, user).
Tests replace it with a stub, so no test ever calls Groq.

Roles (spec section 6), settings in configs/settings.yaml -> models.interview:
    planner  -> openai/gpt-oss-20b   (fallback openai/gpt-oss-120b), temperature 0.6
    scorer   -> openai/gpt-oss-120b  (fallback qwen/qwen3.8-27b),   temperature 0

Any failure (no key, 429, timeout, bad output on every model) raises LLMUnavailableError;
the agent catches it and uses its plain-code fallback.
"""

from typing import TypeVar

from pydantic import BaseModel

from config import model_ids, model_settings
from core import llm
from core.llm import LLMUnavailableError

__all__ = ["LLMUnavailableError", "ROLES", "structured_call"]

T = TypeVar("T", bound=BaseModel)

ROLES = {
    role: {
        "models": model_ids(cfg),
        "temperature": float(cfg["temperature"]),
        "reasoning_effort": cfg.get("reasoning_effort"),
        "max_tokens": cfg["max_completion_tokens"],
    }
    for role, cfg in model_settings("interview").items()
}


def structured_call(role: str, schema: type[T], system: str, user: str) -> T:
    """One strict structured call. Tries the main model, then the fallback."""
    if role not in ROLES:
        raise ValueError(f"Unknown role '{role}'. Known roles: {list(ROLES)}")

    config = ROLES[role]
    return llm.structured_call(
        schema,
        system,
        user,
        models=config["models"],
        temperature=config["temperature"],
        reasoning_effort=config["reasoning_effort"],
        max_tokens=config["max_tokens"],
        fallback_on="any",
        wrap_errors=True,
        coerce=True,
        user_role="user",
        agent="interview",
    )
