"""
llm_client.py  —  the Profile agent's LLM access: a thin adapter over the shared core/llm.py.

structured_call() sends one strict structured request (spec section 6.5) and moves to the
fallback model only when the primary one is rate limited (429); any other error is raised
unchanged so the agent can record it per chunk. Unit tests replace this function with a fake
that returns fixture objects, so no test needs a key or the network.

Model settings: configs/profile.yaml -> model.
"""

from typing import TypeVar

from pydantic import BaseModel

from agents.profile.settings import SETTINGS
from core import llm
from core.llm import LLMConfigurationError

__all__ = ["LLMConfigurationError", "structured_call"]

T = TypeVar("T", bound=BaseModel)


def structured_call(schema: type[T], system: str, user: str) -> T:
    """One strict structured call. Returns an instance of `schema`."""
    cfg = SETTINGS["model"]
    return llm.structured_call(
        schema,
        system,
        user,
        models=[cfg["primary"], cfg["fallback"]],
        temperature=cfg["temperature"],
        reasoning_effort=cfg.get("reasoning_effort"),
        fallback_on="rate_limit",
        wrap_errors=False,
        coerce=False,
        user_role="human",
        agent="profile",
    )
