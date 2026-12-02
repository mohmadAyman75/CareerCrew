"""
llm_client.py  —  the ONE place the Profile agent talks to Groq.

structured_call() sends one strict structured request (spec section 6.5) and moves to the
fallback model when the primary one is rate limited (429). Unit tests replace this function
with a fake that returns fixture objects, so no test needs a key or the network.

When the team adds a shared llm.py (Member 1), only this file has to change.
"""

import logging
import os
from typing import Any, TypeVar

from pydantic import BaseModel

from agents.profile.settings import SETTINGS

logger = logging.getLogger("careercrew.agents.profile")
T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(RuntimeError):
    """The LLM cannot be used because of OUR setup (for example a missing key). Not retried."""


def _ensure_key() -> None:
    """Load .env and check the Groq key exists, with a message a human can act on."""
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))
    except ImportError:
        pass
    if not os.environ.get("GROQ_API_KEY"):
        raise LLMConfigurationError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your key "
            "(free: https://console.groq.com/keys)."
        )


def _build_model(use_fallback: bool) -> Any:
    from langchain.chat_models import init_chat_model   # lazy: tests never need it

    cfg = SETTINGS["model"]
    model_id = cfg["fallback"] if use_fallback else cfg["primary"]
    options: dict[str, Any] = {"temperature": cfg["temperature"]}
    if cfg.get("reasoning_effort"):
        options["reasoning_effort"] = cfg["reasoning_effort"]
    return init_chat_model(f"groq:{model_id}", **options)


def _is_rate_limited(error: Exception) -> bool:
    return "429" in str(error) or "RateLimit" in type(error).__name__


def structured_call(schema: type[T], system: str, user: str) -> T:
    """One strict structured call. Returns an instance of `schema`."""
    _ensure_key()
    for use_fallback in (False, True):
        try:
            model = _build_model(use_fallback).with_structured_output(
                schema, method="json_schema", strict=True
            )
            return model.invoke([("system", system), ("human", user)])
        except Exception as error:   # noqa: BLE001
            if use_fallback or not _is_rate_limited(error):
                raise
            logger.warning("profile: primary model rate limited, trying the fallback model")
    raise RuntimeError("unreachable")
