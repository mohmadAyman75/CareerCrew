"""
llm.py  —  SHARED: the one place any agent talks to Groq (spec section 6.5).

    build_chat_model(model_id, temperature, reasoning_effort)   a LangChain chat model
    structured_call(schema, system, user, models=[...], ...)    one strict structured call,
                                                                 with a fallback model

Each agent keeps a thin agents/<name>/llm_client.py that reads its own settings from
configs/<name>.yaml and calls structured_call() here. Unit tests replace the agent's
structured_call, so no test needs a key or the network.

Errors:
    LLMError                    parent of every error raised here
    LLMUnavailableError         no model could answer (an agent may fall back to plain code)
    LLMConfigurationError       OUR setup is wrong (no GROQ_API_KEY). It is a kind of
                                LLMUnavailableError, so "except LLMUnavailableError" also
                                catches it; catch it first if it must not be hidden.
"""

import logging
import os
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from core.env import load_env

logger = logging.getLogger("careercrew.core.llm")
T = TypeVar("T", bound=BaseModel)

FallbackOn = Literal["any", "rate_limit"]


class LLMError(RuntimeError):
    """Parent of every LLM error."""


class LLMUnavailableError(LLMError):
    """Every model for this call failed."""


class LLMConfigurationError(LLMUnavailableError):
    """The LLM cannot be used because of OUR setup (for example a missing key). Not retried."""


def require_groq_key() -> None:
    """Load .env and check the Groq key exists, with a message a human can act on."""
    load_env()
    if not os.environ.get("GROQ_API_KEY"):
        raise LLMConfigurationError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your key "
            "(free: https://console.groq.com/keys)."
        )


def supports_reasoning_effort(model_id: str) -> bool:
    """Only the gpt-oss models accept reasoning_effort; others (e.g. qwen) reject it."""
    return model_id.startswith("openai/gpt-oss")


def build_chat_model(model_id: str, temperature: float, reasoning_effort: str | None = None) -> Any:
    """A Groq chat model through LangChain. reasoning_effort is sent only where supported."""
    from langchain.chat_models import init_chat_model   # lazy: tests never need it

    load_env()
    options: dict[str, Any] = {"temperature": temperature}
    if reasoning_effort and supports_reasoning_effort(model_id):
        options["reasoning_effort"] = reasoning_effort
    return init_chat_model(f"groq:{model_id}", **options)


def is_rate_limited(error: Exception) -> bool:
    return "429" in str(error) or "RateLimit" in type(error).__name__


def structured_call(
    schema: type[T],
    system: str,
    user: str,
    *,
    models: list[str],
    temperature: float,
    reasoning_effort: str | None = None,
    fallback_on: FallbackOn = "any",
    wrap_errors: bool = True,
    coerce: bool = True,
    user_role: Literal["user", "human"] = "user",
    agent: str = "",
) -> T:
    """One strict structured call. Tries models[0], then the next model, and so on.

    fallback_on  "any": move to the next model after any error (429, timeout, bad output).
                 "rate_limit": move on only after a 429; any other error is raised at once.
    wrap_errors  True: when every model failed, raise LLMUnavailableError listing each error.
                 False: re-raise the last model's own exception unchanged.
    coerce       True: turn a dict answer into `schema` (a validation error counts as a failure).
    """
    if not models:
        raise ValueError("structured_call() needs at least one model id")
    require_groq_key()

    errors: list[str] = []
    for position, model_id in enumerate(models):
        is_last = position == len(models) - 1
        try:
            model = build_chat_model(model_id, temperature, reasoning_effort).with_structured_output(
                schema, method="json_schema", strict=True
            )
            result = model.invoke([("system", system), (user_role, user)])
            if coerce and not isinstance(result, schema):
                result = schema.model_validate(result)
            return result
        except Exception as error:   # noqa: BLE001
            errors.append(f"{model_id}: {type(error).__name__}: {error}")
            give_up = is_last or (fallback_on == "rate_limit" and not is_rate_limited(error))
            if give_up:
                if wrap_errors:
                    raise LLMUnavailableError("; ".join(errors)) from error
                raise
            logger.warning("%s: model %s failed, trying %s", agent or "llm", model_id, models[position + 1])

    raise RuntimeError("unreachable")
