"""
llm.py  —  SHARED: the one place any agent talks to Groq (spec section 6.5).

    build_chat_model(model_id, temperature, reasoning_effort, max_tokens)   a LangChain chat model
    structured_call(schema, system, user, models=[...], ...)    one strict structured call,
                                                                 with a fallback model

Each agent keeps a thin agents/<name>/llm_client.py that reads its model settings from
configs/settings.yaml and calls structured_call() here. Every call logs its token usage
(INFO, logger careercrew.core.llm): prompt, output, and the reasoning part of the output. Unit tests replace the agent's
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

FallbackOn = Literal["any", "transient"]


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


def build_chat_model(
    model_id: str, temperature: float, reasoning_effort: str | None = None, max_tokens: int | None = None,
) -> Any:
    """A Groq chat model through LangChain. reasoning_effort is sent only where supported.
    max_tokens caps the output INCLUDING the reasoning tokens (Groq max_completion_tokens)."""
    from langchain.chat_models import init_chat_model   # lazy: tests never need it

    load_env()
    options: dict[str, Any] = {"temperature": temperature}
    if reasoning_effort and supports_reasoning_effort(model_id):
        options["reasoning_effort"] = reasoning_effort
    if max_tokens:
        options["max_tokens"] = max_tokens
    return init_chat_model(f"groq:{model_id}", **options)


def is_rate_limited(error: Exception) -> bool:
    return "429" in str(error) or "RateLimit" in type(error).__name__


def is_bad_output(error: Exception) -> bool:
    """Groq 400 json_validate_failed: the model ran out of output tokens (often a reasoning or
    repetition loop) or broke the schema. Another try, on another model, usually works."""
    return "json_validate_failed" in str(error)


def is_transient(error: Exception) -> bool:
    return is_rate_limited(error) or is_bad_output(error)


def _log_usage(agent: str, model_id: str, raw: Any, max_tokens: int | None) -> None:
    usage = getattr(raw, "usage_metadata", None) or {}
    if not usage:
        return
    reasoning = (usage.get("output_token_details") or {}).get("reasoning", 0)
    logger.info("%s %s: prompt %s, output %s (reasoning %s), max %s",
                agent or "llm", model_id, usage.get("input_tokens"), usage.get("output_tokens"),
                reasoning, max_tokens or "default")


def structured_call(
    schema: type[T],
    system: str,
    user: str,
    *,
    models: list[str],
    temperature: float,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    fallback_on: FallbackOn = "any",
    wrap_errors: bool = True,
    coerce: bool = True,
    user_role: Literal["user", "human"] = "user",
    agent: str = "",
) -> T:
    """One strict structured call. Tries models[0], then the next model, and so on.

    fallback_on  "any": move to the next model after any error (429, timeout, bad output).
                 "transient": move on only after a 429 or a json_validate_failed 400 (bad or
                 truncated output); any other error is raised at once.
    max_tokens   output cap incl. reasoning. Groq counts prompt + max_tokens against the
                 per-minute token limit (8,000 on the free tier), so keep it moderate.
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
            model = build_chat_model(model_id, temperature, reasoning_effort, max_tokens).with_structured_output(
                schema, method="json_schema", strict=True, include_raw=True
            )
            answer = model.invoke([("system", system), (user_role, user)])
            _log_usage(agent, model_id, answer.get("raw"), max_tokens)
            if answer.get("parsing_error") is not None:
                raise answer["parsing_error"]
            result = answer.get("parsed")
            if result is None:
                raise ValueError(f"{model_id} returned no structured answer")
            if coerce and not isinstance(result, schema):
                result = schema.model_validate(result)
            return result
        except Exception as error:   # noqa: BLE001
            errors.append(f"{model_id}: {type(error).__name__}: {error}")
            give_up = is_last or (fallback_on == "transient" and not is_transient(error))
            if give_up:
                if wrap_errors:
                    raise LLMUnavailableError("; ".join(errors)) from error
                raise
            logger.warning("%s: model %s failed, trying %s", agent or "llm", model_id, models[position + 1])

    raise RuntimeError("unreachable")
