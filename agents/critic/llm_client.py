"""LLM access for the Critic Agent."""

import os
from typing import TypeVar

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel

from config import load_yaml

load_dotenv()
T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """The configured Critic models could not provide a structured result."""


def structured_call(schema: type[T], system: str, user: str) -> T:
    if not os.getenv("GROQ_API_KEY"):
        raise LLMUnavailableError("GROQ_API_KEY is not set")

    cfg = load_yaml("critic.yaml")["model"]
    models = [cfg["primary"], cfg["fallback"]]
    errors: list[str] = []
    for model_id in models:
        try:
            kwargs = {
                "temperature": float(cfg["temperature"]),
            }
            if model_id.startswith("openai/gpt-oss"):
                kwargs["reasoning_effort"] = cfg["reasoning_effort"]
            llm = init_chat_model(f"groq:{model_id}", **kwargs)
            result = llm.with_structured_output(
                schema, method="json_schema", strict=True
            ).invoke([("system", system), ("human", user)])
            return result if isinstance(result, schema) else schema.model_validate(result)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{model_id}: {type(exc).__name__}: {exc}")
    raise LLMUnavailableError("; ".join(errors))
