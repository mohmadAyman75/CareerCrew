"""Tests for core/ (llm, events, prompts). No key, no network: init_chat_model is stubbed."""

import pytest

from tests.fakes import event as fakes_event
from agents.interview import llm_client as interview_llm
from agents.interview.agent import _event as interview_event
from agents.profile import llm_client as profile_llm
from agents.profile.agent import _event as profile_event
from agents.supervisor.actions import event as supervisor_event
from core import env, llm
from core.events import make_event
from core.prompts import read_prompt
from schemas.base import StrictBase


class Answer(StrictBase):
    text: str


class RateLimitError(Exception):
    pass


class FakeGroq:
    """Stands in for init_chat_model. `behavior[model_id]` is a value to return or an error to raise."""

    def __init__(self, behavior: dict):
        self.behavior = behavior
        self.built: list[tuple[str, dict]] = []
        self.messages: list = []

    def __call__(self, name: str, **options):
        model_id = name.removeprefix("groq:")
        self.built.append((model_id, options))
        outcome = self.behavior[model_id]
        fake = self

        class Structured:
            def invoke(self, messages):
                fake.messages.append(messages)
                if isinstance(outcome, Exception):
                    raise outcome
                return {"raw": None, "parsed": outcome, "parsing_error": None}

        class Model:
            def with_structured_output(self, schema, method, strict, include_raw):
                assert (method, strict, include_raw) == ("json_schema", True, True)
                return Structured()

        return Model()


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setattr(env, "_loaded", True)          # never read the real .env
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def install(behavior: dict) -> FakeGroq:
        fake = FakeGroq(behavior)
        monkeypatch.setattr("langchain.chat_models.init_chat_model", fake)
        return fake

    return install


def call(**overrides):
    options = {"models": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"], "temperature": 0.0}
    return llm.structured_call(Answer, "sys", "usr", **{**options, **overrides})


# ---------------- core/llm.py ----------------

def test_missing_key_is_a_configuration_error_and_also_unavailable(monkeypatch):
    monkeypatch.setattr(env, "_loaded", True)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm.LLMConfigurationError, match="GROQ_API_KEY"):
        call()
    assert issubclass(llm.LLMConfigurationError, llm.LLMUnavailableError)


def test_primary_answer_is_returned(groq):
    fake = groq({"openai/gpt-oss-20b": Answer(text="ok")})
    assert call() == Answer(text="ok")
    assert [m for m, _ in fake.built] == ["openai/gpt-oss-20b"]


def test_fallback_on_any_error(groq):
    fake = groq({"openai/gpt-oss-20b": TimeoutError("slow"), "openai/gpt-oss-120b": Answer(text="ok")})
    assert call(fallback_on="any") == Answer(text="ok")
    assert len(fake.built) == 2


def test_transient_policy_raises_other_errors_at_once(groq):
    fake = groq({"openai/gpt-oss-20b": ValueError("bad"), "openai/gpt-oss-120b": Answer(text="ok")})
    with pytest.raises(ValueError, match="bad"):
        call(fallback_on="transient", wrap_errors=False)
    assert len(fake.built) == 1


def test_transient_policy_moves_on_after_429(groq):
    groq({"openai/gpt-oss-20b": RateLimitError("429"), "openai/gpt-oss-120b": Answer(text="ok")})
    assert call(fallback_on="transient") == Answer(text="ok")


def test_transient_policy_moves_on_after_truncated_json(groq):
    truncated = RuntimeError("Error code: 400 - {'error': {'code': 'json_validate_failed', "
                             "'message': 'max completion tokens reached before generating a valid document'}}")
    groq({"openai/gpt-oss-20b": truncated, "openai/gpt-oss-120b": Answer(text="ok")})
    assert call(fallback_on="transient") == Answer(text="ok")


def test_max_tokens_is_sent_as_the_output_cap(groq):
    fake = groq({"openai/gpt-oss-20b": Answer(text="ok")})
    call(max_tokens=3000)
    assert fake.built[0][1]["max_tokens"] == 3000
    call()
    assert "max_tokens" not in fake.built[1][1]


def test_wrapped_error_lists_every_model(groq):
    groq({"openai/gpt-oss-20b": TimeoutError("a"), "openai/gpt-oss-120b": TimeoutError("b")})
    with pytest.raises(llm.LLMUnavailableError) as info:
        call()
    assert "openai/gpt-oss-20b" in str(info.value) and "openai/gpt-oss-120b" in str(info.value)


def test_coerce_turns_a_dict_into_the_schema(groq):
    groq({"openai/gpt-oss-20b": {"text": "ok"}})
    assert call(coerce=True) == Answer(text="ok")


def test_no_coerce_returns_the_raw_answer(groq):
    groq({"openai/gpt-oss-20b": {"text": "ok"}})
    assert call(coerce=False) == {"text": "ok"}


def test_reasoning_effort_only_for_gpt_oss(groq):
    fake = groq({"openai/gpt-oss-20b": TimeoutError("x"), "qwen/qwen3.8-27b": Answer(text="ok")})
    call(models=["openai/gpt-oss-20b", "qwen/qwen3.8-27b"], reasoning_effort="low")
    assert fake.built[0][1] == {"temperature": 0.0, "reasoning_effort": "low"}
    assert fake.built[1][1] == {"temperature": 0.0}


def test_user_role_is_passed_through(groq):
    fake = groq({"openai/gpt-oss-20b": Answer(text="ok")})
    call(user_role="human")
    assert fake.messages[0] == [("system", "sys"), ("human", "usr")]


# ---------------- agent adapters keep their old behavior ----------------

def test_profile_adapter_falls_back_only_on_transient_errors(groq):
    fake = groq({"openai/gpt-oss-20b": RateLimitError("429"), "openai/gpt-oss-120b": Answer(text="ok")})
    assert profile_llm.structured_call(Answer, "sys", "usr") == Answer(text="ok")
    assert fake.messages[0][1][0] == "human"

    groq({"openai/gpt-oss-20b": ValueError("bad"), "openai/gpt-oss-120b": Answer(text="ok")})
    with pytest.raises(ValueError):      # raw error, so the agent records its type per chunk
        profile_llm.structured_call(Answer, "sys", "usr")


def test_interview_roles_match_the_old_hard_coded_values():
    assert interview_llm.ROLES == {
        "planner": {"models": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
                    "temperature": 0.6, "reasoning_effort": "low", "max_tokens": 3000},
        "scorer": {"models": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
                   "temperature": 0.0, "reasoning_effort": "low", "max_tokens": 3000},
    }


def test_interview_adapter_wraps_every_failure(groq):
    groq({"openai/gpt-oss-20b": TimeoutError("a"), "openai/gpt-oss-120b": TimeoutError("b")})
    with pytest.raises(interview_llm.LLMUnavailableError):
        interview_llm.structured_call("planner", Answer, "sys", "usr")


# ---------------- core/events.py ----------------

def test_every_event_helper_builds_the_same_shape_as_before():
    assert make_event("x", "hi") == {"agent": "x", "message": "hi"}
    assert fakes_event("writer", "hi") == {"agent": "writer", "message": "hi"}
    assert supervisor_event("hi") == {"agent": "supervisor", "message": "hi"}
    assert supervisor_event("hi", agent="user") == {"agent": "user", "message": "hi"}
    assert interview_event("hi") == {"agent": "interview", "message": "hi"}
    assert profile_event("hi", "finished", a=1) == {
        "agent": "profile", "message": "hi", "status": "finished", "data": {"a": 1}}


# ---------------- core/prompts.py ----------------

def test_read_prompt(tmp_path):
    (tmp_path / "system.md").write_text("héllo", encoding="utf-8")
    assert read_prompt(tmp_path, "system.md") == "héllo"
    with pytest.raises(FileNotFoundError, match="missing.md"):
        read_prompt(tmp_path, "missing.md")


# ---------------- config.py: the control panel configs/settings.yaml ----------------

def test_settings_has_every_section_and_every_agent_model():
    from config import load_settings, model_ids, model_settings

    assert set(load_settings("run")) == {"cv_path", "job_path", "interactive_interview", "output_dir", "export_pdf"}
    assert set(load_settings("session")) == {"max_rounds", "min_fit_score", "min_parse_confidence", "critic_pass_threshold"}
    roles = [model_settings(a) for a in ("profile", "job_intel", "writer", "critic")]
    roles += list(model_settings("interview").values())
    for cfg in roles:
        assert {"primary", "fallback", "reasoning_effort", "temperature", "max_completion_tokens"} <= set(cfg)
        assert 0 < cfg["max_completion_tokens"] <= 5000      # prompt + cap must fit 8,000 tokens/minute
        assert model_ids(cfg)[0] == cfg["primary"]


def test_model_ids_skips_an_empty_fallback():
    from config import model_ids

    assert model_ids({"primary": "a", "fallback": None}) == ["a"]
    assert model_ids({"primary": "a", "fallback": "b"}) == ["a", "b"]


def test_unknown_settings_section_or_agent_raises():
    from config import load_settings, model_settings

    with pytest.raises(KeyError, match="nope"):
        load_settings("nope")
    with pytest.raises(KeyError, match="models.nope"):
        model_settings("nope")


@pytest.mark.parametrize("name", ["profile", "job_intel", "writer", "critic", "supervisor"])
def test_moved_values_live_only_in_settings_yaml(name):
    from config import load_yaml

    data = load_yaml(f"{name}.yaml")
    assert "model" not in data and "models" not in data
    assert not {"max_rounds", "min_fit_score", "min_parse_confidence"} & set(data)
    assert "pass_threshold" not in data.get("match_score", {})
