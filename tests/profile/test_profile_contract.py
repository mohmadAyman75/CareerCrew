"""Contract tests: strict-safe LLM schema (spec 9.4), shared fixture, prompts."""
from __future__ import annotations

import json
import types
import typing
from pathlib import Path

from agents.profile import agent as profile_agent
from agents.profile.chunking import plan_chunks
from agents.profile.llm_schemas import ProfileExtractionOut
from schemas.base import StrictBase
from schemas.profile import CandidateProfile
from tools.cv_sections import detect_sections

TEAM_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "profile.json"


def _walk(model: type, seen: set[type]) -> None:
    if model in seen:
        return
    seen.add(model)
    assert issubclass(model, StrictBase), f"{model.__name__} must inherit StrictBase"
    assert model.model_config.get("extra") == "forbid"
    for name, info in model.model_fields.items():
        assert info.is_required(), f"{model.__name__}.{name} must be required (no default)"
        for tp in _flatten(info.annotation):
            assert tp is not dict and typing.get_origin(tp) is not dict, f"{model.__name__}.{name} is a dict"
            if isinstance(tp, type) and issubclass(tp, StrictBase):
                _walk(tp, seen)


def _flatten(tp):
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType, list):
        for arg in typing.get_args(tp):
            yield from _flatten(arg)
    else:
        yield tp


def test_llm_output_schema_is_strict_safe():
    _walk(ProfileExtractionOut, set())


def test_team_fixture_is_valid_and_has_the_shape_the_agent_produces():
    data = json.loads(TEAM_FIXTURE.read_text(encoding="utf-8"))
    profile = CandidateProfile(**data)
    assert profile.model_dump() == data
    ids = {b.id for e in [*profile.experiences, *profile.projects] for b in e.bullets}
    assert all(i in ids for s in profile.skills for i in s.evidence_ids)
    assert "details" not in data["education"][0]   # the team's Education has no detail lines


def test_rendered_prompts_keep_static_rules_first_and_cv_last():
    from tests.profile.helpers import sample_clean

    chunk = plan_chunks(detect_sections(sample_clean()))[0]
    system, task = profile_agent.render_system(), profile_agent.render_task(chunk)
    assert "Copy, never create" in system and "Bullets are verbatim" in system
    assert "{{" not in system and "{{" not in task
    assert task.rstrip().endswith("</cv_text>") and "Correction" not in task


def test_every_llm_call_fits_the_token_budget():
    """Spec 6.4: <= 6,000 tokens per call. Worst case input here is chunk + prompts."""
    from tests.profile.helpers import sample_clean

    system = profile_agent.render_system()
    for chunk in plan_chunks(detect_sections(sample_clean()), profile_agent.MAX_CHUNK_CHARS):
        prompt_tokens = (len(system) + len(profile_agent.render_task(chunk))) // 4
        assert prompt_tokens + len(chunk.raw_text) // 4 + 500 < 6000  # + output ~ input + reasoning
