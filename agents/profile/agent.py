"""
agent.py  —  Agent 2: Profile Agent (owner: Member 2).

    state["cv_text"]  ->  {"profile": CandidateProfile, "events": [...]}

Like every agent it returns ONLY the state keys it owns (graph/state.py): `profile` and `events`.

Pipeline (spec section 4):
  1. clean the text and make sure no contact data is left in it (defense in depth)
  2. detect_sections -> plan_chunks (every LLM call stays far below 6,000 tokens)
  3. one strict structured call per chunk
  4. grounding: drop anything that is not in the CV text (zero fabrication)
  5. coverage self-check: the fields must cover >= 90% of the CV words, otherwise the weak
     chunk is extracted once more, with the missed lines pointed out
  6. merge, normalize skills, assign ids, link each skill to the bullets that prove it
  7. parse_confidence (the Supervisor asks the user below min_parse_confidence)

What is a bug and what is a problem with the CV (same rule as agents/supervisor/checks.py):
  * missing cv_text in the state, or no GROQ_API_KEY      -> RAISE (our bug / our setup)
  * every LLM call failed                                  -> RAISE ProfileExtractionError
  * a CV we cannot make sense of (no readable sections)    -> RETURN an empty profile with
    parse_confidence 0, so the Supervisor asks the user.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.profile import grounding, llm_client
from agents.profile.builder import build_candidate_profile, merge_extractions, skill_names
from agents.profile.chunking import DEFAULT_MAX_CHARS, Chunk, plan_chunks
from agents.profile.llm_schemas import ProfileExtractionOut
from agents.profile.settings import MIN_PARSE_CONFIDENCE, SETTINGS
from agents.profile.textprep import clean_text
from agents.profile.tools import (
    detect_sections,
    find_contact_tokens,
    normalize_skills_safe,
    redact_pii,
    split_contact_block,
)
from core.events import make_event
from core.prompts import read_prompt
from graph.validate import require
from schemas.profile import CandidateProfile

AGENT_NAME = "profile"
MAX_CHUNK_CHARS = DEFAULT_MAX_CHARS
MAX_RETRIES_PER_CHUNK: int = SETTINGS["extraction"]["max_retries_per_chunk"]

logger = logging.getLogger("careercrew.agents.profile")
_PROMPT_DIR = Path(__file__).parent / "prompts"


class ProfileExtractionError(RuntimeError):
    """The CV could not be extracted because every LLM call failed (not the user's fault)."""


# --------------------------------------------------------------------------- prompts


def _fill(template: str, values: dict[str, str]) -> str:
    """Replace {{name}} placeholders in ONE pass, so text inside the CV is never re-processed."""
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], template)


def render_system() -> str:
    """Static instructions first, so Groq prompt caching applies (spec 6.4)."""
    return read_prompt(_PROMPT_DIR, "system.md")


def render_task(chunk: Chunk, retry_lines: list[str] | None = None) -> str:
    retry_block = ""
    if retry_lines:
        lines = "\n".join(f"- {line}" for line in retry_lines)
        retry_block = (
            "\nCorrection: your previous answer missed content. Make sure these CV lines "
            f"end up in the correct field, copied verbatim:\n{lines}\n"
        )
    template = read_prompt(_PROMPT_DIR, "task.md")
    return _fill(template, {
        "kinds": ", ".join(chunk.kinds), "retry_block": retry_block, "cv_chunk": chunk.render()})


# --------------------------------------------------------------------------- run state


@dataclass
class _ChunkResult:
    chunk: Chunk
    out: ProfileExtractionOut | None
    coverage: float


@dataclass
class _Stats:
    tokens: int = 0
    retries: int = 0
    llm_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=lambda: {
        "bullets": 0, "titles": 0, "skills": 0, "other": 0})


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _call_llm(chunk: Chunk, retry_lines: list[str] | None, stats: _Stats) -> ProfileExtractionOut:
    system, user = render_system(), render_task(chunk, retry_lines)
    out = llm_client.structured_call(ProfileExtractionOut, system, user)
    if isinstance(out, dict):
        out = ProfileExtractionOut.model_validate(out)
    stats.tokens += _estimate_tokens(system) + _estimate_tokens(user) + _estimate_tokens(
        out.model_dump_json())
    return out


def _process_chunk(chunk: Chunk, stats: _Stats) -> _ChunkResult:
    best: _ChunkResult | None = None
    retry_lines: list[str] | None = None
    for attempt in range(MAX_RETRIES_PER_CHUNK + 1):
        try:
            raw_out = _call_llm(chunk, retry_lines, stats)
        except llm_client.LLMConfigurationError:
            raise   # our setup is wrong (no key): do not hide it
        except Exception as error:   # noqa: BLE001
            # Never keep the message: validation errors can repeat the CV text.
            stats.llm_errors.append(type(error).__name__)
            break
        out, dropped = grounding.apply_grounding(raw_out, chunk.raw_text)
        for key, value in dropped.items():
            stats.dropped[key] += value
        strings = grounding.extracted_strings(out)
        score = grounding.coverage(chunk.raw_text, strings)
        if best is None or score > best.coverage:
            best = _ChunkResult(chunk, out, score)
        if score >= grounding.COVERAGE_TARGET:
            break
        retry_lines = grounding.uncovered_lines(chunk.raw_text, strings) or None
        if retry_lines is None:
            break
        if attempt < MAX_RETRIES_PER_CHUNK:
            stats.retries += 1
    return best or _ChunkResult(chunk, None, 0.0)


# --------------------------------------------------------------------------- helpers


def _ensure_no_contact(cv_text: str, stats: _Stats) -> str:
    """Defense in depth. Today nobody removes the contact block before the agents run
    (load_cv returns the raw text), so this is the layer that keeps it away from the LLM."""
    text = clean_text(cv_text)
    if find_contact_tokens(text):
        text, _ = split_contact_block(text)   # the contact is discarded here, not stored
        if find_contact_tokens(text):
            text = redact_pii(text)
        stats.warnings.append("contact_found_in_input_and_removed")
    return text


def _overall_coverage(results: list[_ChunkResult]) -> float:
    weights = [max(1, len(grounding.content_tokens(r.chunk.raw_text))) for r in results]
    return sum(r.coverage * w for r, w in zip(results, weights)) / sum(weights)


def _empty_profile() -> CandidateProfile:
    return CandidateProfile(
        headline=None, summary=None, experiences=[], projects=[], education=[],
        skills=[], certifications=[], parse_confidence=0.0,
    )


def _event(message: str, status: str, **data: Any) -> dict[str, Any]:
    """One line for the UI timeline: the team's {"agent", "message"} plus status and data."""
    return make_event(AGENT_NAME, message, status=status, data=data)


# --------------------------------------------------------------------------- entry point


def run(state: dict) -> dict[str, Any]:
    """Profile agent node: ``state["cv_text"]`` -> ``{"profile", "events"}``."""
    started = time.perf_counter()
    stats = _Stats()
    cv_text = require(state, "cv_text", str)
    session_id = state.get("session_id", "")

    text = _ensure_no_contact(cv_text, stats)
    chunks = plan_chunks(detect_sections(text), MAX_CHUNK_CHARS)
    if not chunks:   # a problem with the CV, not with our code: let the Supervisor ask the user
        return {
            "profile": _empty_profile(),
            "events": [_event("No readable CV sections found", "failed",
                              reason="no_extractable_sections", warnings=stats.warnings)],
        }

    results = [_process_chunk(chunk, stats) for chunk in chunks]
    good = [r for r in results if r.out is not None]
    if not good:
        raise ProfileExtractionError(
            f"All {len(results)} LLM call(s) failed ({', '.join(sorted(set(stats.llm_errors)))})")
    failed_fraction = (len(results) - len(good)) / len(results)
    if failed_fraction:
        stats.warnings.append(f"chunks_failed:{len(results) - len(good)}/{len(results)}")

    merged = merge_extractions([r.out for r in good if r.out is not None])
    skills, skill_warning = normalize_skills_safe(skill_names(merged))
    if skill_warning:
        stats.warnings.append(skill_warning)

    # Build once to see what the final profile contains, then set the real confidence.
    profile = build_candidate_profile(merged, skills, parse_confidence=0.0)
    has_work = bool(profile.experiences or profile.projects)
    kept_items = (
        sum(len(e.bullets) for e in [*profile.experiences, *profile.projects])
        + len(profile.education) + len(profile.skills)
    )
    dropped_total = sum(stats.dropped.values())
    coverage_score = _overall_coverage(results)
    confidence = grounding.compute_parse_confidence(
        coverage_score=coverage_score,
        has_experience_or_projects=has_work,
        has_education=bool(profile.education),
        has_skills=bool(profile.skills),
        grounded_ratio=kept_items / (kept_items + dropped_total) if kept_items + dropped_total else 1.0,
        failed_chunk_fraction=failed_fraction,
        extracted_anything=bool(kept_items or profile.headline or profile.summary),
    )
    profile = profile.model_copy(update={"parse_confidence": confidence})

    if coverage_score < grounding.COVERAGE_TARGET:
        stats.warnings.append("coverage_below_target")
    if dropped_total:
        stats.warnings.append("ungrounded_output_removed")
    missing = [name for name, present in (
        ("experience", has_work), ("education", bool(profile.education)),
        ("skills", bool(profile.skills))) if not present]

    duration_ms = int((time.perf_counter() - started) * 1000)
    unclear = confidence < MIN_PARSE_CONFIDENCE
    event = _event(
        f"Profile extracted{' (confidence is low)' if unclear else ''}: "
        f"{len(profile.experiences)} jobs, {len(profile.projects)} projects, "
        f"{len(profile.skills)} skills, confidence {confidence:.2f}",
        "finished",
        parse_confidence=confidence, coverage=round(coverage_score, 3), missing_sections=missing,
        warnings=stats.warnings, chunks=len(chunks), retries=stats.retries,
        dropped=dict(stats.dropped), tokens_estimate=stats.tokens, duration_ms=duration_ms,
    )
    logger.info(
        "profile_agent_done",
        extra={"agent": AGENT_NAME, "session_id": session_id, "confidence": confidence,
               "coverage": round(coverage_score, 3), "chunks": len(chunks),
               "retries": stats.retries, "duration_ms": duration_ms},
    )
    return {"profile": profile, "events": [event]}
