"""
agent.py: the Job Intelligence Agent (Member 3). Graph node: run(state) -> {"job", "events"}.

    1. compact_job_text     tidy whitespace; a post longer than max_chars first loses its
                            boilerplate sections (benefits, about us, how to apply), then is cut
    2. One LLM call         JobAnalysisOut: validity, title, seniority, min_years,
                            requirements (raw, label, must|nice), responsibilities
    3. Code checks          a requirement whose words are not in the post is dropped, duplicate
                            skills merge (must wins), min_years outside 0..max_min_years -> None.
                            esco_id stays None until tools/skill_normalizer.py exists

It runs in parallel with the Profile agent, so it never sees the profile: the gap report is
built later by graph/fit_check.py. Settings: configs/job_intel.yaml.

Failure: an LLM error is not caught (LLMUnavailableError / LLMConfigurationError reach the API).
A text that is not a job post is not an error: is_valid_job_post=False, and the Supervisor asks
the user for the real post.
"""

import re
from pathlib import Path
from typing import Any

from agents.job_intel.llm_client import structured_call
from agents.job_intel.llm_schemas import JobAnalysisOut, RequirementOut
from config import load_yaml
from core.events import make_event
from core.prompts import read_prompt
from graph.validate import require
from schemas.job import JobAnalysis, SkillRequirement

AGENT_NAME = "job_intel"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

SETTINGS = load_yaml("job_intel.yaml")
MAX_CHARS: int = SETTINGS["text"]["max_chars"]
SKIP_HEADINGS: list[str] = SETTINGS["text"]["skip_headings"]
GROUNDING: float = SETTINGS["grounding"]["requirement"]
MAX_MIN_YEARS: int = SETTINGS["max_min_years"]

_WORD_RE = re.compile(r"[a-z0-9+#]+")


# ---------------- 1. Text ----------------

def _is_heading(line: str) -> bool:
    """A short line that is not a bullet and not a sentence ("What We Offer", "Benefits:")."""
    return len(line) <= 60 and not line.startswith(("-", "*", "•")) and not line.endswith((".", ",", ";"))


def compact_job_text(
    text: str, max_chars: int = MAX_CHARS, skip_headings: list[str] = SKIP_HEADINGS,
) -> tuple[str, list[str]]:
    """Return (text that fits max_chars, warnings). A short post only loses blank space."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    compact = "\n".join(lines)
    if len(compact) <= max_chars:
        return compact, []

    warnings: list[str] = []
    kept: list[str] = []
    skipping = False
    for line in lines:
        if _is_heading(line):
            skipping = any(heading in line.lower() for heading in skip_headings)
        if not skipping:
            kept.append(line)
    if len(kept) < len(lines):
        warnings.append("dropped_boilerplate_sections")

    compact = "\n".join(kept)
    if len(compact) > max_chars:
        compact = compact[:max_chars].rsplit("\n", 1)[0]
        warnings.append("truncated")
    return compact, warnings


def build_prompts(job_text: str) -> tuple[str, str]:
    """Static rules first (prompt caching), the post last."""
    system = read_prompt(PROMPTS_DIR, "system.md")
    task = read_prompt(PROMPTS_DIR, "task.md").replace("{{job_text}}", job_text)
    return system, task


# ---------------- 3. Code checks ----------------

def _words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def is_grounded(raw: str, post_words: set[str], threshold: float = GROUNDING) -> bool:
    """True if at least `threshold` of the requirement's words appear in the post."""
    words = _words(raw)
    return bool(words) and len(words & post_words) / len(words) >= threshold


def to_requirements(items: list[RequirementOut], post: str) -> tuple[list[SkillRequirement], list[str]]:
    """Grounded, de-duplicated requirements, plus the raw text of the dropped ones."""
    post_words = _words(post)
    merged: dict[str, SkillRequirement] = {}
    dropped: list[str] = []
    for item in items:
        raw = item.raw.strip()
        label = item.label.strip() or None
        if not is_grounded(raw, post_words):
            dropped.append(raw)
            continue
        key = (label or raw).lower()
        old = merged.get(key)
        if old is None or (old.importance != "must" and item.importance == "must"):
            merged[key] = SkillRequirement(raw=raw, esco_id=None, label=label, importance=item.importance)
    return list(merged.values()), dropped


def clean_min_years(value: int | None) -> int | None:
    return value if value is not None and 0 <= value <= MAX_MIN_YEARS else None


def clean_lines(lines: list[str]) -> list[str]:
    """Strip, drop empty lines and exact duplicates, keep the order."""
    return list(dict.fromkeys(line.strip() for line in lines if line.strip()))


# ---------------- Node ----------------

def run(state: dict) -> dict[str, Any]:
    """Graph node: job_text -> JobAnalysis."""
    job_text = require(state, "job_text", str)

    post, warnings = compact_job_text(job_text)
    out = structured_call(JobAnalysisOut, *build_prompts(post))

    requirements, dropped = to_requirements(out.requirements, post)
    job = JobAnalysis(
        is_valid_job_post=out.is_valid_job_post,
        title=out.title.strip(),
        seniority=out.seniority,
        min_years=clean_min_years(out.min_years),
        requirements=requirements,
        responsibilities=clean_lines(out.responsibilities),
    )
    if job.is_valid_job_post and not requirements:
        warnings.append("no_requirements")

    must = sum(r.importance == "must" for r in requirements)
    if job.is_valid_job_post:
        message = (f"Job analyzed: {job.title} ({job.seniority}), "
                   f"{must} must-have and {len(requirements) - must} nice-to-have skills")
    else:
        message = "The text does not look like a job post"
    return {
        "job": job,
        "events": [make_event(
            AGENT_NAME,
            message,
            status="finished" if job.is_valid_job_post else "failed",
            data={
                "requirements": len(requirements),
                "must": must,
                "dropped_ungrounded": dropped,
                "warnings": warnings,
            },
        )],
    }
