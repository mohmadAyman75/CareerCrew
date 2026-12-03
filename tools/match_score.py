"""Deterministic Match Score engine for the Critic Agent.

The default weights in configs/critic.yaml are provisional and must be approved
by the project team before being described as production methodology.
skill_coverage() is shared with graph/fit_check.py; partial credit comes from configs/skills.yaml.
"""

from __future__ import annotations

import re

from config import load_yaml

from schemas.job import GapReport, JobAnalysis, SkillRequirement
from schemas.profile import CandidateProfile
from schemas.resume import TailoredResume
from tools.skill_normalizer import PARTIAL_CREDIT, normalize_text

DIMENSIONS = ("must", "nice", "semantic", "seniority", "format")
STANDARD_HEADINGS = frozenset({"experience", "projects", "education", "skills", "certifications"})


def has_standard_heading(draft: TailoredResume, headings: frozenset[str] = STANDARD_HEADINGS) -> bool:
    """True if any section title contains a standard heading word ("Professional Experience")."""
    words = {word for section in draft.sections for word in _normalized(section.title).split()}
    return bool(words & headings)


def _normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9+#]+", " ", text.lower()).strip()


def _tokens(text: str) -> set[str]:
    return {token for token in _normalized(text).split() if len(token) > 1}


def _require_weights(weights: dict) -> dict[str, float]:
    if not isinstance(weights, dict):
        raise TypeError("Match Score weights must be a mapping")
    missing = [name for name in DIMENSIONS if name not in weights]
    if missing:
        raise ValueError(f"Missing Match Score weights: {missing}")
    result: dict[str, float] = {}
    for name in DIMENSIONS:
        value = weights[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Match Score weight '{name}' must be numeric")
        value = float(value)
        if value < 0:
            raise ValueError(f"Match Score weight '{name}' cannot be negative")
        result[name] = value
    total = sum(result.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Match Score weights must sum to 1.0, got {total}")
    return result


def skill_groups(job: JobAnalysis) -> dict[str, list[SkillRequirement]]:
    """{"must": must-haves, "nice": nice-to-haves + implied}: the two groups both scores weigh."""
    return {
        "must": [r for r in job.requirements if r.importance == "must"],
        "nice": [r for r in job.requirements if r.importance != "must"],
    }


def skill_coverage(
    requirements: list[SkillRequirement], gap: GapReport, partial_credit: float = PARTIAL_CREDIT,
) -> float | None:
    """Share of the requirements the gap report covers (0 to 1): matched = 1, partial = partial_credit.

    None when there are no requirements: the caller decides what an empty group is worth.
    Names are compared after normalize_text, so "Scikit-Learn" in the gap still finds "scikit-learn".
    """
    if not requirements:
        return None
    matched = {normalize_text(name) for name in gap.matched}
    partial = {normalize_text(name) for name in gap.partial}
    hits = 0.0
    for requirement in requirements:
        name = normalize_text(requirement.label or requirement.raw)
        if name in matched:
            hits += 1.0
        elif name in partial:
            hits += partial_credit
    return hits / len(requirements)


def _skill_coverage(gap: GapReport, job: JobAnalysis, importance: str) -> float:
    coverage = skill_coverage(skill_groups(job)[importance], gap)
    return 100.0 if coverage is None else 100.0 * coverage


def _semantic_score(draft: TailoredResume, job: JobAnalysis) -> float:
    draft_text = draft.summary.text
    draft_text += "\n" + "\n".join(
        bullet.text
        for section in draft.sections
        for bullet in section.bullets
    )
    job_text = "\n".join([
        job.title,
        *job.responsibilities,
        *(requirement.label or requirement.raw for requirement in job.requirements),
    ])
    draft_tokens = _tokens(draft_text)
    job_tokens = _tokens(job_text)
    if not job_tokens:
        return 100.0
    overlap = draft_tokens & job_tokens
    coverage = len(overlap) / len(job_tokens)
    # Resume wording is naturally shorter than a full job description.
    # Scale raw keyword coverage while retaining a hard 100-point ceiling.
    return min(100.0, coverage * 165.0)


_SENIORITY_LEVEL = {"intern": 0, "junior": 1, "mid": 2, "senior": 3, "lead": 4}


def _profile_seniority(profile: CandidateProfile) -> int | None:
    titles = [
        experience.title
        for experience in [*profile.experiences, *profile.projects]
        if experience.title
    ]
    if profile.headline:
        titles.append(profile.headline)
    text = _normalized(" ".join(titles))
    for rank_name in ("lead", "senior", "mid", "junior", "intern"):
        if rank_name in text:
            return _SENIORITY_LEVEL[rank_name]
    if len(profile.experiences) >= 3:
        return _SENIORITY_LEVEL["mid"]
    if profile.experiences:
        return _SENIORITY_LEVEL["junior"]
    return None


def _seniority_score(profile: CandidateProfile, job: JobAnalysis) -> float:
    profile_level = _profile_seniority(profile)
    if profile_level is None:
        return 50.0
    job_level = _SENIORITY_LEVEL[job.seniority]
    difference = abs(profile_level - job_level)
    return {0: 100.0, 1: 75.0, 2: 50.0}.get(difference, 25.0)


def _format_score(draft: TailoredResume) -> float:
    issues = 0
    sections = [draft.summary.text, *(bullet.text for s in draft.sections for bullet in s.bullets)]
    if not has_standard_heading(draft):
        issues += 1
    if not draft.sections:
        issues += 1
    if any(re.search(r"\b(i|me|my|mine|we|us|our)\b", text.lower()) for text in sections):
        issues += 1
    if any(not bullet.text.strip() for s in draft.sections for bullet in s.bullets):
        issues += 1
    if not draft.summary.text.strip():
        issues += 1
    return max(0.0, 100.0 - issues * 20.0)


def calculate_match_score(
    profile: CandidateProfile,
    job: JobAnalysis,
    gap: GapReport,
    draft: TailoredResume,
    fit_score: float | None = None,
    weights: dict | None = None,
) -> tuple[float, dict[str, float]]:
    """Return (final_score, breakdown) using reproducible deterministic rules."""
    del fit_score  # Kept in the public signature for GraphState compatibility.
    if not isinstance(profile, CandidateProfile):
        raise TypeError("profile must be a CandidateProfile")
    if not isinstance(job, JobAnalysis):
        raise TypeError("job must be a JobAnalysis")
    if not isinstance(gap, GapReport):
        raise TypeError("gap must be a GapReport")
    if not isinstance(draft, TailoredResume):
        raise TypeError("draft must be a TailoredResume")

    if weights is None:
        weights = load_yaml("critic.yaml")["match_score"]["weights"]
    validated = _require_weights(weights)
    breakdown = {
        "must": round(_skill_coverage(gap, job, "must"), 2),
        "nice": round(_skill_coverage(gap, job, "nice"), 2),
        "semantic": round(_semantic_score(draft, job), 2),
        "seniority": round(_seniority_score(profile, job), 2),
        "format": round(_format_score(draft), 2),
    }
    final = 100.0 * sum(
        (breakdown[name] / 100.0) * validated[name]
        for name in DIMENSIONS
    )
    return round(max(0.0, min(100.0, final)), 2), breakdown
