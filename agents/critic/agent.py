"""CareerCrew Critic Agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agents.critic.llm_client import LLMUnavailableError, structured_call
from agents.critic.llm_schemas import ClaimCheckOut, CriticReviewOut
from config import load_yaml
from graph.state import GraphState
from graph.validate import require
from observability.tracing import critic_trace
from schemas.critique import ClaimCheck, Critique
from schemas.job import GapReport, JobAnalysis
from schemas.profile import CandidateProfile
from schemas.resume import TailoredBullet, TailoredResume
from tools.match_score import calculate_match_score

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def _compact(obj: Any) -> dict:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return {}


def extract_profile_facts(profile: CandidateProfile) -> dict[str, str]:
    """Collect every ID-bearing profile fact without exposing unrelated fields."""
    facts: dict[str, str] = {}

    def add_items(items: list[Any]) -> None:
        for item in items:
            item_id = getattr(item, "id", None)
            text = getattr(item, "text", None)
            if item_id and text:
                facts[str(item_id)] = str(text)

    for experience in [*profile.experiences, *profile.projects]:
        add_items(experience.bullets)
    for education in profile.education:
        education_id = str(education.id)
        parts = [education.degree, education.institution]
        facts[education_id] = " ".join(part for part in parts if part)
    for skill in profile.skills:
        label = skill.label or skill.raw
        if skill.evidence_ids:
            facts[f"skill:{skill.raw}"] = f"{label}; evidence_ids={','.join(skill.evidence_ids)}"
    for index, certification in enumerate(profile.certifications, start=1):
        facts[f"cert:{index}"] = certification
    if profile.headline:
        facts["profile_headline"] = profile.headline
    if profile.summary:
        facts["profile_summary"] = profile.summary
    return facts


def collect_valid_profile_ids(profile: CandidateProfile) -> set[str]:
    valid: set[str] = set()
    valid.update(
        bullet.id
        for item in [*profile.experiences, *profile.projects]
        for bullet in item.bullets
    )
    valid.update(education.id for education in profile.education)
    return valid


def collect_claims(draft: TailoredResume) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    claims.append({
        "location": "summary",
        "bullet_text": draft.summary.text,
        "source_ids": list(draft.summary.source_ids),
    })
    for section_index, section in enumerate(draft.sections):
        for bullet_index, bullet in enumerate(section.bullets):
            claims.append({
                "location": f"{section.title}:{bullet_index}",
                "bullet_text": bullet.text,
                "source_ids": list(bullet.source_ids),
            })
    return claims


_NUMBER_RE = re.compile(
    r"(?<!\w)(?:\d+(?:,\d{3})*(?:\.\d+)?|\d+\s+(?:million|billion|thousand))(?!\w)",
    re.IGNORECASE,
)


def _normalize_numbers(text: str) -> set[str]:
    numbers: set[str] = set()
    for match in _NUMBER_RE.findall(text):
        number = re.sub(r"[,\s]+", "", match.lower())
        number = number.replace("million", "000000").replace("billion", "000000000").replace("thousand", "000")
        numbers.add(number)
    return numbers


def _deterministic_claim_issue(
    claim: dict[str, Any],
    profile: CandidateProfile,
) -> tuple[str | None, str | None]:
    source_ids = claim["source_ids"]
    if not source_ids:
        return "unsupported", "The resume claim has no source_ids."

    valid_ids = collect_valid_profile_ids(profile)
    invalid = [source_id for source_id in source_ids if source_id not in valid_ids]
    if invalid:
        return "unsupported", f"Invalid source_id(s): {', '.join(invalid)}."

    facts = extract_profile_facts(profile)
    source_text = "\n".join(
        facts[source_id]
        for source_id in source_ids
        if source_id in facts
    )
    claim_numbers = _normalize_numbers(claim["bullet_text"])
    source_numbers = _normalize_numbers(source_text)
    unsupported_numbers = claim_numbers - source_numbers
    if unsupported_numbers:
        return "unsupported", "The resume adds an unsupported numerical claim."
    return None, None


def _numbered_feedback(items: list[tuple[str, str]]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for bullet_text, reason in items:
        note = f"{reason} Claim: \"{bullet_text}\""
        if note not in seen:
            seen.add(note)
            unique.append(note)
    return [f"{index}. {note}" for index, note in enumerate(unique, start=1)]


def format_issues(draft: TailoredResume) -> list[str]:
    issues: list[str] = []
    titles = {section.title.strip().lower() for section in draft.sections}
    if not (titles & {"experience", "projects", "education", "skills", "summary"}):
        issues.append("Use recognizable resume headings such as Experience, Projects, Education, or Skills.")
    if not draft.summary.text.strip():
        issues.append("Add a concise executive summary.")
    texts = [draft.summary.text, *(b.text for s in draft.sections for b in s.bullets)]
    if any(re.search(r"\b(i|me|my|mine|we|us|our)\b", text.lower()) for text in texts):
        issues.append("Remove first-person pronouns and use concise action-led wording.")
    if any(not b.source_ids for s in draft.sections for b in s.bullets):
        issues.append("Every resume bullet must retain at least one valid source ID.")
    if not draft.sections:
        issues.append("Add at least one structured resume section.")
    return issues


def run(state: GraphState) -> dict[str, Any]:
    """Graph node: verify the draft and return a Critique."""
    draft = require(state, "draft", TailoredResume)
    profile = require(state, "profile", CandidateProfile)
    job = require(state, "job", JobAnalysis)
    gap = require(state, "gap", GapReport)
    fit_score = require(state, "fit_score", (int, float))
    require(state, "round", int)

    cfg = load_yaml("critic.yaml")["match_score"]
    weights = cfg["weights"]
    pass_threshold = float(cfg["pass_threshold"])
    if not 0 <= pass_threshold <= 100:
        raise ValueError("Critic pass_threshold must be between 0 and 100")

    match_score, breakdown = calculate_match_score(
        profile=profile,
        job=job,
        gap=gap,
        draft=draft,
        fit_score=fit_score,
        weights=weights,
    )
    claims = collect_claims(draft)
    system = (PROMPTS_DIR / "system.md").read_text(encoding="utf-8")
    task = (PROMPTS_DIR / "task.md").read_text(encoding="utf-8")

    replacements = {
        "{{ job_json }}": json.dumps(_compact(job), ensure_ascii=False),
        "{{ gap_json }}": json.dumps(_compact(gap), ensure_ascii=False),
        "{{ profile_json }}": json.dumps(_compact(profile), ensure_ascii=False),
        "{{ claims_json }}": json.dumps(claims, ensure_ascii=False),
    }
    for placeholder, value in replacements.items():
        task = task.replace(placeholder, value)

    model_name = load_yaml("critic.yaml")["model"]["primary"]
    session_id = str(state.get("session_id", ""))
    with critic_trace(session_id, model_name) as trace:
        try:
            review = structured_call(CriticReviewOut, system, task)
        except LLMUnavailableError:
            raise

        trace["input_tokens"] = None
        trace["output_tokens"] = None

    llm_checks = {
        check.bullet_text: check
        for check in review.claim_checks
    }
    claim_checks: list[ClaimCheck] = []
    feedback_items: list[tuple[str, str]] = []

    for claim in claims:
        text = claim["bullet_text"]
        deterministic_verdict, deterministic_reason = _deterministic_claim_issue(claim, profile)
        llm_check = llm_checks.get(text)

        if deterministic_verdict:
            verdict = deterministic_verdict
            reason = deterministic_reason or "No valid evidence supports this claim."
        elif llm_check is None:
            verdict = "unsupported"
            reason = "The Critic did not return a verdict for this resume claim."
        else:
            verdict = llm_check.verdict
            reason = llm_check.reason

        claim_checks.append(ClaimCheck(
            bullet_text=text,
            verdict=verdict,
            reason=reason,
        ))
        if verdict != "supported":
            feedback_items.append((text, reason))

    for issue in format_issues(draft):
        feedback_items.append(("Resume formatting", issue))
    for note in review.writing_quality_notes:
        if note.strip():
            feedback_items.append(("Writing quality", note.strip()))
    for note in review.feedback:
        if note.strip():
            feedback_items.append(("Critic feedback", note.strip()))

    feedback = _numbered_feedback(feedback_items)
    has_unsupported = any(check.verdict == "unsupported" for check in claim_checks)
    passed = not has_unsupported and match_score >= pass_threshold

    critique = Critique(
        match_score=match_score,
        score_breakdown=breakdown,
        claim_checks=claim_checks,
        feedback=feedback,
        passed=passed,
    )
    verdict = "passed" if passed else "requires revision"
    return {
        "critique": critique,
        "events": [{
            "agent": "critic",
            "message": f"Critic review {verdict}: match score {match_score:.1f}/100",
        }],
    }
