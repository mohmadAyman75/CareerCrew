"""
agent.py: the Critic Agent (Member 5). Graph node: run(state) -> {"critique", "events"}.

    1. Match Score in plain code      tools/match_score.py, weights in configs/critic.yaml
    2. Code checks on every claim     each source_id must exist in the profile, and every
                                      number must appear in the cited source text
    3. One LLM review                 supported / partial / unsupported for every claim, plus notes
    4. Merge                          a code failure is never turned back into "supported"

passed = no unsupported claim AND match_score >= critic_pass_threshold (configs/settings.yaml).

If every model fails (LLMUnavailableError), the review is code-only: claims that pass the
code checks are marked "partial" (not verified) and the event has status "failed".
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from agents.critic.llm_client import MODEL, LLMUnavailableError, structured_call
from agents.critic.llm_schemas import ClaimCheckOut, CriticReviewOut
from config import load_settings, load_yaml
from core.events import make_event
from core.prompts import read_prompt
from graph.validate import require
from observability.tracing import critic_trace
from schemas.critique import NOT_VERIFIED_PREFIX, ClaimCheck, Critique
from schemas.job import GapReport, JobAnalysis
from schemas.profile import CandidateProfile
from schemas.resume import TailoredResume
from tools.match_score import STANDARD_HEADINGS, calculate_match_score, has_standard_heading

AGENT_NAME = "critic"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
logger = logging.getLogger("careercrew.agents.critic")

_SCORE_CONFIG = load_yaml("critic.yaml")["match_score"]
WEIGHTS: dict = _SCORE_CONFIG["weights"]
PASS_THRESHOLD = float(load_settings("session")["critic_pass_threshold"])

NOT_VERIFIED = f"{NOT_VERIFIED_PREFIX} the Critic LLM was unavailable; only the source ids and numbers were checked."


# ---------------- Profile evidence ----------------

def _dates(start: str | None, end: str | None) -> str:
    if not start and not end:
        return ""
    return f" ({start or '?'} - {end or 'present'})"


def extract_profile_facts(profile: CandidateProfile) -> dict[str, str]:
    """Every id the Writer may cite -> its evidence text.

    Same id set as the Writer's check (experiences, projects, their bullets, education).
    A bullet's text carries its parent's title, organization and dates, so a claim may
    repeat them ("at Nile Tech since 2023") without being called invented.
    """
    facts: dict[str, str] = {}
    for item in [*profile.experiences, *profile.projects]:
        context = f"{item.title}, {item.organization}{_dates(item.start, item.end)}"
        facts[item.id] = context
        for bullet in item.bullets:
            facts[bullet.id] = f"{bullet.text} [{context}]"
    for education in profile.education:
        facts[education.id] = (
            f"{education.degree}, {education.institution}{_dates(education.start, education.end)}"
        )
    return facts


def collect_valid_profile_ids(profile: CandidateProfile) -> set[str]:
    return set(extract_profile_facts(profile))


def collect_claims(draft: TailoredResume, facts: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """One claim per tailored bullet. bullet_id uses the Writer's ids (summary, sec_0_b_1).
    With facts, each claim also carries the text of its (valid) cited sources."""
    entries = [("summary", draft.summary)] + [
        (f"sec_{s}_b_{b}", bullet)
        for s, section in enumerate(draft.sections)
        for b, bullet in enumerate(section.bullets)
    ]
    claims: list[dict[str, Any]] = []
    for bullet_id, bullet in entries:
        claim: dict[str, Any] = {
            "bullet_id": bullet_id,
            "bullet_text": bullet.text,
            "source_ids": list(bullet.source_ids),
        }
        if facts is not None:
            claim["sources"] = {sid: facts[sid] for sid in bullet.source_ids if sid in facts}
        claims.append(claim)
    return claims


# ---------------- Code checks ----------------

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
    facts: dict[str, str],
    extra_source_text: str = "",
) -> str | None:
    """The reason a claim is unsupported by plain code, or None if the code checks pass."""
    source_ids = claim["source_ids"]
    if not source_ids:
        return "The resume claim has no source_ids."

    invalid = [source_id for source_id in source_ids if source_id not in facts]
    if invalid:
        return f"Invalid source_id(s): {', '.join(invalid)}."

    source_text = "\n".join(facts[source_id] for source_id in source_ids) + "\n" + extra_source_text
    unsupported_numbers = _normalize_numbers(claim["bullet_text"]) - _normalize_numbers(source_text)
    if unsupported_numbers:
        return (
            "The resume adds an unsupported numerical claim "
            f"({', '.join(sorted(unsupported_numbers))} is not in the cited source)."
        )
    return None


def _numbered_feedback(items: list[tuple[str | None, str]]) -> list[str]:
    """(claim text or None, note) -> ["1. note Claim: \"...\"", ...], duplicates removed."""
    unique: list[str] = []
    seen: set[str] = set()
    for bullet_text, reason in items:
        note = f"{reason} Claim: \"{bullet_text}\"" if bullet_text else reason
        if note not in seen:
            seen.add(note)
            unique.append(note)
    return [f"{index}. {note}" for index, note in enumerate(unique, start=1)]


def format_issues(draft: TailoredResume) -> list[str]:
    issues: list[str] = []
    if not has_standard_heading(draft, STANDARD_HEADINGS | {"summary"}):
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


# ---------------- LLM review ----------------

def _compact_job(job: JobAnalysis) -> dict[str, Any]:
    return {
        "title": job.title,
        "seniority": job.seniority,
        "requirements": [
            {"skill": req.label or req.raw, "importance": req.importance} for req in job.requirements
        ],
        "responsibilities": job.responsibilities,
    }


def build_prompts(job: JobAnalysis, claims: list[dict[str, Any]]) -> tuple[str, str]:
    """System + task prompts. Only the compact job and each claim's cited sources are sent
    (never the whole profile), to stay inside the 6,000-token budget."""
    system = read_prompt(PROMPTS_DIR, "system.md")
    task = read_prompt(PROMPTS_DIR, "task.md")
    task = task.replace("{{ job_json }}", json.dumps(_compact_job(job), ensure_ascii=False))
    task = task.replace("{{ claims_json }}", json.dumps(claims, ensure_ascii=False))
    return system, task


def _match_llm_checks(review: CriticReviewOut | None) -> dict[str, ClaimCheckOut]:
    """bullet_id -> the LLM's check. The LLM does not repeat the claim text (saves output tokens)."""
    if review is None:
        return {}
    return {check.bullet_id: check for check in review.claim_checks}


# ---------------- Node ----------------

def run(state: dict) -> dict[str, Any]:
    """Graph node: verify the draft and return a Critique."""
    draft = require(state, "draft", TailoredResume)
    profile = require(state, "profile", CandidateProfile)
    job = require(state, "job", JobAnalysis)
    gap = require(state, "gap", GapReport)
    fit_score = require(state, "fit_score", (int, float))

    if not 0 <= PASS_THRESHOLD <= 100:
        raise ValueError("critic_pass_threshold must be between 0 and 100")

    match_score, breakdown = calculate_match_score(
        profile=profile, job=job, gap=gap, draft=draft, fit_score=fit_score, weights=WEIGHTS,
    )
    facts = extract_profile_facts(profile)
    claims = collect_claims(draft, facts)
    system, task = build_prompts(job, claims)

    review: CriticReviewOut | None
    try:
        with critic_trace(str(state.get("session_id", "")), MODEL["primary"]):
            review = structured_call(CriticReviewOut, system, task)
    except LLMUnavailableError as error:
        logger.warning("critic: LLM unavailable, code-only review: %s", error)
        review = None

    by_id = _match_llm_checks(review)
    # The profile's own summary/headline may back numbers in the tailored summary ("3 years")
    profile_intro = " ".join(part for part in (profile.headline, profile.summary) if part)

    claim_checks: list[ClaimCheck] = []
    feedback_items: list[tuple[str | None, str]] = []
    for claim in claims:
        text = claim["bullet_text"]
        extra = profile_intro if claim["bullet_id"] == "summary" else ""
        code_issue = _deterministic_claim_issue(claim, facts, extra)
        llm_check = by_id.get(claim["bullet_id"])

        if code_issue:
            verdict, reason = "unsupported", code_issue
        elif review is None:
            verdict, reason = "partial", NOT_VERIFIED
        elif llm_check is None:
            verdict, reason = "unsupported", "The Critic did not return a verdict for this resume claim."
        else:
            verdict, reason = llm_check.verdict, llm_check.reason

        claim_checks.append(ClaimCheck(bullet_text=text, verdict=verdict, reason=reason))
        if verdict != "supported" and reason != NOT_VERIFIED:
            feedback_items.append((text, reason))

    for issue in format_issues(draft):
        feedback_items.append((None, issue))
    if review is not None:
        for note in [*review.writing_quality_notes, *review.feedback]:
            if note.strip():
                feedback_items.append((None, note.strip()))
    if match_score < PASS_THRESHOLD:
        feedback_items.append((
            None, f"Match Score {match_score:.1f} is below the pass threshold {PASS_THRESHOLD:.0f}.",
        ))

    unsupported = sum(check.verdict == "unsupported" for check in claim_checks)
    partial = sum(check.verdict == "partial" for check in claim_checks)
    passed = unsupported == 0 and match_score >= PASS_THRESHOLD

    critique = Critique(
        match_score=match_score,
        score_breakdown=breakdown,
        claim_checks=claim_checks,
        feedback=_numbered_feedback(feedback_items),
        passed=passed,
    )
    verdict_text = "passed" if passed else "requires revision"
    message = f"Critic review {verdict_text}: match score {match_score:.1f}/100"
    if review is None:
        message += " (LLM unavailable: code checks only)"
    return {
        "critique": critique,
        "events": [make_event(
            AGENT_NAME,
            message,
            status="finished" if review is not None else "failed",
            data={
                "match_score": match_score,
                "passed": passed,
                "unsupported": unsupported,
                "partial": partial,
                "fallback": None if review is not None else "code_only",
            },
        )],
    }
