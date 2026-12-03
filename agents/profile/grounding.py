"""Zero-fabrication guards for extraction (spec section 4, Agent 2).

* ``coverage``: do the extracted fields account for >= 90% of the raw CV words?
* ``apply_grounding``: drop anything the model wrote that is not in the CV text.
* ``link_skill_evidence``: which bullets prove each skill (deterministic).
* ``compute_parse_confidence``: the 0..1 number the supervisor compares to 0.6.

Everything compares WORDS (lowercased alphanumerics), so it is cheap, repeatable
and independent of any model.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from agents.profile.cleaning import clean_bullet, clean_skill_list
from agents.profile.settings import SETTINGS
from agents.profile.llm_schemas import (
    CertificationOut, EducationOut, ExperienceOut, ProfileExtractionOut, SkillGroupOut,
)

COVERAGE_TARGET: float = SETTINGS["extraction"]["coverage_target"]
_G = SETTINGS["grounding"]
_C = SETTINGS["confidence"]

_IGNORED = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by",
    "as", "is", "are", "was", "were", "from", "present", "current", "currently",
    "ongoing", "till", "date", "now",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
}


def content_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[^\W_]+", text.lower()) if t not in _IGNORED]


def coverage(raw_text: str, extracted: Iterable[str]) -> float:
    """Share of the raw CV's content words that appear in the extracted fields."""
    raw = Counter(content_tokens(raw_text))
    total = sum(raw.values())
    if total == 0:
        return 1.0
    got: Counter[str] = Counter()
    for text in extracted:
        got.update(content_tokens(text))
    return sum(min(count, got[token]) for token, count in raw.items()) / total


def uncovered_lines(raw_text: str, extracted: Iterable[str], limit: int = 12) -> list[str]:
    """Raw lines whose words are mostly absent from the extraction (for the retry note)."""
    seen: set[str] = set()
    for text in extracted:
        seen.update(content_tokens(text))
    lines = []
    for line in raw_text.splitlines():
        tokens = content_tokens(line)
        if len(tokens) >= 2 and sum(t in seen for t in tokens) / len(tokens) < 0.6:
            lines.append(line.strip())
        if len(lines) >= limit:
            break
    return lines


def extracted_strings(out: ProfileExtractionOut) -> list[str]:
    parts: list[str] = [out.headline or "", out.summary or ""]
    # Dates count too: "Mar 2023 - Present" comes back as start "2023-03", and
    # the raw word "2023" must not be reported as missing.
    for exp in [*out.experiences, *out.projects]:
        parts += [exp.title, exp.organization, exp.start or "", exp.end or "", *exp.bullets,
                  *exp.tech_stack, *exp.links]
    for edu in out.education:
        parts += [edu.degree, edu.institution, edu.start or "", edu.end or "", *edu.details]
    for group in out.skill_groups:
        parts += [group.category or "", *group.skills]
    for cert in out.certifications:
        parts += [cert.name, cert.issuer or "", cert.date or ""]
    return [p for p in parts if p]


# --------------------------------------------------------------------------- grounding


def _grounded(text: str, vocabulary: set[str], threshold: float) -> bool:
    tokens = content_tokens(text)
    if not tokens:
        return True
    return sum(t in vocabulary for t in tokens) / len(tokens) >= threshold


def apply_grounding(
    out: ProfileExtractionOut, raw_text: str
) -> tuple[ProfileExtractionOut, dict[str, int]]:
    """Remove model output that is not supported by ``raw_text``.

    Returns the cleaned output and counts of what was dropped (counts only: CV
    text must never reach logs).
    """
    vocab = set(content_tokens(raw_text))
    dropped = {"bullets": 0, "titles": 0, "skills": 0, "other": 0}

    def good(text: str, threshold: float, key: str) -> bool:
        if _grounded(text, vocab, threshold):
            return True
        dropped[key] += 1
        return False

    def entry(exp: ExperienceOut) -> ExperienceOut:
        title = exp.title if good(exp.title, _G["title"], "titles") else ""
        org = exp.organization if good(exp.organization, _G["title"], "titles") else ""
        bullets = [b for b in map(clean_bullet, exp.bullets) if b and good(b, _G["bullet"], "bullets")]
        tech = [t for t in (" ".join(t.split()) for t in exp.tech_stack) if t and good(t, _G["skill"], "skills")]
        links = [x for x in (" ".join(x.split()) for x in exp.links) if x and good(x, _G["link"], "other")]
        return ExperienceOut(
            title=title, organization=org, start=exp.start, end=exp.end,
            bullets=list(dict.fromkeys(bullets)),
            tech_stack=list(dict.fromkeys(tech)), links=list(dict.fromkeys(links)),
        )

    def skill_group(group: SkillGroupOut, budget: int) -> SkillGroupOut:
        skills = [s for s in clean_skill_list(group.skills, max_items=budget) if good(s, _G["skill"], "skills")]
        category = " ".join((group.category or "").split()).rstrip(":") or None
        if category and not good(category, _G["category"], "other"):
            category = None
        return SkillGroupOut(category=category, skills=skills)

    def certification(cert: CertificationOut) -> CertificationOut | None:
        name = " ".join(cert.name.split())
        if not name or not good(name, _G["certification"], "other"):
            return None
        issuer = " ".join((cert.issuer or "").split()) or None
        if issuer and not good(issuer, _G["certification"], "other"):
            issuer = None
        return CertificationOut(name=name, issuer=issuer, date=cert.date)

    def edu(item: EducationOut) -> EducationOut:
        details = [d for d in map(clean_bullet, item.details) if d and good(d, _G["bullet"], "bullets")]
        return EducationOut(
            degree=item.degree if good(item.degree, _G["title"], "titles") else "",
            institution=item.institution if good(item.institution, _G["title"], "titles") else "",
            start=item.start, end=item.end, details=list(dict.fromkeys(details)),
        )

    headline = out.headline if out.headline and good(out.headline, _G["headline"], "other") else None
    summary = out.summary if out.summary and good(out.summary, _G["summary"], "other") else None
    budget = SETTINGS["extraction"]["max_skills"]
    groups: list[SkillGroupOut] = []
    for group in out.skill_groups:
        cleaned_group = skill_group(group, max(budget, 0))
        budget -= len(cleaned_group.skills)
        if cleaned_group.skills:
            groups.append(cleaned_group)
    certs: list[CertificationOut] = []
    for cert in out.certifications:
        kept = certification(cert)
        if kept is not None and kept.name.lower() not in {c.name.lower() for c in certs}:
            certs.append(kept)
    cleaned = ProfileExtractionOut(
        headline=headline, summary=summary,
        experiences=[entry(e) for e in out.experiences],
        projects=[entry(p) for p in out.projects],
        education=[edu(e) for e in out.education],
        skill_groups=groups, certifications=certs,
    )
    return cleaned, dropped


# --------------------------------------------------------------------------- evidence


def _term_regex(term: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w+#.])" + re.escape(term) + r"(?![\w+#]|\.\w)", re.IGNORECASE)


def link_skill_evidence(
    terms: Iterable[str], bullets: list[tuple[str, str]], *, limit: int = 10
) -> list[str]:
    """Ids of bullets whose text mentions any of ``terms`` (skill raw text and label)."""
    patterns = [_term_regex(t) for t in terms if t and t.strip()]
    ids = [bid for bid, text in bullets if any(p.search(text) for p in patterns)]
    return ids[:limit]


# --------------------------------------------------------------------------- confidence


def compute_parse_confidence(
    *,
    coverage_score: float,
    has_experience_or_projects: bool,
    has_education: bool,
    has_skills: bool,
    grounded_ratio: float,
    failed_chunk_fraction: float,
    extracted_anything: bool,
) -> float:
    """0..1, deterministic. Below 0.6 the supervisor asks the user to fix the CV."""
    if not extracted_anything:
        return 0.0
    section_score = (has_experience_or_projects + has_education + has_skills) / 3
    score = (
        _C["weight_coverage"] * coverage_score
        + _C["weight_sections"] * section_score
        + _C["weight_grounded"] * grounded_ratio
        + _C["weight_chunks_ok"] * (1.0 - failed_chunk_fraction)
    )
    if not has_experience_or_projects:
        score = min(score, _C["cap_without_experience"])
    if coverage_score < _C["low_coverage_below"]:
        score = min(score, _C["cap_low_coverage"])
    return round(max(0.0, min(1.0, score)), 2)
