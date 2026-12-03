"""Assemble the shared CandidateProfile from cleaned extraction outputs.

Ids are assigned here, by code, never by the LLM: experiences ``exp1``, bullets
``exp1_b1``; projects ``proj1`` / ``proj1_b1``; education ``edu1``.
The writer (Agent 4) cites these ids in ``source_ids`` and the critic checks them.
"""
from __future__ import annotations

from agents.profile.cleaning import clean_text_field, normalize_date
from agents.profile.grounding import link_skill_evidence
from agents.profile.llm_schemas import (
    CertificationOut, EducationOut, ExperienceOut, ProfileExtractionOut, SkillGroupOut,
)
from schemas.profile import Bullet, CandidateProfile, Certification, Education, Experience, Skill

SkillTriple = tuple[str, str | None, str | None]  # (raw, esco_id, label)


def _merge_entries(entries: list[ExperienceOut]) -> list[ExperienceOut]:
    """Join entries split across chunks (same job, or orphan bullets with no title)."""
    merged: list[ExperienceOut] = []
    for entry in entries:
        previous = merged[-1] if merged else None
        orphan = not entry.title.strip() and not entry.organization.strip()
        same = previous is not None and (
            (entry.title.lower(), entry.organization.lower(), entry.start)
            == (previous.title.lower(), previous.organization.lower(), previous.start)
        )
        if previous is not None and (orphan or same):
            merged[-1] = ExperienceOut(
                title=previous.title, organization=previous.organization,
                start=previous.start, end=previous.end or entry.end,
                bullets=list(dict.fromkeys([*previous.bullets, *entry.bullets])),
                tech_stack=list(dict.fromkeys([*previous.tech_stack, *entry.tech_stack])),
                links=list(dict.fromkeys([*previous.links, *entry.links])),
            )
        else:
            merged.append(entry)
    return merged


def _merge_skill_groups(groups: list[SkillGroupOut]) -> list[SkillGroupOut]:
    """Groups with the same category become one (first spelling kept); a skill is kept once,
    in the first group that names it."""
    categories: dict[str | None, str | None] = {}   # lower-case key -> the category as first written
    skills: dict[str | None, list[str]] = {}
    seen: set[str] = set()
    for group in groups:
        key = group.category.lower() if group.category else None
        categories.setdefault(key, group.category)
        names = skills.setdefault(key, [])
        for skill in group.skills:
            if skill.lower() not in seen:
                seen.add(skill.lower())
                names.append(skill)
    return [SkillGroupOut(category=categories[key], skills=names) for key, names in skills.items() if names]


def _merge_certifications(certs: list[CertificationOut]) -> list[CertificationOut]:
    merged: dict[str, CertificationOut] = {}
    for cert in certs:
        merged.setdefault(cert.name.lower(), cert)
    return list(merged.values())


def skill_names(merged: ProfileExtractionOut) -> list[str]:
    """Every skill name in CV order (the input of the skill normalizer)."""
    return [skill for group in merged.skill_groups for skill in group.skills]


def merge_extractions(outs: list[ProfileExtractionOut]) -> ProfileExtractionOut:
    """Combine per-chunk outputs (in CV order) into one."""
    headline = next((o.headline for o in outs if o.headline), None)
    summary = next((o.summary for o in outs if o.summary), None)
    skills = _merge_skill_groups([g for o in outs for g in o.skill_groups])
    certs = _merge_certifications([c for o in outs for c in o.certifications])
    return ProfileExtractionOut(
        headline=headline,
        summary=summary,
        experiences=_merge_entries([e for o in outs for e in o.experiences]),
        projects=_merge_entries([p for o in outs for p in o.projects]),
        education=[e for o in outs for e in o.education],
        skill_groups=skills,
        certifications=certs,
    )


def _entries(items: list[ExperienceOut], prefix: str, index: list[tuple[str, str]]) -> list[Experience]:
    built: list[Experience] = []
    for item in items:
        title, org = clean_text_field(item.title), clean_text_field(item.organization)
        if not title and not org and not item.bullets:
            continue
        entry_id = f"{prefix}{len(built) + 1}"
        bullets = [Bullet(id=f"{entry_id}_b{i}", text=t) for i, t in enumerate(item.bullets, 1)]
        index.extend((b.id, b.text) for b in bullets)
        built.append(Experience(
            id=entry_id, title=title, organization=org,
            start=normalize_date(item.start), end=normalize_date(item.end), bullets=bullets,
            tech_stack=list(item.tech_stack), links=list(item.links),
        ))
    return built


def _education(items: list[EducationOut]) -> list[Education]:
    """Team schema: Education has no detail lines, so GPA/coursework are read (for the
    coverage check) but not kept. Ask the team to add `details` if the Writer needs them."""
    built: list[Education] = []
    for item in items:
        degree, school = clean_text_field(item.degree), clean_text_field(item.institution)
        if not degree and not school:
            continue
        built.append(Education(
            id=f"edu{len(built) + 1}", degree=degree, institution=school,
            start=normalize_date(item.start), end=normalize_date(item.end),
        ))
    return built


def build_candidate_profile(
    merged: ProfileExtractionOut, skills: list[SkillTriple], parse_confidence: float
) -> CandidateProfile:
    index: list[tuple[str, str]] = []  # (bullet id, text) for evidence linking
    experiences = _entries(merged.experiences, "exp", index)
    projects = _entries(merged.projects, "proj", index)
    education = _education(merged.education)

    category_of: dict[str, str | None] = {}
    for group in merged.skill_groups:
        for name in group.skills:
            category_of.setdefault(name.lower(), group.category)

    built_skills: list[Skill] = []
    for raw, esco_id, label in skills:
        terms = [raw] if not label or label.lower() == raw.lower() else [raw, label]
        built_skills.append(Skill(
            raw=raw, esco_id=esco_id, label=label,
            evidence_ids=link_skill_evidence(terms, index),
            category=category_of.get(raw.lower()),
        ))
    certifications = [
        Certification(name=c.name, issuer=c.issuer, date=normalize_date(c.date))
        for c in merged.certifications
    ]
    return CandidateProfile(
        headline=clean_text_field(merged.headline) or None,
        summary=clean_text_field(merged.summary) or None,
        experiences=experiences, projects=projects, education=education,
        skills=built_skills, certifications=certifications,
        parse_confidence=parse_confidence,
    )
