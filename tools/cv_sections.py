"""CV section vocabulary and ``detect_sections`` (rule-based, no LLM).  Owner: Member 2.

A heading is a short line whose normalized text is a known alias ("Work
Experience", "TECHNICAL SKILLS:", "----- Education -----"), or an inline form
such as "Skills: Python, SQL".  English CVs only (v1).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SectionKind = Literal[
    "header",
    "summary",
    "experience",
    "projects",
    "education",
    "skills",
    "certifications",
    "other",
]

_ALIASES: dict[SectionKind, tuple[str, ...]] = {
    "summary": (
        "summary", "professional summary", "career summary", "executive summary",
        "profile", "professional profile", "about me", "about", "objective",
        "career objective", "personal statement",
    ),
    "experience": (
        "experience", "work experience", "professional experience", "employment",
        "employment history", "work history", "career history", "relevant experience",
        "internship", "internships", "internship experience", "training",
        "summer training", "volunteering", "volunteer experience", "volunteer work",
        "leadership experience", "activities", "extracurricular activities",
    ),
    "projects": (
        "projects", "personal projects", "academic projects", "selected projects",
        "key projects", "side projects", "graduation project", "project experience",
    ),
    "education": (
        "education", "academic background", "educational background",
        "academic qualifications", "qualifications", "academic education",
    ),
    "skills": (
        "skills", "technical skills", "core skills", "key skills", "core competencies",
        "competencies", "technologies", "tech stack", "technical proficiencies",
        "skills and tools", "tools", "tools and technologies", "soft skills",
        "technical summary",
    ),
    "certifications": (
        "certifications", "certification", "certificates", "licenses",
        "licenses and certifications", "courses", "training courses",
        "courses and certifications", "professional development", "online courses",
        "courses and training", "training and courses", "certificates and courses",
        "certifications and licenses", "certificates and licenses", "licenses and certificates",
        "certifications and courses",
    ),
    "other": (
        "languages", "interests", "hobbies", "awards", "honors", "achievements",
        "references", "publications", "additional information", "personal information",
        "personal details", "contact", "contact information", "declaration",
    ),
}

HEADING_ALIASES: dict[str, SectionKind] = {
    alias: kind for kind, aliases in _ALIASES.items() for alias in aliases
}

# Kinds the CandidateProfile schema can hold. "other" (languages, awards,
# interests, references...) is detected so it does not pollute neighbours,
# but it is not extracted.
MODELED_KINDS: frozenset[str] = frozenset(
    {"header", "summary", "experience", "projects", "education", "skills", "certifications"}
)

_INLINE_RE = re.compile(r"^[\W_]*([A-Za-z&/ ]{3,40}?)\s*[:：]\s*(\S.*)$")


def _norm(text: str) -> str:
    text = text.lower().replace("&", " and ").replace("/", " and ")
    return " ".join(re.sub(r"[^a-z\s]", " ", text).split())


def match_heading(
    line: str, *, inside: SectionKind | None = None
) -> tuple[SectionKind, str, str] | None:
    """Return ``(kind, heading_text, remainder_on_same_line)`` or None.

    ``inside`` is the kind of the section the line sits in. Inside a skills
    section, category labels such as "Languages: Python, Java" or "Tools: Git"
    are content, not new headings.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 80 or stripped.startswith("- "):
        return None
    inline = _INLINE_RE.match(stripped)
    if inline:
        kind = HEADING_ALIASES.get(_norm(inline.group(1)))
        if kind and not (inside == "skills" and kind in ("skills", "other")):
            return kind, inline.group(1).strip(), inline.group(2).strip()
    core = _norm(stripped)
    kind = HEADING_ALIASES.get(core)
    if kind and len(core.split()) <= 5:
        return kind, stripped.strip(" :-_=*#"), ""
    return None


@dataclass(frozen=True)
class Section:
    kind: SectionKind
    heading: str  # "" for the header block
    body: str
    start_line: int
    end_line: int  # exclusive


def detect_sections(text: str) -> list[Section]:
    """Split a CV into sections. The text before the first heading is ``header``."""
    lines = text.splitlines()
    sections: list[Section] = []
    kind: SectionKind = "header"
    heading = ""
    buffer: list[str] = []
    start = 0

    def flush(end: int) -> None:
        body = "\n".join(buffer).strip("\n")
        if body.strip():
            sections.append(Section(kind, heading, body, start, end))

    for index, line in enumerate(lines):
        found = match_heading(line, inside=kind)
        if found:
            flush(index)
            kind, heading, remainder = found
            buffer = [remainder] if remainder else []
            start = index
        else:
            buffer.append(line)
    flush(len(lines))
    return sections


def first_heading_line(lines: list[str]) -> int | None:
    """Index of the first heading line, or None."""
    for index, line in enumerate(lines):
        if match_heading(line):
            return index
    return None
