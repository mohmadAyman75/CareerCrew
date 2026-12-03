"""Plan LLM chunks from detected sections.

Why chunk: every LLM call must stay at 6,000 tokens or less, reasoning included
(spec 6.4). A chunk is a few whole sections (or part of a long one) of at most
``max_chars`` characters, so each call has a small input and a small output.
Section markers in the prompt tell the model where each piece belongs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from agents.profile.settings import SETTINGS
from tools.cv_sections import MODELED_KINDS, Section

DEFAULT_MAX_CHARS: int = SETTINGS["chunking"]["max_chars"]


@dataclass(frozen=True)
class Part:
    kind: str  # a SectionKind, or "unknown" when the CV has no headings
    heading: str
    body: str
    continued: bool = False


@dataclass(frozen=True)
class Chunk:
    index: int
    parts: tuple[Part, ...]

    def render(self) -> str:
        """Text sent to the LLM, with a marker line before each part."""
        blocks = []
        for part in self.parts:
            marker = f"### SECTION: {part.kind}"
            if part.heading:
                marker += f' | heading: "{part.heading}"'
            if part.continued:
                marker += " | continued"
            blocks.append(f"{marker}\n{part.body}")
        return "\n\n".join(blocks)

    @property
    def raw_text(self) -> str:
        """Section bodies only (no markers): what grounding and coverage are measured against.

        Skill category labels ("Languages: Python") stay: the model extracts them as
        skill_groups[].category, and grounding needs them in this text.
        """
        return "\n".join(p.body for p in self.parts)

    @property
    def kinds(self) -> list[str]:
        return sorted({p.kind for p in self.parts})


def _split_body(body: str, max_chars: int) -> list[str]:
    """Split on blank lines (entry boundaries), then on lines, then hard-cut."""
    if len(body) <= max_chars:
        return [body]
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", body):
        for unit in _fit(paragraph, max_chars):
            candidate = f"{current}\n\n{unit}" if current else unit
            if len(candidate) <= max_chars:
                current = candidate
            else:
                pieces.append(current)
                current = unit
    if current:
        pieces.append(current)
    return pieces


def _fit(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    units: list[str] = []
    current = ""
    for line in paragraph.split("\n"):
        while len(line) > max_chars:  # pathological single line
            units.append(line[:max_chars])
            line = line[max_chars:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= max_chars:
            current = candidate
        else:
            units.append(current)
            current = line
    if current:
        units.append(current)
    return units


def plan_chunks(sections: list[Section], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    structured = [s for s in sections if s.kind not in ("header", "other")]
    parts: list[Part] = []
    if structured:
        for section in sections:
            if section.kind not in MODELED_KINDS:
                continue
            for i, piece in enumerate(_split_body(section.body, max_chars)):
                parts.append(Part(section.kind, section.heading, piece, continued=i > 0))
    else:  # no recognizable headings: let the model classify the whole text
        whole = "\n\n".join(s.body for s in sections)
        if whole.strip():   # nothing to extract from an empty text
            for i, piece in enumerate(_split_body(whole, max_chars)):
                parts.append(Part("unknown", "", piece, continued=i > 0))

    chunks: list[Chunk] = []
    current: list[Part] = []
    size = 0
    for part in parts:
        if current and size + len(part.body) > max_chars:
            chunks.append(Chunk(len(chunks), tuple(current)))
            current, size = [], 0
        current.append(part)
        size += len(part.body)
    if current:
        chunks.append(Chunk(len(chunks), tuple(current)))
    return chunks
