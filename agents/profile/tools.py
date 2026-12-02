"""
tools.py  —  the tools of the Profile agent (spec section 4).

parse_document is not here: tools/document_parser.py (the team's) already turns the CV
file into text. What this agent adds: detect_sections, normalize_skills, redact_pii and the
contact-block splitter.
"""

from collections.abc import Sequence
from typing import Any

from agents.profile.textprep import clean_text
from tools.cv_sections import Section, detect_sections
from tools.pii import ContactBlock, find_contact_tokens, redact_pii, split_contact_block

try:   # Member 3's shared normalizer. Not written yet: the agent works without it.
    from tools.skill_normalizer import normalize_skills
except ImportError:
    normalize_skills = None

__all__ = [
    "ContactBlock", "Section", "clean_text", "detect_sections", "find_contact_tokens",
    "normalize_skills_safe", "redact_pii", "split_contact_block", "strip_contact",
]


def strip_contact(raw_cv_text: str) -> tuple[str, ContactBlock]:
    """For the API (Member 1): clean the text and split off the contact block.

    Returns (text for state["cv_text"], contact to keep on the server only).
    """
    return split_contact_block(clean_text(raw_cv_text))


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def normalize_skills_safe(
    raw_skills: Sequence[str],
) -> tuple[list[tuple[str, str | None, str | None]], str | None]:
    """Normalize with the shared normalizer; never let it break the profile.

    Returns ([(raw, esco_id, label)], warning). Without a normalizer, or if it fails,
    every skill stays unmapped (esco_id None) and a warning code is returned.
    """
    raws = list(raw_skills)
    if not raws:
        return [], None
    if normalize_skills is None:
        return [(raw, None, None) for raw in raws], "skill_normalizer_not_available"
    try:
        results = list(normalize_skills(raws))
        if len(results) != len(raws):
            raise ValueError("length mismatch")
        return [(raw, _field(r, "esco_id"), _field(r, "label")) for raw, r in zip(raws, results)], None
    except Exception as error:   # noqa: BLE001
        return [(raw, None, None) for raw in raws], f"skill_normalizer_failed:{type(error).__name__}"
