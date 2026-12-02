"""Small deterministic cleaners for LLM output: dates, bullets, skill lists."""
from __future__ import annotations

import re
from collections.abc import Iterable

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_PRESENT = {
    "present", "current", "currently", "now", "ongoing", "today", "till date",
    "to date", "till now", "until now", "n/a", "na", "-", "none", "null",
}


def _month(year: int, month: int) -> str | None:
    if 1950 <= year <= 2100 and 1 <= month <= 12:
        return f"{year:04d}-{month:02d}"
    return None


def normalize_date(value: str | None) -> str | None:
    """Return "YYYY-MM" or "YYYY", or None. Never guesses a missing month."""
    if value is None:
        return None
    s = " ".join(value.lower().replace(",", " ").split()).strip(" .")
    if not s or s in _PRESENT:
        return None
    if m := re.fullmatch(r"(\d{4})[-/.](\d{1,2})", s):
        return _month(int(m[1]), int(m[2]))
    if m := re.fullmatch(r"(\d{1,2})[-/.](\d{4})", s):
        return _month(int(m[2]), int(m[1]))
    if m := re.fullmatch(r"([a-z]{3,9})\.? ?(\d{4})", s):
        month = _MONTHS.get(m[1][:3])
        return _month(int(m[2]), month) if month else None
    if re.fullmatch(r"(?:19|20)\d{2}", s):
        return s
    return None


_LEADING_MARKER_RE = re.compile(r"^[\s\-•*▪●◦·–—]+")


def clean_bullet(text: str) -> str:
    """Whitespace-normalize one bullet and drop its leading marker."""
    text = " ".join(_LEADING_MARKER_RE.sub("", text).split())
    return text if len(text) >= 3 else ""


def clean_text_field(text: str | None) -> str:
    return " ".join((text or "").split())


def _split_skill_item(item: str) -> list[str]:
    s = _LEADING_MARKER_RE.sub("", item).strip()
    if ":" in s:  # drop a category label: "Languages: Python"
        left, right = s.split(":", 1)
        if len(left.split()) <= 4:
            s = right
    extra: list[str] = []

    def paren(match: re.Match[str]) -> str:
        inner = match.group(1)
        if "," in inner:  # "Python (Django, Flask)" -> three skills
            extra.extend(inner.split(","))
        return " "

    s = re.sub(r"\(([^)]*)\)", paren, s)
    parts = [*re.split(r"[,;|•·]", s), *extra]
    out = []
    for part in parts:
        part = " ".join(part.split()).strip(" -–—:;,").rstrip(".")
        if part and len(part) <= 60 and len(part.split()) <= 6:
            out.append(part)
    return out


def clean_skill_list(items: Iterable[str], *, max_items: int = 60) -> list[str]:
    """Split compound entries, drop category labels, dedupe (case-insensitive)."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        for skill in _split_skill_item(item):
            key = skill.lower()
            if key not in seen:
                seen.add(key)
                out.append(skill)
    return out[:max_items]
