"""
dates.py  —  show profile dates the way a CV writes them.

Profile dates are "YYYY-MM" or "YYYY" (agents/profile/cleaning.normalize_date); end None = present.

    format_date("2025-08")                -> "Aug 2025"
    format_date_range("2026-09", None)    -> "Sep 2026 – Present"
"""

from __future__ import annotations

import re

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_YEAR_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
DASH = "–"   # en dash, the usual CV range separator


def format_date(value: str | None) -> str | None:
    """"2025-08" -> "Aug 2025", "2025" -> "2025". Anything else is returned unchanged; None stays None."""
    if value is None:
        return None
    text = value.strip()
    match = _YEAR_MONTH.match(text)
    if match and 1 <= int(match.group(2)) <= 12:
        return f"{_MONTHS[int(match.group(2)) - 1]} {match.group(1)}"
    return text or None


def format_date_range(start: str | None, end: str | None) -> str | None:
    """"Sep 2026 – Present". No start and no end -> None. Only an end -> the end alone."""
    first, last = format_date(start), format_date(end)
    if first is None:
        return last
    return f"{first} {DASH} {last or 'Present'}"
