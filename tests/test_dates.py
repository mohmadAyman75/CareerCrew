"""Tests for tools/dates.py (CV date display)."""

import pytest

from tools.dates import format_date, format_date_range


@pytest.mark.parametrize("value, expected", [
    ("2025-08", "Aug 2025"), ("2025-01", "Jan 2025"), ("2025", "2025"),
    ("2025-13", "2025-13"), (" 2024-12 ", "Dec 2024"), ("", None), (None, None),
])
def test_format_date(value, expected):
    assert format_date(value) == expected


@pytest.mark.parametrize("start, end, expected", [
    ("2026-09", None, "Sep 2026 – Present"),
    ("2025-07", "2025-09", "Jul 2025 – Sep 2025"),
    ("2021", "2025", "2021 – 2025"),
    (None, "2025-10", "Oct 2025"),
    (None, None, None),
])
def test_format_date_range(start, end, expected):
    assert format_date_range(start, end) == expected
