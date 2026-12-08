"""Tests for section detection and chunk planning."""
from __future__ import annotations

import pytest

from tests.profile.helpers import sample_clean

from agents.profile.chunking import plan_chunks
from tools.cv_sections import detect_sections, match_heading


def kinds(text):
    return [s.kind for s in detect_sections(text)]


def test_sample_cv_sections():
    assert kinds(sample_clean()) == [
        "header", "summary", "skills", "experience", "projects", "education", "certifications", "other"]


def test_category_labels_inside_skills_are_content_not_headings():
    sections = detect_sections("SKILLS\nLanguages: Python, Java\nTools: Git, Docker\nFrameworks: Django")
    assert [s.kind for s in sections] == ["skills"] and "Languages: Python" in sections[0].body


def test_inline_and_decorated_headings():
    assert match_heading("Technical Skills: Python, SQL") == ("skills", "Technical Skills", "Python, SQL")
    assert match_heading("----- WORK EXPERIENCE -----")[0] == "experience"
    assert match_heading("Education:")[0] == "education"
    assert match_heading("Courses & Training")[0] == "certifications"


@pytest.mark.parametrize("heading", [
    "Certifications and Licenses", "CERTIFICATIONS & LICENSES", "Certificates and Licenses", "Licenses & Certificates",
])
def test_certifications_and_licenses_headings(heading):
    assert match_heading(heading)[0] == "certifications"
    assert kinds(f"EDUCATION\nB.Sc. Computer Science\n{heading}\nCCNA (Cisco)") == ["education", "certifications"]


def test_content_lines_are_not_headings():
    for line in ("- Projects", "Built a skills matrix for the team", "Experience designing APIs at scale", ""):
        assert match_heading(line) is None


def test_no_headings_gives_a_single_header_section():
    assert kinds("Backend Engineer\nBuilt things\nMore things") == ["header"]


def test_plan_chunks_keeps_order_markers_and_size_limit():
    chunks = plan_chunks(detect_sections(sample_clean()), max_chars=500)
    assert len(chunks) == 4
    flat = [p.kind for c in chunks for p in c.parts]
    assert flat == ["header", "summary", "skills", "experience", "experience", "projects", "education", "certifications"]
    assert all(sum(len(p.body) for p in c.parts) <= 500 for c in chunks)
    assert "### SECTION: experience | heading: \"WORK EXPERIENCE\"" in chunks[1].render()
    assert "continued" in chunks[2].render()
    assert "Arabic (native)" not in " ".join(c.raw_text for c in chunks)  # 'other' is never sent
    assert "Languages: Python" in chunks[0].raw_text      # skill category labels are kept


def test_oversized_single_line_is_hard_cut_not_lost():
    text = "EXPERIENCE\n" + "x" * 1200
    chunks = plan_chunks(detect_sections(text), max_chars=500)
    assert sum(len(p.body) for c in chunks for p in c.parts) == 1200


def test_cv_without_headings_becomes_unknown():
    chunks = plan_chunks(detect_sections("Backend Engineer\nBuilt things"), max_chars=500)
    assert [p.kind for c in chunks for p in c.parts] == ["unknown"]


def test_empty_text_gives_no_chunks():
    assert plan_chunks(detect_sections(""), max_chars=500) == []
    assert plan_chunks(detect_sections("   \n  "), max_chars=500) == []
