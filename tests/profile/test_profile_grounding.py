"""Tests for cleaning, grounding, evidence linking, confidence, merging and ids."""
from __future__ import annotations

import pytest
from tests.profile.helpers import EDU, JOB1, JOB2, full_output, sample_clean

from agents.profile.builder import build_candidate_profile, merge_extractions
from agents.profile.chunking import plan_chunks
from agents.profile.cleaning import clean_bullet, clean_skill_list, normalize_date
from agents.profile.grounding import (
    apply_grounding,
    compute_parse_confidence,
    coverage,
    extracted_strings,
    link_skill_evidence,
    uncovered_lines,
)
from agents.profile.llm_schemas import ExperienceOut, ProfileExtractionOut
from tools.cv_sections import detect_sections


@pytest.mark.parametrize("raw,expected", [
    ("2023-03", "2023-03"), ("Mar 2023", "2023-03"), ("March 2023", "2023-03"), ("03/2023", "2023-03"),
    ("2023/3", "2023-03"), ("2021", "2021"), ("Sept. 2020", "2020-09"),
    ("Present", None), ("current", None), ("ongoing", None), ("", None), (None, None),
    ("Spring 2020", None), ("13/2020", None), ("1800", None),
])
def test_normalize_date(raw, expected):
    assert normalize_date(raw) == expected


def test_clean_bullet():
    assert clean_bullet("  •  Built   APIs\n quickly ") == "Built APIs quickly"
    assert clean_bullet("- ") == ""


def test_clean_skill_list_splits_labels_parentheses_and_dedupes():
    got = clean_skill_list(["Languages: Python, Java", "python", "Python (Django, Flask)", "CI/CD", "Docker; Git",
                            "I am a passionate engineer who loves building very scalable systems daily"])
    assert got == ["Python", "Java", "Django", "Flask", "CI/CD", "Docker", "Git"]


def test_coverage_counts_words_and_ignores_months_and_stopwords():
    raw = "Built APIs in Python\nMar 2023 - Present"
    assert coverage(raw, ["Built APIs in Python", "2023-03"]) == pytest.approx(1.0)
    assert coverage(raw, ["Built APIs"]) == pytest.approx(0.5, abs=0.01)
    assert coverage("", []) == 1.0


def test_full_extraction_of_the_sample_covers_over_90_percent():
    chunk_text = "\n".join(c.raw_text for c in plan_chunks(detect_sections(sample_clean())))
    assert coverage(chunk_text, extracted_strings(full_output())) >= 0.95


def test_uncovered_lines_point_at_the_missed_content():
    raw = "Built APIs with Python\nWrote unit tests that raised coverage"
    assert uncovered_lines(raw, ["Built APIs with Python"]) == ["Wrote unit tests that raised coverage"]


def test_grounding_keeps_faithful_output_untouched():
    cleaned, dropped = apply_grounding(full_output(), sample_clean())
    assert sum(dropped.values()) == 0
    assert cleaned.experiences[0].bullets == JOB1.bullets and cleaned.skills == full_output().skills


def test_grounding_drops_paraphrases_and_invented_items():
    out = ProfileExtractionOut(
        headline="Principal Architect", summary=None, projects=[], education=[], certifications=["PMP Certified"],
        experiences=[ExperienceOut(title="Backend Engineer", organization="Nile Tech Solutions, Cairo",
                                   start=None, end=None,
                                   bullets=[JOB1.bullets[0], "Spearheaded a multi-region cloud migration saving millions"])],
        skills=["Python", "Rust"],
    )
    cleaned, dropped = apply_grounding(out, sample_clean())
    assert cleaned.headline is None and cleaned.certifications == []
    assert cleaned.experiences[0].bullets == [JOB1.bullets[0]]
    assert cleaned.skills == ["Python"]
    assert dropped == {"bullets": 1, "titles": 0, "skills": 1, "other": 2}


@pytest.mark.parametrize("terms,expected", [
    (["C"], ["b1"]), (["C++"], ["b2"]), (["Node.js"], ["b3"]), (["JavaScript", "JS"], ["b4"]), (["Go"], []),
])
def test_link_skill_evidence_matches_whole_terms_only(terms, expected):
    bullets = [("b1", "Wrote firmware in C and Python"), ("b2", "Ported it to C++ later"),
               ("b3", "Built APIs with Node.js."), ("b4", "Used JS for the dashboard"),
               ("b5", "Good at django and category theory")]
    assert link_skill_evidence(terms, bullets) == expected


def test_parse_confidence_thresholds():
    good = dict(coverage_score=0.95, has_experience_or_projects=True, has_education=True, has_skills=True,
                grounded_ratio=1.0, failed_chunk_fraction=0.0, extracted_anything=True)
    assert compute_parse_confidence(**good) >= 0.95
    assert compute_parse_confidence(**{**good, "has_education": False}) >= 0.8  # still fine to continue
    assert compute_parse_confidence(**{**good, "has_experience_or_projects": False}) < 0.6
    assert compute_parse_confidence(**{**good, "coverage_score": 0.4}) < 0.6
    assert compute_parse_confidence(**{**good, "failed_chunk_fraction": 0.5}) < 0.95
    assert compute_parse_confidence(**{**good, "extracted_anything": False}) == 0.0


def test_merge_joins_a_job_split_across_chunks_and_orphan_bullets():
    first = ProfileExtractionOut(headline=None, summary=None, education=[], skills=["Python"], certifications=[],
                                 projects=[], experiences=[JOB1])
    tail = ProfileExtractionOut(headline=None, summary=None, education=[], skills=["Python", "SQL"], certifications=[],
                                projects=[], experiences=[
                                    ExperienceOut(title="", organization="", start=None, end=None,
                                                  bullets=["Extra bullet from the next chunk."]), JOB2])
    merged = merge_extractions([first, tail])
    assert [e.title for e in merged.experiences] == ["Backend Engineer", "Junior Software Engineer"]
    assert merged.experiences[0].bullets[-1] == "Extra bullet from the next chunk."
    assert merged.skills == ["Python", "SQL"]


def test_builder_assigns_ids_and_normalizes_dates_and_drops_empty_entries():
    merged = ProfileExtractionOut(
        headline=" Backend  Engineer ", summary=None, projects=[], certifications=[], skills=[],
        experiences=[ExperienceOut(title="Dev", organization="X", start="Mar 2022", end="Present", bullets=["a b c"]),
                     ExperienceOut(title="", organization="", start=None, end=None, bullets=[])],
        education=[EDU],
    )
    profile = build_candidate_profile(merged, [("Python", "stub:python", "Python")], 0.9)
    assert profile.headline == "Backend Engineer"
    assert len(profile.experiences) == 1 and profile.experiences[0].id == "exp1"
    assert (profile.experiences[0].start, profile.experiences[0].end) == ("2022-03", None)
    assert profile.education[0].start == "2016" and profile.parse_confidence == 0.9


def test_dates_count_as_covered_so_years_are_not_reported_missing():
    raw = "Backend Engineer\nMar 2023 - Present\nBuilt APIs"
    out = ProfileExtractionOut(
        headline=None, summary=None, projects=[], education=[], skills=[], certifications=[],
        experiences=[ExperienceOut(title="Backend Engineer", organization="", start="2023-03", end=None,
                                   bullets=["Built APIs"])])
    assert coverage(raw, extracted_strings(out)) == pytest.approx(1.0)
    assert uncovered_lines(raw, extracted_strings(out)) == []
