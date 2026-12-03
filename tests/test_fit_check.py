"""Tests for graph/fit_check.py (gap report + fit score, matching by tools/skill_normalizer.py)."""

import json

import pytest

from graph import fit_check
from schemas.job import GapReport, JobAnalysis, SkillRequirement
from schemas.profile import Skill
from tests.fakes import load_fixture
from tests.helpers import analyzed_state, make_job, make_profile


def skills(*raws: str) -> list[Skill]:
    return [Skill(raw=raw, esco_id=None, label=None, evidence_ids=[]) for raw in raws]


def req(label: str, importance: str = "must", raw: str | None = None) -> SkillRequirement:
    return SkillRequirement(raw=raw or label, esco_id=None, label=label, importance=importance)


# A concise CV skill list, as the Profile agent extracts it (synthetic)
CONCISE_CV = skills(
    "Python", "SQL", "Pandas", "Scikit-learn", "PyTorch", "TensorFlow", "NLP", "Transformers (AraBERT)",
    "LLMs", "LangChain", "ChromaDB", "Power BI", "Plotly", "FastAPI", "Docker", "GitHub",
)


def test_sample_cv_and_job_give_the_expected_score():
    update = fit_check.run(analyzed_state())
    # must: 7 of 8 matched (A/B testing missing); nice: 2 of 6 (FastAPI, Git)
    # 100 x (0.75 x 7/8 + 0.25 x 2/6) = 74.0
    assert update["fit_score"] == 74.0
    assert "A/B testing" in update["gap"].missing
    assert "Python" in update["gap"].matched


def test_phrase_level_requirements_match_concise_cv_skills():
    """Job Intel phrases vs short CV skill names: the old exact match scored this 32.1."""
    job = JobAnalysis(**load_fixture("job_phrases"))
    update = fit_check.run(analyzed_state(profile=make_profile(skills=CONCISE_CV), job=job))
    gap = update["gap"]

    for name in ["Deep learning framework (PyTorch or TensorFlow)", "Natural Language Processing",
                 "Transformer models", "Data visualization tools such as Power BI or Plotly",
                 "LLM applications", "Vector databases", "Git"]:
        assert name in gap.matched, name
    # real gaps are still reported
    for name in ["Statistics", "Experiment design", "A/B testing", "Apache Spark", "AWS"]:
        assert name in gap.missing, name
    # must 8/12, nice 5/7: 100 x (0.75 x 8/12 + 0.25 x 5/7) = 67.9
    assert update["fit_score"] == 67.9


def test_gap_keeps_every_requirement_once():
    job = JobAnalysis(**load_fixture("job_phrases"))
    gap = fit_check.compute_gap(make_profile(skills=CONCISE_CV), job)
    names = gap.matched + gap.partial + gap.missing
    assert sorted(names) == sorted(r.label or r.raw for r in job.requirements)


def test_partial_match_gets_partial_credit():
    job = make_job(requirements=[req("PyTorch"), req("Docker")])
    update = fit_check.run(analyzed_state(profile=make_profile(skills=skills("Deep Learning")), job=job))
    assert update["gap"].partial == ["PyTorch"] and update["gap"].missing == ["Docker"]
    assert update["fit_score"] == 25.0          # (0.5 + 0) / 2 must, no nice group


def test_an_empty_group_gives_no_free_points():
    job = make_job(requirements=[req("Docker"), req("AWS")])      # must only, none matched
    assert fit_check.run(analyzed_state(job=job))["fit_score"] == 0.0
    job = make_job(requirements=[req("Docker", "nice"), req("Git", "nice")])   # nice only
    assert fit_check.run(analyzed_state(job=job))["fit_score"] == 50.0


def test_implied_counts_with_nice():
    job = make_job(requirements=[req("Python"), req("Docker", "implied")])
    breakdown = fit_check.run(analyzed_state(job=job))["events"][0]["data"]
    assert breakdown["nice"]["total"] == 1 and breakdown["must"]["total"] == 1
    assert breakdown["score"] == 75.0


def test_event_shows_the_calculation():
    update = fit_check.run(analyzed_state())
    data = update["events"][0]["data"]
    json.dumps(data)                                        # the checkpointer must be able to save it
    assert data["must"] == {"total": 8, "matched": 7, "partial": 0, "coverage": 0.875}
    assert data["nice"]["matched"] == 2 and data["nice"]["total"] == 6
    assert data["weights"] == {"must": 0.75, "nice": 0.25} and data["partial_credit"] == 0.5
    assert data["matches"]["Power BI"] == "Power BI" and "A/B testing" not in data["matches"]
    assert data["formula"].endswith("= 74.0")


def test_compute_fit_score_reads_the_gap():
    job = make_job(requirements=[req("Python"), req("Git", "nice")])
    gap = GapReport(matched=["python"], partial=["Git"], missing=[], learning_plan=[])
    assert fit_check.compute_fit_score(gap, job) == 87.5     # 0.75 x 1 + 0.25 x 0.5


def test_no_skills_gives_zero():
    assert fit_check.run(analyzed_state(profile=make_profile(skills=[])))["fit_score"] == 0.0


def test_job_without_requirements_gives_full_score():
    assert fit_check.run(analyzed_state(job=make_job(requirements=[])))["fit_score"] == 100.0


def test_missing_profile_raises():
    with pytest.raises(KeyError, match="profile"):
        fit_check.run({"job": make_job()})


def test_wrong_types_raise():
    with pytest.raises(TypeError):
        fit_check.compute_gap({}, make_job())
    with pytest.raises(TypeError):
        fit_check.compute_fit_score({}, make_job())


def test_explain_fit_report_uses_the_cache(tmp_path):
    from scripts.explain_fit import explain, load_cache, save_cache

    save_cache(tmp_path, make_profile(skills=CONCISE_CV), JobAnalysis(**load_fixture("job_phrases")))
    report = explain(*load_cache(tmp_path))
    assert "fit_score = 67.9" in report
    assert "matched  Git | Familiarity with Git" in report and "GitHub" in report
    assert "must : 8 matched + 0 partial of 12" in report
