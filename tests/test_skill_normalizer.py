"""Tests for tools/skill_normalizer.py (deterministic skill matching, configs/skills.yaml)."""

import pytest

from config import load_yaml
from schemas.job import SkillRequirement
from schemas.profile import Skill
from tools import skill_normalizer as sn
from tools.skill_normalizer import SkillVocabulary


def skills(*raws: str) -> list[Skill]:
    return [Skill(raw=raw, esco_id=None, label=None, evidence_ids=[]) for raw in raws]


def req(label: str | None, raw: str | None = None, importance: str = "must") -> SkillRequirement:
    return SkillRequirement(raw=raw or label, esco_id=None, label=label, importance=importance)


def status(requirement: SkillRequirement, *cv_skills: str) -> str:
    return sn.match_requirement(requirement, sn.candidate_terms(skills(*cv_skills))).status


# ---------------- normalize_text / canonical ----------------

@pytest.mark.parametrize("text, expected", [
    ("Scikit-Learn!", "scikit learn"),
    ("C++ and C#", "c++ and c#"),
    ("Node.js.", "node.js"),
    ("A/B Testing", "a/b testing"),
    ("Data Structures & Algorithms", "data structures and algorithms"),
    ("  Power   BI ", "power bi"),
])
def test_normalize_text(text, expected):
    assert sn.normalize_text(text) == expected


def test_normalize_text_rejects_non_strings():
    with pytest.raises(TypeError):
        sn.normalize_text(None)


@pytest.mark.parametrize("variant, canonical_name", [
    ("sklearn", "scikit learn"), ("Scikit-learn", "scikit learn"),
    ("postgres", "postgresql"), ("PostgreSQL", "postgresql"),
    ("TF", "tensorflow"), ("TensorFlow", "tensorflow"),
    ("GitHub", "git"), ("NLP", "natural language processing"), ("CV", "computer vision"),
    ("LLMs", "llm applications"), ("LLM", "llm applications"),
    ("PySpark", "apache spark"), ("A/B tests", "a/b testing"),
    ("Hands-on experience with Pandas", "pandas"), ("at least one deep learning framework", "deep learning"),
    ("transformer models", "transformers"),
])
def test_aliases_and_filler_give_one_canonical_name(variant, canonical_name):
    assert sn.canonical(variant) == canonical_name


def test_unknown_skill_is_kept_cleaned():
    assert sn.canonical("Quantum Basket Weaving") == "quantum basket weaving"
    assert sn.canonical("strong skills") == ""


# ---------------- CV side ----------------

def test_parenthetical_skill_gives_every_part_and_its_family():
    terms = sn.skill_terms("Transformers (AraBERT)")
    assert {"transformers", "arabert"} <= set(terms)
    expanded = set(sn.expand(terms))
    assert {"bert", "natural language processing"} <= expanded


def test_entry_lists_are_split():
    assert {"natural language processing", "transformers", "bert"} <= set(sn.skill_terms("NLP: Transformers, BERT"))
    assert {"excel", "power bi"} <= set(sn.skill_terms("Excel/Power BI"))
    assert sn.skill_terms("A/B Testing") == ["a/b testing"]


def test_candidate_terms_remember_the_cv_wording():
    terms = sn.candidate_terms(skills("Transformers (AraBERT)", "GitHub"))
    assert terms["bert"] == "Transformers (AraBERT)"
    assert terms["git"] == "GitHub"


def test_label_and_raw_both_count():
    skill = Skill(raw="sklearn", esco_id=None, label="Machine Learning", evidence_ids=[])
    assert {"scikit learn", "machine learning"} <= set(sn.candidate_terms([skill]))


# ---------------- matching ----------------

@pytest.mark.parametrize("requirement, cv_skill", [
    (req("Scikit-learn"), "sklearn"),
    (req("sklearn"), "Scikit-Learn"),
    (req("PostgreSQL"), "postgres"),
    (req("TensorFlow"), "TF"),
    (req("Git"), "GitHub"),
    (req("Natural Language Processing"), "NLP"),
    (req("Computer Vision"), "CV"),
    (req("LLM applications"), "LLMs"),
    (req("BERT"), "Transformers (AraBERT)"),
    (req("SQL"), "PostgreSQL"),
    (req("Vector databases"), "ChromaDB"),
])
def test_aliases_and_families_match(requirement, cv_skill):
    assert status(requirement, cv_skill) == "matched"


@pytest.mark.parametrize("cv_skill", ["Power BI", "Plotly"])
def test_such_as_x_or_y_is_met_by_either_example(cv_skill):
    requirement = req("Data visualization tools such as Power BI or Plotly")
    assert status(requirement, cv_skill) == "matched"


@pytest.mark.parametrize("cv_skill", ["PyTorch", "TensorFlow"])
def test_one_of_listed_frameworks_is_enough(cv_skill):
    # Job Intel labels alternatives with the first one; the raw keeps the list
    requirement = req("PyTorch", "at least one deep learning framework (PyTorch or TensorFlow)")
    assert status(requirement, cv_skill) == "matched"


def test_or_alternatives_in_the_raw_text():
    requirement = req("LangChain", "LLM applications with LangChain or LlamaIndex", "nice")
    assert status(requirement, "LlamaIndex") == "matched"
    assert status(requirement, "LLMs") == "matched"


def test_category_or_broader_skill_is_only_partial():
    framework = req("PyTorch", "at least one deep learning framework (PyTorch or TensorFlow)")
    assert status(framework, "Deep Learning") == "partial"
    assert status(req("PostgreSQL"), "SQL") == "partial"
    assert status(req("PyTorch"), "TensorFlow") == "partial"       # sibling under deep learning
    assert status(req("Data visualization tools such as Power BI"), "Data Visualization") == "partial"


def test_a_distant_ancestor_is_not_partial():
    assert status(req("PyTorch"), "Machine Learning") == "missing"


@pytest.mark.parametrize("requirement", [
    req("Docker"), req("AWS", "cloud ML platforms, preferably AWS (SageMaker, S3)"),
    req("A/B testing", "running and analyzing A/B tests"), req("Apache Spark", "Apache Spark (PySpark)"),
    req("Statistics"),
])
def test_real_gaps_stay_missing(requirement):
    cv = ("Python", "SQL", "PyTorch", "Power BI", "Transformers (AraBERT)", "GitHub", "FastAPI", "Excel")
    assert status(requirement, *cv) == "missing"


def test_plain_raw_prose_does_not_lend_another_skill():
    # raw copied from a line that names two skills: Python must not satisfy the SQL requirement
    requirement = req("SQL", "Strong programming skills in Python and solid SQL")
    assert status(requirement, "Python") == "missing"


def test_exact_only_names_do_not_match_inside_phrases():
    assert sn.VOCABULARY.scan("we go to market fast") == []
    assert sn.VOCABULARY.scan("cloud ML platforms") == []
    assert status(req("AWS", "cloud ML platforms, preferably AWS"), "ML") == "missing"
    assert status(req("R"), "R") == "matched"


def test_unknown_skills_match_only_on_the_same_cleaned_text():
    assert status(req("Quantum Basket Weaving"), "quantum basket-weaving") == "matched"
    assert status(req("Quantum Basket Weaving"), "Basket Weaving") == "missing"


def test_match_reports_the_cv_skill_and_the_link():
    match = sn.match_requirement(req("BERT", importance="nice"), sn.candidate_terms(skills("Transformers (AraBERT)")))
    assert (match.requirement, match.importance, match.status) == ("BERT", "nice", "matched")
    assert match.matched_by == "Transformers (AraBERT)" and match.via == "bert"


def test_match_requirements_keeps_the_job_order():
    result = sn.match_requirements(skills("Docker"), [req("Python"), req("Docker")])
    assert [m.status for m in result] == ["missing", "matched"]


# ---------------- config ----------------

def test_the_shipped_config_loads():
    vocabulary = SkillVocabulary(load_yaml("skills.yaml"))
    assert 0 <= vocabulary.partial_credit <= 1
    assert sn.PARTIAL_CREDIT == vocabulary.partial_credit


def small_config(**changes) -> dict:
    config = {"aliases": {"git": ["github"]}, "families": {"pytorch": ["deep learning"]},
              "exact_only": [], "filler": ["with"], "partial_credit": 0.5}
    return {**config, **changes}


def test_a_custom_vocabulary_works():
    vocabulary = SkillVocabulary(small_config())
    assert vocabulary.canonical("with GitHub") == "git"
    assert vocabulary.expand(["pytorch"]) == ["pytorch", "deep learning"]


@pytest.mark.parametrize("changes, message", [
    ({"aliases": {"git": ["x"], "svn": ["x"]}}, "alias of both"),
    ({"aliases": ["git"]}, "aliases"),
    ({"families": {"pytorch": "deep learning"}}, "families.pytorch"),
    ({"filler": "with"}, "filler"),
    ({"partial_credit": 2}, "partial_credit"),
    ({"partial_credit": True}, "partial_credit"),
])
def test_a_bad_config_is_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        SkillVocabulary(small_config(**changes))


def test_family_cycles_do_not_loop():
    vocabulary = SkillVocabulary(small_config(families={"a1": ["b1"], "b1": ["a1"]}))
    assert vocabulary.ancestors("a1") == ["b1"]
