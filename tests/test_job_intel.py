"""Tests for the Job Intelligence agent (Member 3). The LLM is always stubbed."""

import pytest

from agents.fakes import load_fixture
from agents.job_intel import agent as job_intel
from agents.job_intel.llm_schemas import JobAnalysisOut, RequirementOut
from core.llm import LLMUnavailableError
from schemas.job import JobAnalysis
from tests.helpers import JOB_TEXT


def fixture_out(**changes) -> JobAnalysisOut:
    """tests/fixtures/job.json as the LLM would return it (no esco_id)."""
    data = load_fixture("job")
    data["requirements"] = [
        RequirementOut(raw=r["raw"], label=r["label"], importance=r["importance"]) for r in data["requirements"]
    ]
    return JobAnalysisOut(**{**data, **changes})


class FakeLLM:
    def __init__(self, reply: JobAnalysisOut) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def __call__(self, schema, system, user):
        self.calls.append({"schema": schema, "system": system, "user": user})
        return self.reply


@pytest.fixture
def fake_llm(monkeypatch) -> FakeLLM:
    stub = FakeLLM(fixture_out())
    monkeypatch.setattr(job_intel, "structured_call", stub)
    return stub


def run(**state):
    return job_intel.run({"job_text": JOB_TEXT, **state})


# ---------------- Node contract ----------------

def test_returns_only_its_own_keys_and_a_valid_job(fake_llm):
    result = run()
    assert set(result) == {"job", "events"}
    job = result["job"]
    assert isinstance(job, JobAnalysis)
    assert job == JobAnalysis(**load_fixture("job"))          # every fixture skill is in job_01.txt
    assert all(r.esco_id is None for r in job.requirements)


def test_event_follows_the_profile_convention(fake_llm):
    event = run()["events"][0]
    assert event["agent"] == "job_intel" and event["status"] == "finished"
    assert event["data"] == {"requirements": 14, "must": 8, "dropped_ungrounded": [], "warnings": []}
    assert "Junior Data Scientist" in event["message"]


def test_one_llm_call_with_static_rules_first_and_the_post_last(fake_llm):
    run()
    assert len(fake_llm.calls) == 1
    call = fake_llm.calls[0]
    assert call["schema"] is JobAnalysisOut
    assert "Hard rules" in call["system"] and "NileBasket" not in call["system"]
    assert call["user"].rstrip().endswith("</job_post>")
    assert "NileBasket" in call["user"] and "{{job_text}}" not in call["user"]


def test_missing_job_text_is_our_bug():
    with pytest.raises(KeyError, match="job_text"):
        job_intel.run({})


def test_llm_failure_is_not_hidden(monkeypatch):
    def down(schema, system, user):
        raise LLMUnavailableError("429 on every model")
    monkeypatch.setattr(job_intel, "structured_call", down)
    with pytest.raises(LLMUnavailableError):
        run()


def test_not_a_job_post_is_reported_not_raised(fake_llm):
    fake_llm.reply = JobAnalysisOut(is_valid_job_post=False, title="", seniority="junior",
                                    min_years=None, requirements=[], responsibilities=[])
    result = run(job_text="A recipe for koshari. " * 20)
    assert result["job"].is_valid_job_post is False
    assert result["events"][0]["status"] == "failed"
    assert "no_requirements" not in result["events"][0]["data"]["warnings"]


# ---------------- Code checks on the LLM answer ----------------

def test_invented_requirement_is_dropped(fake_llm):
    invented = RequirementOut(raw="5 years of Kubernetes operations", label="Kubernetes", importance="must")
    fake_llm.reply = fixture_out(requirements=[*fixture_out().requirements, invented])
    result = run()
    assert "Kubernetes" not in [r.label for r in result["job"].requirements]
    assert result["events"][0]["data"]["dropped_ungrounded"] == ["5 years of Kubernetes operations"]


def test_duplicate_skills_merge_and_must_wins(fake_llm):
    fake_llm.reply = fixture_out(requirements=[
        RequirementOut(raw="using Docker", label="Docker", importance="nice"),
        RequirementOut(raw="Python", label="Python", importance="nice"),
        RequirementOut(raw="Strong programming skills in Python", label="python", importance="must"),
    ])
    reqs = run()["job"].requirements                          # "python" == "Python": one skill
    assert [(r.raw, r.importance) for r in reqs] == [
        ("using Docker", "nice"), ("Strong programming skills in Python", "must"),
    ]


def test_blank_label_falls_back_to_none(fake_llm):
    fake_llm.reply = fixture_out(requirements=[RequirementOut(raw="solid SQL", label="  ", importance="must")])
    req = run()["job"].requirements[0]
    assert req.label is None and req.raw == "solid SQL"


@pytest.mark.parametrize("years, expected", [(0, 0), (3, 3), (-1, None), (99, None), (None, None)])
def test_min_years_out_of_range_becomes_none(fake_llm, years, expected):
    fake_llm.reply = fixture_out(min_years=years)
    assert run()["job"].min_years == expected


def test_responsibilities_are_cleaned(fake_llm):
    fake_llm.reply = fixture_out(responsibilities=["  Build models. ", "", "Build models.", "Ship APIs."])
    assert run()["job"].responsibilities == ["Build models.", "Ship APIs."]


def test_valid_post_without_requirements_warns(fake_llm):
    fake_llm.reply = fixture_out(requirements=[])
    assert run()["events"][0]["data"]["warnings"] == ["no_requirements"]


def test_is_grounded_counts_words_not_exact_phrases():
    post = job_intel._words("Hands-on experience with Pandas and Scikit-learn.")
    assert job_intel.is_grounded("Hands-on experience with Scikit-learn", post)
    assert not job_intel.is_grounded("Kubernetes and Terraform", post)
    assert not job_intel.is_grounded("   ", post)


# ---------------- Text compaction ----------------

def test_short_post_only_loses_blank_space():
    text, warnings = job_intel.compact_job_text("Data Engineer\n\n   - Python   and SQL  \n", max_chars=100)
    assert text == "Data Engineer\n- Python and SQL" and warnings == []


def test_long_post_drops_boilerplate_before_cutting():
    post = "\n".join([
        "Data Engineer", "Requirements", "- Python", "- SQL",
        "What We Offer", "- Free lunch " + "x" * 80, "- Gym",
        "Nice to Have", "- Spark",
    ])
    text, warnings = job_intel.compact_job_text(post, max_chars=80, skip_headings=["what we offer"])
    assert "Free lunch" not in text and "- Spark" in text
    assert warnings == ["dropped_boilerplate_sections"]


def test_still_too_long_is_cut_on_a_line_boundary():
    post = "\n".join(f"- requirement number {i}" for i in range(20))
    text, warnings = job_intel.compact_job_text(post, max_chars=100, skip_headings=[])
    assert len(text) <= 100 and text.endswith(text.splitlines()[-1])
    assert all(line.startswith("- requirement number ") for line in text.splitlines())
    assert warnings == ["truncated"]


def test_sample_job_fits_without_compaction():
    text, warnings = job_intel.compact_job_text(JOB_TEXT)
    assert warnings == [] and "What We Offer" in text


# ---------------- Wiring ----------------

def test_llm_client_uses_job_intel_config_and_core_llm(monkeypatch):
    from agents.job_intel import llm_client

    seen = {}
    monkeypatch.setattr("core.llm.structured_call", lambda schema, system, user, **kw: seen.update(kw) or "ok")
    assert llm_client.structured_call(JobAnalysisOut, "s", "u") == "ok"
    assert seen["models"] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    assert seen["reasoning_effort"] == "low" and seen["temperature"] == 0.0
    assert seen["agent"] == "job_intel" and seen["fallback_on"] == "any"


def test_registry_loads_this_run():
    from graph.registry import get_agent

    modes = {"profile": "fake", "job_intel": "real", "writer": "fake", "critic": "fake", "interview": "fake"}
    assert get_agent("job_intel", modes=modes) is job_intel.run
