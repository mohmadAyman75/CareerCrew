"""Tests for the Member 5 Critic Agent and Match Score engine."""

from unittest.mock import patch

import pytest

from agents.critic import agent as critic
from agents.critic.llm_schemas import ClaimCheckOut, CriticReviewOut
from schemas.critique import Critique
from schemas.job import GapReport, JobAnalysis
from schemas.profile import CandidateProfile
from schemas.resume import TailoredResume
from tests.fakes import load_fixture
from tools.match_score import calculate_match_score


@pytest.fixture
def profile() -> CandidateProfile:
    return CandidateProfile(**load_fixture("profile"))


@pytest.fixture
def job() -> JobAnalysis:
    return JobAnalysis(**load_fixture("job"))


@pytest.fixture
def gap() -> GapReport:
    return GapReport(**load_fixture("gap"))


@pytest.fixture
def draft() -> TailoredResume:
    return TailoredResume(**load_fixture("draft"))


def state(profile, job, gap, draft, **changes):
    value = {
        "session_id": "critic-test",
        "profile": profile,
        "job": job,
        "gap": gap,
        "fit_score": 74.0,
        "draft": draft,
        "round": 1,
    }
    value.update(changes)
    return value


def review_checks(draft: TailoredResume, verdict="supported"):
    claims = critic.collect_claims(draft)
    return CriticReviewOut(
        claim_checks=[
            ClaimCheckOut(
                bullet_id=claim["bullet_id"],
                verdict=verdict,
                reason="The supplied source profile evidence establishes this claim."
                if verdict == "supported"
                else "A detail in the resume is not established by the source.",
            )
            for claim in claims
        ],
        feedback=[] if verdict == "supported" else ["1. Remove unsupported detail."],
        writing_quality_notes=["Keep bullets concise and action-oriented."],
    )


def test_supported_claims_pass(profile, job, gap, draft):
    with patch("agents.critic.agent.structured_call", return_value=review_checks(draft)):
        result = critic.run(state(profile, job, gap, draft))

    critique = result["critique"]
    assert isinstance(critique, Critique)
    assert set(result) == {"critique", "events"}
    assert critique.passed is True
    event = result["events"][0]
    assert event["agent"] == "critic" and event["status"] == "finished"
    assert event["data"]["fallback"] is None and event["data"]["unsupported"] == 0
    assert all(check.verdict == "supported" for check in critique.claim_checks)


def test_partial_claim_is_not_silently_supported(profile, job, gap, draft):
    review = review_checks(draft, verdict="partial")
    with patch("agents.critic.agent.structured_call", return_value=review):
        result = critic.run(state(profile, job, gap, draft))

    critique = result["critique"]
    assert critique.passed is True
    assert any(check.verdict == "partial" for check in critique.claim_checks)
    assert critique.feedback


def test_unsupported_claim_is_rejected(profile, job, gap, draft):
    review = review_checks(draft, verdict="unsupported")
    with patch("agents.critic.agent.structured_call", return_value=review):
        result = critic.run(state(profile, job, gap, draft))

    assert result["critique"].passed is False
    assert any(check.verdict == "unsupported" for check in result["critique"].claim_checks)


def test_invalid_source_id_is_forced_unsupported(profile, job, gap, draft):
    bad = draft.model_copy(deep=True)
    bad.summary = bad.summary.model_copy(update={"source_ids": ["hallucinated_id"]})
    review = review_checks(bad, verdict="supported")

    with patch("agents.critic.agent.structured_call", return_value=review):
        result = critic.run(state(profile, job, gap, bad))

    summary = next(
        check for check in result["critique"].claim_checks
        if check.bullet_text == bad.summary.text
    )
    assert summary.verdict == "unsupported"
    assert "Invalid source_id" in summary.reason


def test_invented_metric_is_forced_unsupported(profile, job, gap, draft):
    bad = draft.model_copy(deep=True)
    bad.summary = bad.summary.model_copy(
        update={"text": "Improved platform revenue by 99 percent."}
    )
    review = review_checks(bad, verdict="supported")

    with patch("agents.critic.agent.structured_call", return_value=review):
        result = critic.run(state(profile, job, gap, bad))

    summary = next(
        check for check in result["critique"].claim_checks
        if check.bullet_text == bad.summary.text
    )
    assert summary.verdict == "unsupported"
    assert "numerical" in summary.reason


def test_missing_claim_verdict_is_unsupported(profile, job, gap, draft):
    empty_review = CriticReviewOut(
        claim_checks=[],
        feedback=[],
        writing_quality_notes=[],
    )
    with patch("agents.critic.agent.structured_call", return_value=empty_review):
        result = critic.run(state(profile, job, gap, draft))

    assert all(check.verdict == "unsupported" for check in result["critique"].claim_checks)


def test_match_score_is_reproducible(profile, job, gap, draft):
    score_a, breakdown_a = calculate_match_score(profile, job, gap, draft)
    score_b, breakdown_b = calculate_match_score(profile, job, gap, draft)
    assert score_a == score_b
    assert breakdown_a == breakdown_b
    assert 0 <= score_a <= 100
    assert set(breakdown_a) == {"must", "nice", "semantic", "seniority", "format"}


def test_empty_profile_makes_every_claim_unsupported(profile, job, gap, draft):
    empty = CandidateProfile(
        headline=None,
        summary=None,
        experiences=[],
        projects=[],
        education=[],
        skills=[],
        certifications=[],
        parse_confidence=0,
    )
    review = review_checks(draft, verdict="supported")
    with patch("agents.critic.agent.structured_call", return_value=review):
        result = critic.run(state(empty, job, gap, draft))
    assert all(check.verdict == "unsupported" for check in result["critique"].claim_checks)


def test_missing_inputs_raise(profile, job, gap, draft):
    with pytest.raises(KeyError, match="profile"):
        critic.run(state(profile, job, gap, draft) | {"profile": None})
    with pytest.raises(KeyError, match="draft"):
        critic.run(state(profile, job, gap, draft) | {"draft": None})
    with pytest.raises(KeyError, match="fit_score"):
        critic.run({**state(profile, job, gap, draft), "fit_score": None})


def test_invalid_weights(profile, job, gap, draft):
    with pytest.raises(ValueError, match="sum"):
        calculate_match_score(
            profile,
            job,
            gap,
            draft,
            weights={"must": 0.2, "nice": 0.2, "semantic": 0.2, "seniority": 0.2, "format": 0.1},
        )


def test_format_validation(profile, job, gap, draft):
    issues = critic.format_issues(draft)
    assert isinstance(issues, list)
    assert issues == []
    bad = draft.model_copy(update={
        "summary": draft.summary.model_copy(update={"text": "I did everything"}),
        "experience": [], "projects": [],
    })
    issues = critic.format_issues(bad)
    assert any("pronouns" in issue for issue in issues)
    assert any("role or project" in issue for issue in issues)


def test_adversarial_dataset_has_40_labeled_cases():
    import json

    from config import ROOT

    path = ROOT / "data" / "eval" / "adversarial" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    assert len(cases) == 40
    assert len({case["id"] for case in cases}) == 40
    assert all(case["ground_truth"] in {"supported", "partial", "unsupported"} for case in cases)


# ---------------- Integration with the Writer, the Supervisor and core/ ----------------

def test_registry_loads_this_run():
    from graph.registry import get_agent

    assert get_agent("critic") is critic.run


def test_llm_client_uses_critic_config_and_core_llm(monkeypatch):
    from agents.critic import llm_client

    seen = {}
    monkeypatch.setattr("core.llm.structured_call", lambda schema, system, user, **kw: seen.update(kw) or "ok")
    assert llm_client.structured_call(CriticReviewOut, "s", "u") == "ok"
    assert seen["models"] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert seen["agent"] == "critic" and seen["temperature"] == 0.0


def test_claims_use_the_writers_bullet_ids(draft):
    ids = [claim["bullet_id"] for claim in critic.collect_claims(draft)]
    assert ids[:3] == ["summary", "role_0_b_0", "role_0_b_1"]
    assert ids[-1] == "project_1_b_0"


def test_parent_ids_are_valid_like_in_the_writer(profile):
    """The Writer accepts any profile id (exp1, proj1, edu1, exp1_b1); the Critic must agree."""
    from agents.writer.agent import extract_profile_facts as writer_ids

    assert critic.collect_valid_profile_ids(profile) == set(writer_ids(profile))


def test_dates_from_the_cited_role_are_not_invented_numbers(profile, job, gap, draft):
    """exp1 ran 2025-07 to 2025-09: "in 2025" is backed by the role the bullet cites."""
    dated = draft.model_copy(deep=True)
    first = dated.experience[0].bullets[0]
    dated.experience[0].bullets[0] = first.model_copy(update={"text": first.text.rstrip(".") + " at Fawry in 2025."})
    with patch("agents.critic.agent.structured_call", return_value=review_checks(dated)):
        result = critic.run(state(profile, job, gap, dated))
    assert all(check.verdict == "supported" for check in result["critique"].claim_checks)


def test_llm_verdict_is_matched_by_bullet_id_in_any_order(profile, job, gap, draft):
    review = review_checks(draft, verdict="supported")
    review = review.model_copy(update={"claim_checks": list(reversed(review.claim_checks))})
    with patch("agents.critic.agent.structured_call", return_value=review):
        result = critic.run(state(profile, job, gap, draft))
    assert all(check.verdict == "supported" for check in result["critique"].claim_checks)


def test_prompt_sends_only_cited_sources_not_the_whole_profile(profile, job, gap, draft):
    seen = {}
    def fake(schema, system, user):
        seen["user"] = user
        return review_checks(draft)
    with patch("agents.critic.agent.structured_call", side_effect=fake):
        critic.run(state(profile, job, gap, draft))
    assert "Cleaned and analyzed 2 million payment transactions" in seen["user"]   # exp1_b1, cited
    assert "Movie Recommender" in seen["user"]                                     # proj2, cited
    assert "parse_confidence" not in seen["user"] and "learning_plan" not in seen["user"]
    assert "{{" not in seen["user"]


def test_llm_down_gives_a_code_only_review_instead_of_crashing(profile, job, gap, draft):
    from core.llm import LLMUnavailableError

    with patch("agents.critic.agent.structured_call", side_effect=LLMUnavailableError("429")):
        result = critic.run(state(profile, job, gap, draft))
    critique = result["critique"]
    assert all(check.verdict == "partial" for check in critique.claim_checks)
    assert all(check.reason == critic.NOT_VERIFIED for check in critique.claim_checks)
    event = result["events"][0]
    assert event["status"] == "failed" and event["data"]["fallback"] == "code_only"


def test_llm_down_still_catches_invented_ids(profile, job, gap, draft):
    from core.llm import LLMUnavailableError

    bad = draft.model_copy(deep=True)
    bad.summary = bad.summary.model_copy(update={"source_ids": ["exp9_b9"]})
    with patch("agents.critic.agent.structured_call", side_effect=LLMUnavailableError("down")):
        result = critic.run(state(profile, job, gap, bad))
    assert result["critique"].passed is False
    assert result["critique"].claim_checks[0].verdict == "unsupported"


def test_low_match_score_fails_and_says_why(profile, job, gap, draft, monkeypatch):
    monkeypatch.setattr(critic, "PASS_THRESHOLD", 99.9)
    with patch("agents.critic.agent.structured_call", return_value=review_checks(draft)):
        result = critic.run(state(profile, job, gap, draft))
    assert result["critique"].passed is False
    assert any("below the pass threshold" in note for note in result["critique"].feedback)


def test_writer_repairs_exactly_the_bullet_the_critic_flagged(profile, job, gap, draft, monkeypatch):
    """Contract check: the Writer's delta_repair finds the Critic's flagged claim by its text."""
    from agents.writer import agent as writer
    from agents.writer.llm_schemas import DeltaRepairOutput, RepairedBullet

    review = review_checks(draft)
    flagged = review.claim_checks[2].model_copy(update={"verdict": "unsupported", "reason": "Not in exp1_b2."})
    review = review.model_copy(update={"claim_checks": [*review.claim_checks[:2], flagged, *review.claim_checks[3:]]})
    with patch("agents.critic.agent.structured_call", return_value=review):
        critique = critic.run(state(profile, job, gap, draft))["critique"]
    assert critique.passed is False

    sent = {}
    def fake_writer(schema, system, user):
        sent["user"] = user
        return DeltaRepairOutput(repaired_bullets=[
            RepairedBullet(bullet_id="role_0_b_1", text="Built a Scikit-learn churn model.", source_ids=["exp1_b2"]),
        ])
    monkeypatch.setattr("agents.writer.agent.structured_call", fake_writer)
    result = writer.run({"profile": profile, "job": job, "gap": gap, "draft": draft, "last_critique": critique})
    assert "role_0_b_1" in sent["user"]
    assert result["draft"].version == 2
    assert result["draft"].experience[0].bullets[1].text == "Built a Scikit-learn churn model."


def test_project_tech_stack_counts_as_evidence(profile):
    """A project's tech line backs a claim such as "built with Streamlit"."""
    projects = [profile.projects[0].model_copy(update={"tech_stack": ["Python", "Streamlit"]}), *profile.projects[1:]]
    facts = critic.extract_profile_facts(profile.model_copy(update={"projects": projects}))
    assert "tech: Python, Streamlit" in facts["proj1"] and "Streamlit" in facts["proj1_b1"]


def test_tracing_is_a_no_op_when_disabled(monkeypatch):
    from observability.tracing import critic_trace

    monkeypatch.delenv("LANGFUSE_TRACING_ENABLED", raising=False)
    with critic_trace("s1", "m") as trace:
        pass
    assert trace["status"] == "success" and trace["agent"] == "critic"
    with pytest.raises(RuntimeError):
        with critic_trace("s1", "m") as trace:
            raise RuntimeError("boom")
    assert trace["status"] == "error"


# ---------------- skill_coverage (shared with graph/fit_check.py) ----------------

def test_skill_coverage_gives_partial_credit_and_ignores_case(job):
    from tools.match_score import skill_coverage, skill_groups

    must = skill_groups(job)["must"]                       # 8 must-haves in the fixture
    gap = GapReport(matched=["python", "SCIKIT-LEARN"], partial=["Power BI"], missing=[], learning_plan=[])
    assert skill_coverage(must, gap, partial_credit=0.5) == pytest.approx(2.5 / 8)
    assert skill_coverage(must, gap, partial_credit=0.0) == pytest.approx(2 / 8)
    assert skill_coverage([], gap) is None


def test_match_score_must_dimension_uses_partial_credit(profile, job, draft):
    gap = GapReport(matched=[], partial=["Python", "SQL"], missing=[], learning_plan=[])
    _, breakdown = calculate_match_score(profile, job, gap, draft)
    assert breakdown["must"] == pytest.approx(100 * 1.0 / 8)   # 2 partials x 0.5 of 8
