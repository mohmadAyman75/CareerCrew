"""Tests for the Member 5 Critic Agent and Match Score engine."""

from unittest.mock import patch

import pytest

from agents.critic import agent as critic
from agents.critic.llm_schemas import ClaimCheckOut, CriticReviewOut
from schemas.critique import Critique
from schemas.job import GapReport, JobAnalysis
from schemas.profile import CandidateProfile
from schemas.resume import TailoredResume
from agents.fakes import load_fixture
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
                bullet_text=claim["bullet_text"],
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


def test_empty_profile_profile_profile(profile, job, gap, draft):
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
    bad = TailoredResume.model_construct(
        version=1,
        summary=draft.summary.model_copy(update={"text": "I did everything"}),
        sections=[],
    )
    assert critic.format_issues(bad)


def test_adversarial_dataset_has_40_labeled_cases():
    from agents.fakes import ROOT

    import json
    from pathlib import Path

    path = Path(ROOT) / "data" / "eval" / "adversarial" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    assert len(cases) == 40
    assert len({case["id"] for case in cases}) == 40
    assert all(case["ground_truth"] in {"supported", "partial", "unsupported"} for case in cases)
