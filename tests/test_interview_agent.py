"""Tests for the Interview Coach agent. No network: the LLM and interrupt() are stubbed."""

import json

import pytest

from agents.interview import agent as interview
from agents.interview.llm_client import LLMUnavailableError
from agents.interview.llm_schemas import AnswerEvalOut, PlannedQuestion, QuestionPlanOut
from config import ROOT
from schemas.interview import InterviewTurn
from schemas.job import JobAnalysis
from schemas.profile import CandidateProfile

FIXTURES = ROOT / "tests" / "fixtures"


def load(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def state() -> dict:
    return {
        "job": JobAnalysis.model_validate(load("job.json")),
        "profile": CandidateProfile.model_validate(load("profile.json")),
    }


def good_plan() -> QuestionPlanOut:
    kinds = ["technical"] * 3 + ["behavioral"] * 2 + ["role"] * 2
    return QuestionPlanOut(
        questions=[PlannedQuestion(kind=k, question=f"Question {i}?") for i, k in enumerate(kinds)]
    )


def good_eval(**overrides) -> AnswerEvalOut:
    data = dict(
        relevance=4, depth=3, structure=4, evidence=3,
        feedback="Solid answer.", better_answer_outline=["Add a result."],
        needs_follow_up=False, follow_up_question=None,
    )
    data.update(overrides)
    return AnswerEvalOut(**data)


def unscored(n: int = 3) -> list[InterviewTurn]:
    return [
        InterviewTurn(question=f"Q{i}?", kind="technical", answer=None, follow_up=None, score=None)
        for i in range(n)
    ]


def stub_interrupt(monkeypatch, replies: list):
    """interrupt() returns the replies in order and records what was asked."""
    asked = []
    queue = list(replies)

    def fake(payload):
        asked.append(payload)
        return queue.pop(0)

    monkeypatch.setattr(interview, "interrupt", fake)
    return asked


def test_first_call_plans_questions_without_pausing(monkeypatch, state):
    monkeypatch.setattr(interview, "structured_call", lambda *a, **k: good_plan())
    asked = stub_interrupt(monkeypatch, [])

    update = interview.run(state)

    assert 6 <= len(update["interview"]) <= 8
    assert all(t.score is None and t.answer is None for t in update["interview"])
    assert asked == []


def test_llm_down_falls_back_to_question_bank(monkeypatch, state):
    def down(*a, **k):
        raise LLMUnavailableError("no key")

    monkeypatch.setattr(interview, "structured_call", down)

    update = interview.run(state)

    assert 6 <= len(update["interview"]) <= 8
    assert any(t.kind == "technical" for t in update["interview"])


def test_bad_plan_from_llm_is_replaced_by_the_bank(monkeypatch, state):
    one_question = QuestionPlanOut(questions=[PlannedQuestion(kind="role", question="Only one?")])
    monkeypatch.setattr(interview, "structured_call", lambda *a, **k: one_question)

    update = interview.run(state)

    assert len(update["interview"]) >= 6


def test_answer_is_scored_and_saved(monkeypatch, state):
    state["interview"] = unscored()
    monkeypatch.setattr(interview, "structured_call", lambda *a, **k: good_eval())
    asked = stub_interrupt(monkeypatch, [{"answer": "I used pandas to clean the data."}])

    update = interview.run(state)

    first = update["interview"][0]
    assert first.score is not None and first.answer == "I used pandas to clean the data."
    assert update["interview"][1].score is None
    assert asked[0]["kind"] == "interview_answer" and asked[0]["index"] == 1


def test_follow_up_is_saved_first_without_a_score(monkeypatch, state):
    state["interview"] = unscored()
    monkeypatch.setattr(
        interview, "structured_call",
        lambda *a, **k: good_eval(needs_follow_up=True, follow_up_question="Which library?"),
    )
    asked = stub_interrupt(monkeypatch, [{"answer": "Vague."}])

    turn = interview.run(state)["interview"][0]

    assert [a["kind"] for a in asked] == ["interview_answer"]
    assert turn.follow_up == "Which library?" and turn.answer == "Vague." and turn.score is None


def test_follow_up_answer_is_scored_once(monkeypatch, state):
    turns = unscored()
    turns[0] = turns[0].model_copy(update={"answer": "Vague.", "follow_up": "Which library?"})
    state["interview"] = turns
    calls = {"n": 0}

    def scorer(*a, **k):
        calls["n"] += 1
        return good_eval()

    monkeypatch.setattr(interview, "structured_call", scorer)
    asked = stub_interrupt(monkeypatch, [{"answer": "pandas."}])

    turn = interview.run(state)["interview"][0]

    assert [a["kind"] for a in asked] == ["interview_follow_up"]
    assert calls["n"] == 1
    assert turn.score is not None and "pandas." in turn.answer


def test_scores_are_clamped_to_1_to_5(monkeypatch, state):
    state["interview"] = unscored()
    monkeypatch.setattr(interview, "structured_call", lambda *a, **k: good_eval(relevance=9, depth=0))
    stub_interrupt(monkeypatch, [{"answer": "Answer."}])

    score = interview.run(state)["interview"][0].score

    assert score.relevance == 5 and score.depth == 1


def test_llm_down_while_scoring_gives_honest_neutral_scores(monkeypatch, state):
    state["interview"] = unscored()

    def down(*a, **k):
        raise LLMUnavailableError("429")

    monkeypatch.setattr(interview, "structured_call", down)
    stub_interrupt(monkeypatch, [{"answer": "Answer."}])

    score = interview.run(state)["interview"][0].score

    assert (score.relevance, score.depth, score.structure, score.evidence) == (3, 3, 3, 3)
    assert "unavailable" in score.feedback


def test_user_can_stop_the_interview(monkeypatch, state):
    state["interview"] = unscored()
    stub_interrupt(monkeypatch, [{"stop": True}])

    update = interview.run(state)

    assert update["stopped"] is True and "interview" not in update


def test_empty_answer_is_a_bug_and_raises(monkeypatch, state):
    state["interview"] = unscored()
    stub_interrupt(monkeypatch, [{"answer": "   "}])

    with pytest.raises(ValueError):
        interview.run(state)


def test_missing_profile_raises(state):
    del state["profile"]
    with pytest.raises(KeyError):
        interview.run(state)


def test_empty_plan_returns_empty_interview_and_a_failed_event(monkeypatch, state):
    """Regression: an empty plan must not make the Supervisor route here forever."""
    def llm_down(*args, **kwargs):
        raise LLMUnavailableError("down")

    monkeypatch.setattr(interview, "structured_call", llm_down)
    monkeypatch.setattr(interview, "search_question_bank", lambda job, profile, limit: [])
    asked = stub_interrupt(monkeypatch, [])

    result = interview.run(state)

    assert result["interview"] == []
    assert asked == []
    assert result["events"][0]["status"] == "failed"
    assert result["events"][0]["data"] == {"reason": "empty_plan"}
