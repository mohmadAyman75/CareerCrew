"""Interview agent inside the real graph. The LLM is stubbed, so no network."""

from agents.interview import agent as interview
from agents.interview.llm_schemas import AnswerEvalOut, PlannedQuestion, QuestionPlanOut
from graph.builder import build_graph
from graph.session import answer_question, get_session_state, start_session
from tests.fakes import fake_agents
from tests.helpers import CV_TEXT, JOB_TEXT


def fake_llm(role, schema, system, user):
    if schema is QuestionPlanOut:
        kinds = ["technical"] * 3 + ["behavioral"] * 2 + ["role"] * 2
        return QuestionPlanOut(
            questions=[PlannedQuestion(kind=k, question=f"Question {i}?") for i, k in enumerate(kinds)]
        )
    return AnswerEvalOut(
        relevance=4, depth=4, structure=4, evidence=4, feedback="Good.",
        better_answer_outline=["Add a result."], needs_follow_up=False, follow_up_question=None,
    )


def real_interview_graph():
    return build_graph(agents=fake_agents("happy", ["profile", "job_intel", "writer", "critic"]))


def test_full_interview_runs_to_the_end(monkeypatch):
    monkeypatch.setattr(interview, "structured_call", fake_llm)
    graph = real_interview_graph()

    question = start_session(graph, "iv-test", CV_TEXT, JOB_TEXT)
    assert question["kind"] == "approve"
    question = answer_question(graph, "iv-test", {"approved": True})

    asked = 0
    while question is not None:
        assert question["kind"] == "interview_answer"
        asked += 1
        question = answer_question(graph, "iv-test", {"answer": "I did X, then Y, and the result was Z."})

    turns = get_session_state(graph, "iv-test")["interview"]
    assert asked == len(turns) == 7
    assert all(t.score is not None for t in turns)


def test_user_can_quit_mid_interview(monkeypatch):
    monkeypatch.setattr(interview, "structured_call", fake_llm)
    graph = real_interview_graph()

    start_session(graph, "iv-quit", CV_TEXT, JOB_TEXT)
    answer_question(graph, "iv-quit", {"approved": True})

    assert answer_question(graph, "iv-quit", {"stop": True}) is None
    assert get_session_state(graph, "iv-quit")["stopped"] is True