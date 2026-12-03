"""
Full sessions with every real agent switched on (profile, writer, interview).
Only the LLM calls are stubbed, so no network and no GROQ_API_KEY.
Job Intel and the Critic are still fakes (not written yet).

The sample CV is a backend CV and the fake job is a data-science post, so the fit is low
(about 31/100): each session first answers the low_fit question with "continue".
"""

import pytest

from agents.interview import agent as interview
from agents.writer.llm_schemas import (
    DeltaRepairOutput,
    RepairedBullet,
    WriterBulletOut,
    WriterResumeOut,
    WriterSectionOut,
)
from graph.builder import build_graph
from graph.session import answer_question, get_session_state, start_session
from tests.helpers import JOB_TEXT
from tests.profile.helpers import kinds_in_prompt, out_for_kinds, sample_raw
from tests.test_interview_graph import fake_llm as interview_llm

REAL_MODES = {"profile": "real", "job_intel": "fake", "writer": "real", "critic": "fake", "interview": "real"}

# The fake critic (tests/fixtures/critique_fail.json) flags this exact text as unsupported,
# so the stubbed writer "invents" it in the first draft and the repair must remove it.
UNSUPPORTED = "Ran A/B tests to measure the churn model's impact."
REPAIRED = "Containerized 6 services with Docker and automated deployments with GitHub Actions."


def bullet(text: str, *ids: str) -> WriterBulletOut:
    return WriterBulletOut(text=text, source_ids=list(ids))


class WriterLLM:
    """Stub for agents.writer.agent.structured_call. Ids match what the real Profile agent
    builds from tests/profile/cv_sample_backend_en.txt (exp1_b1..b3, exp2_b1..b2, proj1_b1..b2)."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, schema, system, user):
        self.calls.append({"schema": schema, "user": user})
        if schema is WriterResumeOut:
            return WriterResumeOut(
                version=1,
                summary=bullet("Backend engineer who builds Python APIs with FastAPI and Django.",
                               "exp1_b1", "exp2_b1"),
                sections=[
                    WriterSectionOut(title="Experience", bullets=[
                        bullet("Built FastAPI services handling 2 million requests per day "
                               "with PostgreSQL and Redis.", "exp1_b1"),
                        bullet("Reduced average API latency from 420 ms to 180 ms by adding "
                               "Redis caching.", "exp1_b2"),
                        bullet(UNSUPPORTED, "exp1_b3"),
                    ]),
                    WriterSectionOut(title="Projects", bullets=[
                        bullet("Python bot that scrapes public job feeds and sends daily email "
                               "digests to 300 subscribers.", "proj1_b1"),
                    ]),
                ],
            )
        if schema is DeltaRepairOutput:
            return DeltaRepairOutput(repaired_bullets=[
                RepairedBullet(bullet_id="sec_0_b_2", text=REPAIRED, source_ids=["exp1_b3"]),
            ])
        raise AssertionError(f"unexpected schema {schema}")

    def schemas(self) -> list[str]:
        return [c["schema"].__name__ for c in self.calls]


@pytest.fixture
def writer_llm(monkeypatch) -> WriterLLM:
    """Stub every LLM call of the three real agents; return the writer stub to inspect."""
    monkeypatch.setattr("agents.profile.llm_client.structured_call",
                        lambda schema, system, user: out_for_kinds(kinds_in_prompt(user)))
    monkeypatch.setattr(interview, "structured_call", interview_llm)
    stub = WriterLLM()
    monkeypatch.setattr("agents.writer.agent.structured_call", stub)
    return stub


def start(scenario: str) -> tuple:
    """Start a session and get past the low_fit question."""
    graph = build_graph(scenario=scenario, modes=REAL_MODES)
    question = start_session(graph, scenario, sample_raw(), JOB_TEXT)
    assert question["kind"] == "low_fit"
    return graph, answer_question(graph, scenario, {"continue": True})


def agents_that_ran(graph, session_id: str) -> list[str]:
    events = get_session_state(graph, session_id)["events"]
    return [line["agent"] for line in events if line["agent"] not in ("supervisor", "user")]


def texts(draft) -> list[str]:
    return [b.text for section in draft.sections for b in section.bullets]


def test_happy_path_with_real_agents_runs_to_the_end(writer_llm):
    graph, question = start("happy")
    assert question["kind"] == "approve"

    state = get_session_state(graph, "happy")
    assert state["round"] == 1                                   # counted once, by the Supervisor
    assert state["draft"].version == 1
    assert state["profile"].parse_confidence >= 0.6
    assert writer_llm.schemas() == ["WriterResumeOut"]

    question = answer_question(graph, "happy", {"approved": True})
    answered = 0
    while question is not None:
        assert question["kind"] == "interview_answer"
        answered += 1
        question = answer_question(graph, "happy", {"answer": "I did X, then Y, and the result was Z."})

    state = get_session_state(graph, "happy")
    assert answered == len(state["interview"]) == 7
    assert all(turn.score is not None for turn in state["interview"])
    assert agents_that_ran(graph, "happy")[2:] == ["fit_check", "writer", "critic", "interview",
                                                   *["interview"] * 7]


def test_critic_rejects_once_then_the_writer_repairs_the_draft(writer_llm):
    graph, question = start("critic_rejects_once")
    assert question["kind"] == "approve"

    state = get_session_state(graph, "critic_rejects_once")
    assert state["round"] == 2
    assert state["critique"].passed is True
    assert state["last_critique"].passed is False               # the review the writer repaired from

    # Round 2 was a delta repair: only the flagged bullet was sent and replaced
    assert writer_llm.schemas() == ["WriterResumeOut", "DeltaRepairOutput"]
    assert "sec_0_b_2" in writer_llm.calls[1]["user"]
    draft = state["draft"]
    assert draft.version == 2
    assert UNSUPPORTED not in texts(draft)
    assert REPAIRED in texts(draft)


def test_critic_rejects_always_stops_at_the_round_limit(writer_llm):
    graph, question = start("critic_rejects_always")          # used to raise ValueError (round 4)
    assert question["kind"] == "approve"
    assert "still has notes" in question["text"]

    state = get_session_state(graph, "critic_rejects_always")
    assert state["round"] == 3
    assert agents_that_ran(graph, "critic_rejects_always").count("writer") == 3
    # Round 2 repaired the flagged bullet; round 3 found nothing left to repair (no LLM call)
    assert writer_llm.schemas() == ["WriterResumeOut", "DeltaRepairOutput"]
    assert UNSUPPORTED not in texts(state["draft"])
