"""
Full sessions with the real agents switched on. Only the LLM calls are stubbed, so no
network and no GROQ_API_KEY. The first tests keep Job Intel and the Critic fake, because the
fake critic's scenarios (critic_rejects_once/always) pin the rejection rounds; the last part
of the file runs all five agents real.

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


def test_writer_that_keeps_inventing_an_id_does_not_crash_the_session(writer_llm, monkeypatch):
    """Both attempts cite an id the profile does not have: the bullet is dropped, the session goes on."""
    good = writer_llm(WriterResumeOut, "", "")
    invented = good.model_copy(update={"sections": [
        *good.sections,
        WriterSectionOut(title="Leadership", bullets=[bullet("Led a team of 12 engineers.", "exp9_b9")]),
    ]})
    calls = []
    monkeypatch.setattr("agents.writer.agent.structured_call",
                        lambda schema, system, user: calls.append(user) or invented)

    graph, question = start("happy")
    assert question["kind"] == "approve"

    state = get_session_state(graph, "happy")
    assert len(calls) == 2                                       # one retry with feedback
    assert "exp9_b9" in calls[1]
    assert "Led a team of 12 engineers." not in texts(state["draft"])
    writer_event = next(e for e in state["events"] if e["agent"] == "writer")
    assert writer_event["data"]["fallback"] == "dropped_ungrounded"


def test_empty_interview_plan_ends_the_session(writer_llm, monkeypatch):
    """Regression: an empty plan used to send the Supervisor back to the interview forever."""
    monkeypatch.setattr(interview, "plan_questions", lambda state: [])

    graph, question = start("happy")
    assert question["kind"] == "approve"
    assert answer_question(graph, "happy", {"approved": True}) is None   # finished, no loop

    state = get_session_state(graph, "happy")
    assert state["interview"] == []
    assert agents_that_ran(graph, "happy").count("interview") == 1


# ---------------- All five agents real (Job Intel and the Critic too) ----------------

ALL_REAL_MODES = REAL_MODES | {"job_intel": "real", "critic": "real"}


@pytest.fixture
def job_llm(writer_llm, monkeypatch):
    """Job Intel answers with tests/fixtures/job.json (whose skills are all in job_01.txt)."""
    from tests.test_job_intel import FakeLLM, fixture_out

    stub = FakeLLM(fixture_out())
    monkeypatch.setattr("agents.job_intel.agent.structured_call", stub)
    return stub


class CriticLLM:
    """Stub for agents.critic.agent.structured_call: flags UNSUPPORTED, supports everything else."""

    def __init__(self) -> None:
        self.reviews = 0

    def __call__(self, schema, system, user):
        import json
        import re

        from agents.critic.llm_schemas import ClaimCheckOut, CriticReviewOut

        self.reviews += 1
        claims = json.loads(re.findall(r"```json\n(.*?)\n```", user, re.S)[-1])
        return CriticReviewOut(
            claim_checks=[
                ClaimCheckOut(
                    bullet_id=claim["bullet_id"],
                    bullet_text=claim["bullet_text"],
                    verdict="unsupported" if claim["bullet_text"] == UNSUPPORTED else "supported",
                    reason="No source mentions A/B tests." if claim["bullet_text"] == UNSUPPORTED
                    else "Stated in the cited source.",
                )
                for claim in claims
            ],
            feedback=[],
            writing_quality_notes=[],
        )


@pytest.fixture
def critic_llm(job_llm, monkeypatch) -> CriticLLM:
    stub = CriticLLM()
    monkeypatch.setattr("agents.critic.agent.structured_call", stub)
    return stub


def start_all_real(session_id: str) -> tuple:
    graph = build_graph(scenario="happy", modes=ALL_REAL_MODES)
    question = start_session(graph, session_id, sample_raw(), JOB_TEXT)
    assert question["kind"] == "low_fit"
    return graph, answer_question(graph, session_id, {"continue": True})


def test_real_critic_rejects_the_invented_bullet_and_passes_the_repair(writer_llm, critic_llm, monkeypatch):
    monkeypatch.setattr("agents.critic.agent.PASS_THRESHOLD", 0.0)    # judge only the facts here
    graph, question = start_all_real("real-critic")
    assert question["kind"] == "approve"

    state = get_session_state(graph, "real-critic")
    assert state["round"] == 2 and critic_llm.reviews == 2
    assert state["last_critique"].passed is False
    assert [c.verdict for c in state["last_critique"].claim_checks].count("unsupported") == 1
    assert state["critique"].passed is True
    # The Writer found the Critic's flagged claim and repaired only that bullet
    assert writer_llm.schemas() == ["WriterResumeOut", "DeltaRepairOutput"]
    assert UNSUPPORTED not in texts(state["draft"]) and REPAIRED in texts(state["draft"])
    # Every number the stub Writer used (2 million, 420 ms, 6 services, 300) is in the real CV
    assert all(c.verdict == "supported" for c in state["critique"].claim_checks)


def test_real_critic_low_match_score_ends_at_the_round_limit(writer_llm, critic_llm):
    """Backend CV vs data-science job: the Match Score stays under 75 every round, so the loop
    must stop at max_rounds and ask the user, not crash or loop."""
    graph, question = start_all_real("low-score")
    assert question["kind"] == "approve"
    assert "still has notes" in question["text"]

    state = get_session_state(graph, "low-score")
    assert state["round"] == 3 and critic_llm.reviews == 3
    assert state["critique"].passed is False
    assert state["critique"].match_score < 75
    assert any("below the pass threshold" in note for note in state["critique"].feedback)


def test_real_critic_with_the_llm_down_does_not_crash_the_session(writer_llm, job_llm, monkeypatch):
    from core.llm import LLMUnavailableError

    def down(schema, system, user):
        raise LLMUnavailableError("429 on every model")

    monkeypatch.setattr("agents.critic.agent.structured_call", down)
    graph, question = start_all_real("critic-down")
    assert question["kind"] == "approve"

    events = [e for e in get_session_state(graph, "critic-down")["events"] if e["agent"] == "critic"]
    assert events and all(e["data"]["fallback"] == "code_only" for e in events)


def test_all_five_real_agents_run_a_full_session(writer_llm, job_llm, critic_llm, monkeypatch):
    monkeypatch.setattr("agents.critic.agent.PASS_THRESHOLD", 0.0)
    graph, question = start_all_real("all-real")
    assert question["kind"] == "approve"
    question = answer_question(graph, "all-real", {"approved": True})
    while question is not None:
        question = answer_question(graph, "all-real", {"answer": "I did X, then Y, and the result was Z."})

    state = get_session_state(graph, "all-real")
    assert len(job_llm.calls) == 1                                 # one Job Intel call per session
    assert state["job"].title == "Junior Data Scientist"
    assert all(turn.score is not None for turn in state["interview"])
    ran = agents_that_ran(graph, "all-real")
    assert sorted(ran[:2]) == ["job_intel", "profile"]             # the parallel start
    assert ran[2:6] == ["fit_check", "writer", "critic", "writer"]
    job_event = next(e for e in state["events"] if e["agent"] == "job_intel")
    assert job_event["status"] == "finished" and job_event["data"]["requirements"] == 14


def test_real_job_intel_rejecting_the_post_asks_the_user(job_llm):
    job_llm.reply = job_llm.reply.model_copy(update={"is_valid_job_post": False})
    graph = build_graph(scenario="happy", modes=ALL_REAL_MODES)
    question = start_session(graph, "not-a-job", sample_raw(), JOB_TEXT)
    assert question["kind"] == "not_a_job"
