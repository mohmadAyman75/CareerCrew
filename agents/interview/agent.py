"""
agent.py: the Interview Coach agent (Agent 6, Member 6).

Contract (one turn per call, the Supervisor calls us again while INTERVIEWING):
    1st call   state["interview"] is empty -> plan 6-8 questions, return them unanswered.
    next calls take the first unscored turn, ask it with interrupt(), score the answer,
               return the full updated list.

interrupt payload (what the UI receives):
    {"kind": "interview_answer",   "text": <question>, "index": i, "total": n}
    {"kind": "interview_follow_up", "text": <follow-up>, "index": i, "total": n}
The UI resumes with {"answer": "<text>"}  (or {"stop": True} to quit).
"""

import json
from pathlib import Path

from langgraph.types import interrupt

from agents.interview.llm_client import LLMUnavailableError, structured_call
from agents.interview.llm_schemas import AnswerEvalOut, QuestionPlanOut
from core.events import make_event
from core.prompts import read_prompt
from graph.validate import require_dict
from schemas.interview import AnswerScore, InterviewTurn
from tools.interview.question_bank import search_question_bank
from tools.interview.scoring import score_answer

PROMPTS = Path(__file__).parent / "prompts"
MIN_QUESTIONS, MAX_QUESTIONS = 6, 8
AGENT = "interview"


def _prompt(name: str) -> str:
    return read_prompt(PROMPTS, name)


def _event(message: str) -> dict:
    return make_event(AGENT, message)


def _clamp(value: int) -> int:
    return max(1, min(5, int(value)))


# ---------------- Compact context (never the full CV) ----------------

def _job_context(job) -> dict:
    return {
        "title": job.title,
        "seniority": job.seniority,
        "must_have": [r.label or r.raw for r in job.requirements if r.importance == "must"],
        "nice_to_have": [r.label or r.raw for r in job.requirements if r.importance == "nice"],
        "responsibilities": job.responsibilities[:6],
    }


def _profile_context(profile) -> dict:
    return {
        "experiences": [
            {"title": e.title, "organization": e.organization, "bullets": [b.text for b in e.bullets[:3]]}
            for e in profile.experiences[:4]
        ],
        "projects": [
            {"title": p.title, "bullets": [b.text for b in p.bullets[:3]]} for p in profile.projects[:3]
        ],
        "skills": [s.label or s.raw for s in profile.skills[:20]],
    }


# ---------------- Planning ----------------

def _valid_plan(questions: list[dict]) -> bool:
    kinds = [q["kind"] for q in questions]
    return (
        MIN_QUESTIONS <= len(questions) <= MAX_QUESTIONS
        and kinds.count("technical") >= 2
        and kinds.count("behavioral") >= 1
        and all(q["question"].strip() for q in questions)
    )


def plan_questions(state: dict) -> list[InterviewTurn]:
    """LLM plan first; if it fails or breaks the rules, use the deterministic question bank."""
    job, profile = state["job"], state["profile"]
    questions: list[dict] = []

    try:
        user = json.dumps(
            {"job": _job_context(job), "candidate": _profile_context(profile)}, ensure_ascii=False
        )
        plan = structured_call(
            "planner", QuestionPlanOut, _prompt("system.md") + "\n\n" + _prompt("question_planner.md"), user
        )
        questions = [{"kind": q.kind, "question": q.question.strip()} for q in plan.questions]
    except LLMUnavailableError:
        questions = []

    if not _valid_plan(questions):
        questions = search_question_bank(job, profile, limit=MAX_QUESTIONS)

    return [
        InterviewTurn(question=q["question"], kind=q["kind"], answer=None, follow_up=None, score=None)
        for q in questions[:MAX_QUESTIONS]
    ]


# ---------------- Scoring ----------------

def evaluate(state: dict, turn: InterviewTurn, answer: str) -> AnswerEvalOut:
    """Score one answer. If the LLM is down, return neutral scores that say so honestly."""
    user = json.dumps(
        {
            "job": _job_context(state["job"]),
            "candidate": _profile_context(state["profile"]),
            "question": turn.question,
            "kind": turn.kind,
            "answer": answer,
            "follow_up_already_asked": turn.follow_up is not None,
        },
        ensure_ascii=False,
    )
    try:
        return structured_call(
            "scorer", AnswerEvalOut, _prompt("system.md") + "\n\n" + _prompt("answer_evaluator.md"), user
        )
    except LLMUnavailableError:
        return AnswerEvalOut(
            relevance=3, depth=3, structure=3, evidence=3,
            feedback="Automatic scoring was unavailable, so these are neutral placeholder scores.",
            better_answer_outline=["Add a concrete example from your own experience.",
                                   "State the result of your work."],
            needs_follow_up=False,
            follow_up_question=None,
        )


def to_score(result: AnswerEvalOut) -> AnswerScore:
    return score_answer(
        relevance=_clamp(result.relevance),
        depth=_clamp(result.depth),
        structure=_clamp(result.structure),
        evidence=_clamp(result.evidence),
        feedback=result.feedback,
        better_answer_outline=[p for p in result.better_answer_outline if p.strip()][:5],
    )


# ---------------- The graph node ----------------

def _ask(kind: str, text: str, index: int, total: int) -> str | None:
    """Pause for the user's answer. Return the text, or None if the user quit."""
    reply = interrupt({"kind": kind, "text": text, "index": index, "total": total})
    if not isinstance(reply, dict):
        raise TypeError(f"The interview answer must be a dict, got {type(reply).__name__}")
    if reply.get("stop") is True:
        return None
    answer = reply.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("The interview answer needs a non-empty 'answer' string")
    return answer.strip()


def run(state: dict) -> dict:
    """Graph node: plan on the first call, then run one question per call."""
    require_dict(state, "interview.run")
    for key in ("job", "profile"):
        if state.get(key) is None:
            raise KeyError(f"interview.run() needs state['{key}']")

    turns: list[InterviewTurn] = list(state.get("interview") or [])

    # First call: plan only, so the plan is saved before any pause.
    if not turns:
        turns = plan_questions(state)
        if not turns:
            # Never loop: the Supervisor reads an empty interview as finished (phase.py: DONE).
            return {"interview": [], "events": [make_event(
                AGENT, "No interview questions could be prepared.", status="failed",
                data={"reason": "empty_plan"})]}
        return {"interview": turns, "events": [_event(f"Planned {len(turns)} interview questions.")]}

    index = next((i for i, t in enumerate(turns) if t.score is None), None)
    if index is None:
        return {"events": [_event("The interview is already finished.")]}

    turn, total = turns[index], len(turns)

    # Second half of a turn: the follow-up was already asked for, now ask it and score once.
    if turn.follow_up is not None and turn.answer is not None:
        extra = _ask("interview_follow_up", turn.follow_up, index + 1, total)
        if extra is None:
            return {"stopped": True, "events": [_event("The user left the interview.")]}
        full_answer = f"{turn.answer}\n\nFollow-up answer: {extra}"
        result = evaluate(state, turn, full_answer)
        turns[index] = turn.model_copy(update={"answer": full_answer, "score": to_score(result)})
        return {"interview": turns, "events": [_event(f"Scored question {index + 1} of {total}.")]}

    # First half: ask the question and score the answer.
    answer = _ask("interview_answer", turn.question, index + 1, total)
    if answer is None:
        return {"stopped": True, "events": [_event("The user left the interview.")]}

    result = evaluate(state, turn, answer)

    if result.needs_follow_up and result.follow_up_question and result.follow_up_question.strip():
        turns[index] = turn.model_copy(
            update={"answer": answer, "follow_up": result.follow_up_question.strip()}
        )
        return {"interview": turns, "events": [_event(f"Asking a follow-up on question {index + 1}.")]}

    turns[index] = turn.model_copy(update={"answer": answer, "score": to_score(result)})
    return {"interview": turns, "events": [_event(f"Scored question {index + 1} of {total}.")]}