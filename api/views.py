"""
views.py  —  turn a session's graph state into the JSON the UI reads (pure functions, no I/O).

    {session_id, status, stage, stage_label, activity, question, error, result}

status  running | awaiting_answer | completed | error
stage   0 Extracting Profile · 1 Skill Fit Check · 2 Tailoring & Reviewing · 3 Mock Interview · 4 all done
result  None until the Writer made a draft; then the fit, the skill gap, the draft and the interview so far
"""

from typing import Any

from agents.supervisor import phase as phases
from schemas.critique import Critique
from schemas.interview import InterviewTurn
from schemas.job import GapReport
from schemas.resume import TailoredResume
from tools.docx_export import contact_meta
from tools.interview.scoring import calculate_overall_score
from tools.pii import ContactBlock

STAGES = ("Extracting Profile", "Skill Fit Check", "Tailoring & Reviewing", "Mock Interview")
STAGE_OF_PHASE = {
    phases.START: 0,
    phases.ANALYZED: 1,
    phases.READY_TO_WRITE: 2,
    phases.DRAFTED: 2,
    phases.PASSED: 2,
    phases.REJECTED: 2,
    phases.INTERVIEWING: 3,
    phases.DONE: 4,
}
RUNNING, AWAITING, COMPLETED, ERROR = "running", "awaiting_answer", "completed", "error"


def stage_of(state: dict) -> int:
    """The stepper position (0-4) for this state."""
    if not state:
        return 0
    stage = STAGE_OF_PHASE[phases.detect_phase(state)]
    if state.get("approved") and stage < 3:      # approved: the interview is being planned
        stage = 3
    return stage


def session_view(session_id: str, state: dict, *, running: bool, error: str | None,
                 question: dict | None, contact: ContactBlock, pdf_available: bool) -> dict[str, Any]:
    """The JSON the UI polls (see the module docstring)."""
    if error:
        status = ERROR
    elif running:
        status = RUNNING
    elif question is not None:
        status = AWAITING
    else:
        status = COMPLETED

    stage = stage_of(state)
    events = state.get("events") or []
    return {
        "session_id": session_id,
        "status": status,
        "stage": stage,
        "stage_label": STAGES[min(stage, len(STAGES) - 1)],
        "activity": events[-1]["message"] if events else "Starting the session",
        "question": dict(question) if question is not None and status == AWAITING else None,
        "error": error,
        "result": result_view(state, contact, pdf_available),
    }


def result_view(state: dict, contact: ContactBlock, pdf_available: bool) -> dict[str, Any] | None:
    """Everything the results screen shows, or None before the first draft."""
    draft = state.get("draft")
    if not isinstance(draft, TailoredResume):
        return None

    gap = state.get("gap")
    critique = state.get("critique") or state.get("last_critique")
    return {
        "fit_score": state.get("fit_score"),
        "gap": {
            "matched": list(gap.matched), "partial": list(gap.partial), "missing": list(gap.missing),
        } if isinstance(gap, GapReport) else {"matched": [], "partial": [], "missing": []},
        "match_score": critique.match_score if isinstance(critique, Critique) else None,
        "passed": critique.passed if isinstance(critique, Critique) else None,
        "rounds": state.get("round", 0),
        "approved": bool(state.get("approved")),
        "stopped": bool(state.get("stopped")),
        "contact": {**contact_meta(contact), "links": list(contact.links)},
        "draft": draft.model_dump(mode="json"),
        "interview": [turn_view(turn) for turn in state.get("interview") or []
                      if isinstance(turn, InterviewTurn)],
        "pdf_available": pdf_available,
    }


def turn_view(turn: InterviewTurn) -> dict[str, Any]:
    score = turn.score
    return {
        "question": turn.question,
        "kind": turn.kind,
        "answer": turn.answer,
        "follow_up": turn.follow_up,
        "score": calculate_overall_score(score) if score else None,
        "feedback": score.feedback if score else None,
        "better_answer_outline": list(score.better_answer_outline) if score else [],
    }
