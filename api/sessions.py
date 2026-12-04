"""
sessions.py  —  the web sessions: run graph/session.py in the background and remember what the API must keep.

A graph run takes minutes (many Groq calls), so start/answer return at once and a daemon thread runs
graph.session.start_session / answer_question. LangGraph saves the state after every step, so the UI
can poll the progress meanwhile. The graph logic stays in graph/session.py: nothing here routes.

Kept here, never in the graph state: the CV's contact block (it never reaches an LLM; it is only added
back to the exported .docx and to the preview) and the run status (running, error).
"""

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from agents.profile.agent import ProfileExtractionError
from agents.writer.agent import WriterOutputError
from core.llm import LLMConfigurationError, LLMError, is_rate_limited
from graph.session import answer_question, get_session_state, open_question, start_session
from schemas.resume import TailoredResume
from tools.pii import ContactBlock

logger = logging.getLogger(__name__)

RATE_LIMIT_MESSAGE = ("Groq's rate limit was reached (the free tier allows 8,000 tokens per minute per model). "
                      "Wait a minute, then start again.")


class SessionNotFound(KeyError):
    """No session with this id (HTTP 404)."""


class SessionBusy(RuntimeError):
    """The session is running, finished or failed, so it cannot take an answer now (HTTP 409)."""


class ServerBusy(RuntimeError):
    """Too many sessions run at once for the shared Groq key (HTTP 429)."""


SERVER_BUSY_MESSAGE = "The server is busy with other sessions. Please try again in a minute."


@dataclass
class SessionRecord:
    contact: ContactBlock
    running: bool = False
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


# The answer each question kind accepts from the web ({"stop": true} is always fine).
# A new CV is not accepted here: an uploaded CV must go through strip_contact, so the UI starts over.
YES_NO_KEYS = {"unclear_cv": "confirmed", "low_fit": "continue", "approve": "approved"}
TEXT_KEYS = {"interview_answer": "answer", "interview_follow_up": "answer",
             "fix_input": "job_text", "not_a_job": "job_text"}


def check_answer(kind: str, answer: dict) -> None:
    """Raise ValueError if the answer does not fit the question, before the graph sees it."""
    if not isinstance(answer, dict):
        raise ValueError("The answer must be a JSON object")
    if answer.get("stop") is True:
        return
    if kind in YES_NO_KEYS:
        key = YES_NO_KEYS[kind]
        if set(answer) != {key} or not isinstance(answer[key], bool):
            raise ValueError(f"The answer to '{kind}' must be {{\"{key}\": true|false}} or {{\"stop\": true}}")
        return
    if kind in TEXT_KEYS:
        key = TEXT_KEYS[kind]
        if set(answer) != {key} or not isinstance(answer[key], str) or not answer[key].strip():
            raise ValueError(f"The answer to '{kind}' must be {{\"{key}\": \"<text>\"}} or {{\"stop\": true}}")
        return
    raise ValueError(f"Unknown question kind: '{kind}'")


def friendly_error(error: BaseException) -> str:
    """A message the user can act on. The full error goes to the server log."""
    chain, current = [], error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    if any(is_rate_limited(e) for e in chain if isinstance(e, Exception)):
        return RATE_LIMIT_MESSAGE
    if isinstance(error, LLMConfigurationError):
        return str(error)
    if isinstance(error, ProfileExtractionError):
        return ("We could not extract a profile from your CV. Try again; if it keeps failing, "
                "upload a text-based PDF or a DOCX (not a scanned image).")
    if isinstance(error, WriterOutputError):
        return "The Writer could not produce a CV grounded in your profile. Please try again."
    if isinstance(error, LLMError):
        return "The language model service (Groq) is unavailable right now. Please try again in a moment."
    return "Unexpected server error. Check the server log for details."


class SessionStore:
    """Every web session of this server process (in memory, like the graph's checkpointer)."""

    def __init__(self, graph, background: bool = True, max_running: int | None = None) -> None:
        self.graph = graph
        self.background = background     # False: run inline (tests), so a request returns the final state
        self.max_running = max_running   # None = no cap; else ServerBusy past this many running sessions
        self._sessions: dict[str, SessionRecord] = {}
        self._capacity = threading.Lock()   # check-and-set of `running`, so two requests never both pass the cap

    # ---------------- commands ----------------

    def start(self, cv_text: str, contact: ContactBlock, job_text: str) -> str:
        """Start a session in the background; return its id. Raise ServerBusy when the cap is reached."""
        session_id = uuid.uuid4().hex
        record = SessionRecord(contact=contact)
        with self._capacity:
            self._check_capacity()
            record.running = True
            self._sessions[session_id] = record
        self._launch(record, lambda: start_session(self.graph, session_id, cv_text, job_text))
        return session_id

    def answer(self, session_id: str, answer: dict) -> None:
        """Resume a session that waits on a question. A bad answer raises ValueError (nothing runs)."""
        record = self.record(session_id)
        with self._capacity, record.lock:
            question = None if record.running or record.error else open_question(self.graph, session_id)
            if question is None:
                raise SessionBusy(f"Session '{session_id}' is not waiting for an answer")
            check_answer(question.get("kind", ""), answer)
            self._check_capacity()
            record.running = True
        self._launch(record, lambda: answer_question(self.graph, session_id, answer))

    def _check_capacity(self) -> None:
        """Raise ServerBusy if max_running sessions already run (call with self._capacity held)."""
        if self.max_running is None:
            return
        if sum(record.running for record in self._sessions.values()) >= self.max_running:
            raise ServerBusy(SERVER_BUSY_MESSAGE)

    # ---------------- queries ----------------

    def record(self, session_id: str) -> SessionRecord:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise SessionNotFound(session_id) from None

    def snapshot(self, session_id: str) -> tuple[SessionRecord, dict, dict | None]:
        """(record, graph state, open question) of a session."""
        record = self.record(session_id)
        state = get_session_state(self.graph, session_id)
        question = None if record.running else open_question(self.graph, session_id)
        return record, state, question

    def draft(self, session_id: str) -> tuple[TailoredResume | None, ContactBlock]:
        """The latest tailored CV of a session (None before the Writer ran) and its contact block."""
        record = self.record(session_id)
        draft = get_session_state(self.graph, session_id).get("draft")
        return (draft if isinstance(draft, TailoredResume) else None), record.contact

    # ---------------- runner ----------------

    def _launch(self, record: SessionRecord, step: Callable[[], object]) -> None:
        if self.background:
            threading.Thread(target=self._run, args=(record, step), daemon=True).start()
        else:
            self._run(record, step)

    @staticmethod
    def _run(record: SessionRecord, step: Callable[[], object]) -> None:
        try:
            step()
        except Exception as error:   # noqa: BLE001  -- the API is where agent errors are caught
            logger.exception("Session step failed")
            record.error = friendly_error(error)
        finally:
            record.running = False
