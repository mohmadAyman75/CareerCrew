"""Tests for the web app (api/): routes, background sessions, the session view. No network, no Groq key."""

import io
import time

import docx
import pytest
from fastapi.testclient import TestClient

import api.main as main
from agents.profile.tools import strip_contact
from agents.writer.agent import WriterOutputError
from api.sessions import RATE_LIMIT_MESSAGE, SERVER_BUSY_MESSAGE, check_answer, friendly_error
from api.views import stage_of
from config import load_settings
from core.llm import LLMConfigurationError, LLMUnavailableError
from graph.builder import build_graph
from tests.fakes import fake_agents
from tests.helpers import CV_TEXT, JOB_TEXT, analyzed_state, drafted_state, inputs_state, reviewed_state

DOCX_TYPE = main.DOCX_TYPE


def cv_docx_bytes(text: str = CV_TEXT) -> bytes:
    document = docx.Document()
    for line in text.splitlines():
        if line.strip() and not line.startswith("--- Page"):
            document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def client_for(scenario: str = "happy", agents: dict | None = None, background: bool = False) -> TestClient:
    graph = build_graph(agents={**fake_agents(scenario), **(agents or {})})
    return TestClient(main.create_app(graph=graph, background=background, check_groq_key=False))


def start(client: TestClient, data: bytes | None = None, name: str = "cv.docx", job: str = JOB_TEXT):
    files = {"cv_file": (name, data if data is not None else cv_docx_bytes(), DOCX_TYPE)}
    return client.post("/api/sessions", files=files, data={"job_text": job})


@pytest.fixture
def client() -> TestClient:
    return client_for()


# ---------------- health, config, UI ----------------

def test_health_and_config(client):
    assert client.get("/api/health").json()["ok"] is True
    config = client.get("/api/config").json()
    assert set(config) == {"poll_interval_ms", "max_upload_mb", "pdf_available", "min_fit_score", "critic_pass_threshold"}


def test_the_ui_is_served_at_the_root(client):
    page = client.get("/")
    assert page.status_code == 200 and "Analyze &amp; Tailor CV" in page.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200


# ---------------- a full session ----------------

def test_happy_session_pauses_on_approve_then_completes(client):
    response = start(client)
    assert response.status_code == 202
    view = response.json()
    assert view["status"] == "awaiting_answer" and view["question"]["kind"] == "approve"
    assert view["stage"] == 2 and view["stage_label"] == "Tailoring & Reviewing"
    result = view["result"]                     # the approve card previews the draft
    assert result["draft"]["summary"]["text"] and result["fit_score"] is not None
    assert set(result["gap"]) == {"matched", "partial", "missing"}

    done = client.post(f"/api/sessions/{view['session_id']}/answer", json={"approved": True}).json()
    assert done["status"] == "completed" and done["question"] is None and done["stage"] == 4
    assert done["result"]["approved"] is True
    assert done["result"]["interview"] and done["result"]["interview"][0]["score"] is not None

    again = client.get(f"/api/sessions/{view['session_id']}").json()
    assert again["status"] == "completed"


def test_contact_block_stays_out_of_the_graph_but_reaches_the_docx(client):
    raw = cv_docx_bytes()
    view = start(client, raw).json()
    _, contact = strip_contact(_text_of(raw))
    assert view["result"]["contact"]["name"] == contact.name

    response = client.get(f"/api/sessions/{view['session_id']}/cv.docx")
    assert response.status_code == 200 and response.headers["content-type"] == DOCX_TYPE
    assert "attachment" in response.headers["content-disposition"]
    paragraphs = [p.text for p in docx.Document(io.BytesIO(response.content)).paragraphs]
    assert paragraphs[0] == (contact.name or "CANDIDATE NAME")


def _text_of(raw: bytes) -> str:
    document = docx.Document(io.BytesIO(raw))
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def test_the_graph_never_sees_the_contact_block(client):
    view = start(client).json()
    state = main_state(client, view["session_id"])
    _, contact = strip_contact(_text_of(cv_docx_bytes()))
    for email in contact.emails:
        assert email not in state["cv_text"]


def test_a_typed_name_wins_and_never_reaches_the_graph(client):
    raw = cv_docx_bytes("ENG: Test Person\n" + CV_TEXT)   # a form the name detector misses
    files = {"cv_file": ("cv.docx", raw, DOCX_TYPE)}
    view = client.post("/api/sessions", files=files,
                       data={"job_text": JOB_TEXT, "name": "  Test   Person "}).json()
    assert view["result"]["contact"]["name"] == "Test Person"
    assert "test person" not in main_state(client, view["session_id"])["cv_text"].lower()


def main_state(client: TestClient, session_id: str) -> dict:
    store = client.app.state.store
    return store.graph.get_state({"configurable": {"thread_id": session_id}}).values


def test_low_fit_question_and_answer_validation():
    client = client_for("low_fit")
    view = start(client).json()
    assert view["question"]["kind"] == "low_fit" and view["result"] is None
    url = f"/api/sessions/{view['session_id']}/answer"
    assert client.post(url, json={"continue": "yes"}).status_code == 422
    assert client.post(url, json=["not", "a", "dict"]).status_code == 422
    nxt = client.post(url, json={"continue": True}).json()
    assert nxt["question"]["kind"] == "approve"


def test_stop_ends_the_session_without_a_draft():
    client = client_for("low_fit")
    view = start(client).json()
    done = client.post(f"/api/sessions/{view['session_id']}/answer", json={"stop": True}).json()
    assert done["status"] == "completed" and done["result"] is None
    assert client.get(f"/api/sessions/{view['session_id']}/cv.docx").status_code == 404


def test_not_a_job_accepts_a_new_job_text_only():
    client = client_for("not_a_job")
    view = start(client).json()
    url = f"/api/sessions/{view['session_id']}/answer"
    assert view["question"]["kind"] == "not_a_job"
    assert client.post(url, json={"cv_text": "new cv"}).status_code == 422     # a CV must be re-uploaded
    assert client.post(url, json={"job_text": JOB_TEXT}).status_code == 200


def test_answer_when_not_waiting_is_a_conflict(client):
    view = start(client).json()
    url = f"/api/sessions/{view['session_id']}/answer"
    client.post(url, json={"approved": True})
    assert client.post(url, json={"approved": True}).status_code == 409


def test_unknown_session_is_404(client):
    assert client.get("/api/sessions/nope").status_code == 404
    assert client.post("/api/sessions/nope/answer", json={"stop": True}).status_code == 404
    assert client.get("/api/sessions/nope/cv.docx").status_code == 404


def test_background_session_is_polled_to_the_question():
    client = client_for(background=True)
    view = start(client).json()
    assert view["status"] in ("running", "awaiting_answer")
    deadline = time.monotonic() + 10
    while view["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
        view = client.get(f"/api/sessions/{view['session_id']}").json()
    assert view["status"] == "awaiting_answer" and view["question"]["kind"] == "approve"


# ---------------- the running-sessions cap (one shared Groq key) ----------------

def test_sessions_past_the_cap_get_429_and_nothing_runs():
    client = client_for()
    store = client.app.state.store
    store.max_running = 1
    first = start(client).json()["session_id"]           # ran inline, now waits on 'approve'
    second = start(client).json()["session_id"]          # fine: nothing runs at this moment
    store.record(first).running = True                    # as if a background step of `first` were running

    busy = start(client)
    assert busy.status_code == 429 and busy.json()["detail"] == SERVER_BUSY_MESSAGE
    assert client.post(f"/api/sessions/{second}/answer", json={"approved": True}).status_code == 429
    assert client.get(f"/api/sessions/{second}").json()["status"] == "awaiting_answer"   # the answer never ran

    store.record(first).running = False                   # the run finished: there is room again
    assert start(client).status_code == 202
    assert client.post(f"/api/sessions/{second}/answer", json={"approved": True}).json()["status"] == "completed"


def test_the_cap_comes_from_settings(client):
    assert client.app.state.store.max_running == load_settings("api")["max_running_sessions"]


# ---------------- upload checks ----------------

TOO_BIG = b"x" * (5 * 1024 * 1024 + 1)     # configs/settings.yaml -> api.max_upload_mb is 5


@pytest.mark.parametrize("name, data, job, status", [
    ("cv.txt", b"plain text", JOB_TEXT, 400),
    ("cv.docx", b"", JOB_TEXT, 400),
    ("cv.docx", b"not a zip", JOB_TEXT, 400),
    ("cv.docx", None, "   ", 400),
    ("cv.pdf", TOO_BIG, JOB_TEXT, 413),
], ids=["wrong_type", "empty_file", "broken_docx", "no_job_text", "too_big"])
def test_bad_uploads_are_rejected(client, name, data, job, status):
    response = start(client, data, name=name, job=job)
    assert response.status_code == status
    assert response.json()["detail"]


def test_a_cv_without_text_is_rejected(client):
    assert start(client, cv_docx_bytes(" ")).status_code == 400


def test_missing_groq_key_is_503(monkeypatch):
    graph = build_graph(agents=fake_agents())
    client = TestClient(main.create_app(graph=graph, background=False))

    def no_key():
        raise LLMConfigurationError("GROQ_API_KEY is not set.")

    monkeypatch.setattr(main, "require_groq_key", no_key)
    response = start(client)
    assert response.status_code == 503 and "GROQ_API_KEY" in response.json()["detail"]


# ---------------- agent failures ----------------

def raising(error: Exception):
    def run(state: dict) -> dict:
        raise error
    return run


def test_writer_failure_becomes_an_error_status():
    client = client_for(agents={"writer": raising(WriterOutputError("no grounded draft"))})
    view = start(client).json()
    assert view["status"] == "error" and "Writer" in view["error"] and view["question"] is None


def test_rate_limit_gets_a_clear_message():
    error = LLMUnavailableError("openai/gpt-oss-20b: RateLimitError: Error code: 429")
    client = client_for(agents={"profile": raising(error)})
    view = start(client).json()
    assert view["status"] == "error" and view["error"] == RATE_LIMIT_MESSAGE


def test_friendly_error_never_leaks_internals():
    assert friendly_error(KeyError("state['profile']")) == "Unexpected server error. Check the server log for details."
    assert "GROQ_API_KEY" in friendly_error(LLMConfigurationError("GROQ_API_KEY is not set."))
    wrapped = RuntimeError("outer")
    wrapped.__cause__ = Exception("HTTP 429 Too Many Requests")
    assert friendly_error(wrapped) == RATE_LIMIT_MESSAGE


# ---------------- downloads ----------------

def test_pdf_is_503_without_libreoffice(client, monkeypatch):
    view = start(client).json()
    monkeypatch.setattr(main, "find_libreoffice_binary", lambda: None)
    assert client.get(f"/api/sessions/{view['session_id']}/cv.pdf").status_code == 503


def test_pdf_download_when_conversion_works(client, monkeypatch):
    view = start(client).json()

    def fake_pdf(docx_path):
        pdf = docx_path.with_suffix(".pdf")
        pdf.write_bytes(b"%PDF-1.4 fake")
        return pdf

    monkeypatch.setattr(main, "find_libreoffice_binary", lambda: "soffice")
    monkeypatch.setattr(main, "convert_docx_to_pdf", fake_pdf)
    response = client.get(f"/api/sessions/{view['session_id']}/cv.pdf")
    assert response.status_code == 200 and response.content.startswith(b"%PDF")
    assert response.headers["content-type"] == "application/pdf"


# ---------------- pure helpers ----------------

def test_stage_follows_the_phase():
    assert stage_of({}) == 0
    assert stage_of(inputs_state()) == 0
    assert stage_of(analyzed_state()) == 1
    assert stage_of(drafted_state()) == 2
    assert stage_of(reviewed_state(passed=True)) == 2
    assert stage_of(reviewed_state(passed=True, approved=True)) == 3


@pytest.mark.parametrize("kind, answer", [
    ("approve", {"approved": True}), ("low_fit", {"continue": False}), ("unclear_cv", {"confirmed": True}),
    ("interview_answer", {"answer": "I used Python."}), ("interview_follow_up", {"stop": True}),
    ("not_a_job", {"job_text": "A new job post"}),
])
def test_check_answer_accepts(kind, answer):
    check_answer(kind, answer)


@pytest.mark.parametrize("kind, answer", [
    ("approve", {"approved": "yes"}), ("approve", {}), ("interview_answer", {"answer": "  "}),
    ("fix_input", {"cv_text": "x"}), ("mystery", {"answer": "x"}), ("approve", {"approved": True, "extra": 1}),
])
def test_check_answer_rejects(kind, answer):
    with pytest.raises(ValueError):
        check_answer(kind, answer)
