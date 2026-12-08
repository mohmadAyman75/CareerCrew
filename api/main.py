"""
main.py  —  the web app: one FastAPI server for the API (/api/...) and the UI (/, files in ui/).

Run it from the project root:
    venv/Scripts/python.exe -m uvicorn api.main:app --port 8000      then open http://127.0.0.1:8000/

Endpoints (the session logic is graph/session.py, run by api/sessions.py):
    GET  /api/health                     {ok, groq_key_configured}
    GET  /api/config                     {poll_interval_ms, max_upload_mb, pdf_available, min_fit_score, critic_pass_threshold}
    POST /api/sessions                   multipart cv_file (.pdf/.docx) + job_text [+ name] -> 202 session view
                                         (429 when api.max_running_sessions sessions already run)
    GET  /api/sessions/{id}              session view (api/views.py)
    POST /api/sessions/{id}/answer       JSON answer to the open question -> session view
    GET  /api/sessions/{id}/cv.docx      the tailored CV, generated on demand (contact header added locally)
    GET  /api/sessions/{id}/cv.pdf       the same as PDF (LibreOffice), 503 when not available
"""

import logging
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from agents.profile.tools import strip_contact
from api.sessions import ServerBusy, SessionBusy, SessionNotFound, SessionStore
from api.views import session_view
from config import ROOT, load_settings
from core.env import load_env
from core.llm import LLMConfigurationError, require_groq_key
from graph.builder import build_graph
from tools.docx_export import contact_meta, convert_docx_to_pdf, find_libreoffice_binary, generate_resume_docx
from tools.document_parser import load_cv
from tools.pii import remove_name

logger = logging.getLogger(__name__)

UI_DIR = ROOT / "ui"
UPLOAD_SUFFIXES = (".pdf", ".docx")
MAX_NAME_CHARS = 100   # the optional "Your name" form field
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
DOWNLOAD_NAME = "Tailored_CV"


def pdf_available(settings: dict) -> bool:
    return bool(settings["export_pdf"]) and find_libreoffice_binary() is not None


def read_upload(cv_file: UploadFile, max_bytes: int) -> str:
    """The raw CV text of an uploaded .pdf/.docx (HTTP 400/413 on a bad file)."""
    suffix = Path(cv_file.filename or "").suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        raise HTTPException(400, "Upload your CV as a .pdf or .docx file.")
    data = cv_file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"The CV file is larger than {max_bytes // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "The CV file is empty.")

    # load_cv reads paths: a private temp file with a fixed name (never the user's file name)
    with tempfile.TemporaryDirectory(prefix="careercrew-") as folder:
        path = Path(folder) / f"cv{suffix}"
        path.write_bytes(data)
        try:
            text = load_cv(path)
        except ValueError as error:
            raise HTTPException(400, str(error).replace(str(path), "the uploaded file")) from None
    if not text.strip():
        raise HTTPException(400, "No text was found in the CV. A scanned image cannot be read: "
                                 "upload a text-based PDF or a DOCX.")
    return text


def create_app(graph=None, background: bool = True, check_groq_key: bool = True) -> FastAPI:
    """The app. Tests pass a graph with stand-in agents, background=False and check_groq_key=False."""
    settings = load_settings("api")
    store = SessionStore(graph if graph is not None else build_graph(), background=background,
                         max_running=settings["max_running_sessions"])
    api = APIRouter(prefix="/api")

    def view(session_id: str) -> dict:
        try:
            record, state, question = store.snapshot(session_id)
        except SessionNotFound:
            raise HTTPException(404, "Session not found. It may have expired when the server restarted.") from None
        return session_view(session_id, state, running=record.running, error=record.error,
                            question=question, contact=record.contact, pdf_available=pdf_available(settings))

    @api.get("/health")
    def health() -> dict:
        load_env()
        return {"ok": True, "groq_key_configured": bool(os.environ.get("GROQ_API_KEY"))}

    @api.get("/config")
    def client_config() -> dict:
        session = load_settings("session")
        return {"poll_interval_ms": settings["poll_interval_ms"], "max_upload_mb": settings["max_upload_mb"],
                "pdf_available": pdf_available(settings), "min_fit_score": session["min_fit_score"],
                "critic_pass_threshold": session["critic_pass_threshold"]}

    @api.post("/sessions", status_code=202)
    def create_session(cv_file: UploadFile = File(...), job_text: str = Form(""), name: str = Form("")) -> dict:
        if not job_text.strip():
            raise HTTPException(400, "Paste the job description.")
        if check_groq_key:
            try:
                require_groq_key()
            except LLMConfigurationError as error:
                raise HTTPException(503, str(error)) from None
        raw_cv = read_upload(cv_file, int(settings["max_upload_mb"] * 1024 * 1024))
        # The contact block (name, email, phone, links) stays in the API: it never reaches an LLM
        cv_text, contact = strip_contact(raw_cv)
        typed_name = " ".join(name.split())[:MAX_NAME_CHARS]
        if typed_name:   # the user's own name wins over the detected one, and is kept out of the LLM text too
            contact.name = typed_name
            cv_text = remove_name(cv_text, typed_name)
        try:
            session_id = store.start(cv_text, contact, job_text)
        except ServerBusy as error:
            raise HTTPException(429, str(error)) from None
        return view(session_id)

    @api.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        return view(session_id)

    @api.post("/sessions/{session_id}/answer")
    def post_answer(session_id: str, answer: dict = Body(...)) -> dict:
        try:
            store.answer(session_id, answer)
        except SessionNotFound:
            raise HTTPException(404, "Session not found.") from None
        except SessionBusy as error:
            raise HTTPException(409, str(error)) from None
        except ServerBusy as error:
            raise HTTPException(429, str(error)) from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        return view(session_id)

    def export_docx(session_id: str, folder: Path) -> Path:
        try:
            draft, contact = store.draft(session_id)
        except SessionNotFound:
            raise HTTPException(404, "Session not found.") from None
        if draft is None:
            raise HTTPException(404, "The tailored CV is not ready yet.")
        return generate_resume_docx(draft, folder / f"{DOWNLOAD_NAME}.docx", profile_meta=contact_meta(contact))

    def attachment(data: bytes, media_type: str, suffix: str) -> Response:
        return Response(data, media_type=media_type, headers={
            "Content-Disposition": f'attachment; filename="{DOWNLOAD_NAME}{suffix}"', "Cache-Control": "no-store"})

    @api.get("/sessions/{session_id}/cv.docx")
    def download_docx(session_id: str) -> Response:
        with tempfile.TemporaryDirectory(prefix="careercrew-") as folder:
            data = export_docx(session_id, Path(folder)).read_bytes()
        return attachment(data, DOCX_TYPE, ".docx")

    @api.get("/sessions/{session_id}/cv.pdf")
    def download_pdf(session_id: str) -> Response:
        if not pdf_available(settings):
            raise HTTPException(503, "PDF export needs LibreOffice on the server. Download the .docx instead.")
        with tempfile.TemporaryDirectory(prefix="careercrew-") as folder:
            docx_path = export_docx(session_id, Path(folder))
            try:
                data = convert_docx_to_pdf(docx_path).read_bytes()
            except (FileNotFoundError, RuntimeError) as error:
                logger.warning("PDF export failed: %s", error)
                raise HTTPException(503, "The PDF export failed. Download the .docx instead.") from None
        return attachment(data, "application/pdf", ".pdf")

    app = FastAPI(title="CareerCrew", version="1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.store = store
    app.include_router(api)
    app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")    # after /api, so it never hides it
    return app


app = create_app()
