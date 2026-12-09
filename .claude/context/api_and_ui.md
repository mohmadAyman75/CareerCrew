# Web app: api/ (FastAPI) + ui/ (zero-build HTML/CSS/JS). One server: `/` = UI, `/api/...` = API

Run: `venv/Scripts/python.exe -m uvicorn api.main:app --port 8000` → http://127.0.0.1:8000/ (OpenAPI at `/api/docs`)

## Files
- `api/main.py`: `create_app(graph=None, background=True, check_groq_key=True)`; module-level `app`. Routes on an
  `APIRouter("/api")`, then `StaticFiles(ui/, html=True)` mounted at `/` (after the router). `app.state.store` = the store
- `api/sessions.py`: `SessionStore(graph, background)`: `start(cv_text, contact, job_text) -> id` (uuid4 hex),
  `answer(id, answer)`, `snapshot(id) -> (record, state, question)`, `draft(id) -> (TailoredResume|None, ContactBlock)`.
  `check_answer(kind, answer)` (ValueError), `friendly_error(exc) -> str`, `SessionNotFound` (404), `SessionBusy` (409)
- `api/views.py`: `session_view(...)`, `result_view(...)`, `stage_of(state)`, `STAGES`. Pure, JSON-safe
- `ui/index.html`, `ui/styles.css`, `ui/app.js`: no framework, no build. Palette = DOCX template (`#1A5276`)

## Runtime
- A graph run takes minutes, so `start`/`answer` run `graph.session.start_session`/`answer_question` in a daemon
  thread and return at once; the UI polls `GET /api/sessions/{id}` every `api.poll_interval_ms`. No routing in `api/`
- One shared `build_graph()` (InMemorySaver): sessions are lost on restart (404 → UI asks to start over)
- Cap: `SessionStore(max_running=api.max_running_sessions)`; a start/answer past it raises `ServerBusy` → 429
  (check-and-set under one store lock). All sessions share one Groq key (8,000 TPM per model)
- Deploy: free **Render** web service (`render.yaml` Blueprint: `runtime: docker`, `plan: free`, branch `feat/web-app`,
  health `/api/health`, `GROQ_API_KEY` `sync: false`). Dockerfile CMD listens on `$PORT` (default 7860), one worker.
  HF Space (`app.py` + `packages.txt` + `scripts/deploy_hf.py`, Gradio SDK, cpu-basic) needs a paid HF plan now
- Upload: `.pdf`/`.docx` ≤ `api.max_upload_mb` → temp file `cv<suffix>` → `tools.document_parser.load_cv` →
  `agents.profile.tools.strip_contact`. The `ContactBlock` stays in the `SessionRecord` (never graph state, never an LLM);
  a typed `name` (≤ 100 chars) replaces `contact.name` and is cut from the CV text (`remove_name`)
- Downloads: built on demand in a temp dir (`generate_resume_docx` + `contact_meta`), streamed, deleted. PDF only if `api.export_pdf` + LibreOffice, else 503
- Errors raised by agents (`ProfileExtractionError`, `WriterOutputError`, `LLMError` family, anything else) are caught
  in the thread → `status: "error"` + `friendly_error` text (429 anywhere in the cause chain → rate-limit message)

## Endpoints
| Method | Path | Result |
|---|---|---|
| GET | `/api/health` | `{ok, groq_key_configured}` |
| GET | `/api/config` | `{poll_interval_ms, max_upload_mb, pdf_available, min_fit_score, critic_pass_threshold}` |
| POST | `/api/sessions` | multipart `cv_file` + `job_text` (+ optional `name`) → 202 view. 400 bad file/empty job/no text, 413 too big, 429 busy, 503 no key |
| GET | `/api/sessions/{id}` | view; 404 unknown |
| POST | `/api/sessions/{id}/answer` | JSON object → view. 409 not waiting, 422 answer does not fit the question, 429 busy |
| GET | `/api/sessions/{id}/cv.docx`, `cv.pdf` | attachment `Tailored_CV.*`; 404 no draft; pdf 503 |

## Session view
`{session_id, status: running|awaiting_answer|completed|error, stage 0-4, stage_label, activity (last event message),
question ({kind, text[, index, total]} only when awaiting), error, result}`.
Stage: phase start→0, analyzed→1, ready_to_write/drafted/passed/rejected→2, interviewing or `approved`→3, done→4.
`result` (None before the first draft, so the `approve` card can preview it): `fit_score`, `gap{matched,partial,missing}`,
`match_score`, `passed`, `rounds`, `approved`, `stopped`, `contact` (+`links`), `draft` (model_dump), `interview`
[{question, kind, answer, follow_up, score (avg 1-5), feedback, better_answer_outline}], `pdf_available`.

## Answers the API accepts (`check_answer`; `{"stop": true}` always)
`approve` `{approved: bool}` · `low_fit` `{continue: bool}` · `unclear_cv` `{confirmed: bool}` ·
`not_a_job`/`fix_input` `{job_text}` (a new CV = start over, so it goes through `strip_contact`) ·
`interview_answer`/`interview_follow_up` `{answer}` (non-empty)

## UI state machine (`ui/app.js`)
`IDLE → RUNNING → AWAITING_ANSWER → RUNNING … → COMPLETED`; any → `ERROR`; AWAITING/COMPLETED/ERROR → `IDLE` (start over).
`transition(next, patch)` checks `ALLOWED`, starts/stops the poller, calls `render()`. The question card is rebuilt only
when the question changes (a typed answer survives polling). Server text goes in via `textContent` only (no innerHTML)

## Tests
`tests/test_api.py`: `create_app(graph=build_graph(agents=fake_agents(...)), background=False, check_groq_key=False)`
+ `TestClient`; one test runs `background=True` and polls. Fake interview finishes without pausing
