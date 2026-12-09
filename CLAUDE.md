# CareerCrew: working rules for this repo

CV + job post → tailored, fact-grounded CV + mock interview. LangGraph hub-and-spoke: the Supervisor routes 5 worker
agents over one shared `GraphState`. LLMs are Groq models via LangChain. Python 3.10 in `venv/` (Windows).

## Architecture map
- `agents/<name>/`: one package per agent (`supervisor`, `profile`, `job_intel`, `writer`, `critic`, `interview`)
- `core/`: shared runtime: `llm.py` (only Groq caller), `env.py`, `events.py`, `prompts.py`
- `graph/`: `state.py` (GraphState), `builder.py`, `registry.py` (real agents only), `session.py`, `fit_check.py`, `validate.py`
- `schemas/`: Pydantic contracts between agents. A change needs every affected owner's approval
- `tools/`: deterministic tools any agent may call (PII, CV sections, parsing, docx, match score, interview bank/scoring)
- `observability/tracing.py`: optional Langfuse tracing (off by default). `data/eval/`: synthetic adversarial eval cases
- `configs/settings.yaml` = control panel (run paths, session limits, every model). `configs/<agent>.yaml` = tuning numbers.
  Read via `config.py` (`load_yaml`, `load_settings`, `model_settings`). Each value lives in one file only
- `tests/` (+ `tests/profile/`, `tests/fixtures/*.json`, `tests/fakes.py` = offline agent stand-ins), `scripts/` (CLI runners)
- `data/samples/`: synthetic only. `data/private/`: real CVs, git-ignored
- `api/`: FastAPI app (`main.py` routes, `sessions.py` background runs, `views.py` session JSON); serves `ui/` (zero-build
  HTML/CSS/JS) at `/`. `evaluation/`: empty placeholder
- `PROJECT_FULL_DOCUMENTATION.txt`: stale source dump made by `generate_docs.py`. **Never read it**; read the code

## Hard rules
- Every LLM call goes `agents/<name>/llm_client.py` → `core/llm.py`. Never call `init_chat_model`, `ChatGroq` or `load_dotenv` elsewhere
- Model names, temperatures, thresholds: only in `configs/*.yaml` (models in `settings.yaml`), never hard-coded
- Timeline events: `core.events.make_event(agent, message, **extra)`. Prompts: `agents/<name>/prompts/*.md` read via `core.prompts.read_prompt`
- The app always runs the real agents. Production code never imports `tests/` (stand-ins go in via `build_graph(agents=...)`)
- LLM output models: `agents/<name>/llm_schemas.py`, subclass `schemas.base.StrictBase`. No `min_length`/size limits, no dict fields,
  no defaults; optional = `X | None` (Groq strict mode, spec 9.4). Put size checks in Python validators
- Agent node = `run(state: dict) -> dict` in `agents/<name>/agent.py`, exported from `__init__.py`. It returns ONLY the state keys it owns
- A missing or wrong-typed state key is OUR bug → `graph.validate.require()` raises. A bad user input is not → return a message
- A new schema object stored in state → add it to `graph/builder.py:SAVED_SCHEMAS`, or the checkpointer can't load it
- Each LLM call ≤ 6,000 tokens including reasoning (spec 6.4). Send compact JSON, never the full CV, when a summary works
- Zero fabrication: every tailored bullet cites profile ids in `source_ids`; ids are assigned by code, never by the LLM
- No real CV or personal data in git. Contact data never reaches an LLM
- Agent folder layout: see root `README.md` → "Conventions for agents"

## Test conventions
- No test touches the network or needs `GROQ_API_KEY`: patch the agent's `structured_call`, or inject a fake model
- Build states with `tests/helpers.py` (`inputs_state`, `analyzed_state`, `ready_to_write_state`, `drafted_state`, `reviewed_state`, `make_*`)
- Fixtures: `tests/fixtures/*.json` via `tests.fakes.load_fixture(name)`; route tests: `build_graph(agents=fake_agents(scenario))`. Exact patch targets per agent: `.claude/context/agents_contracts.md`
- Every new shared helper in `core/` or `tools/` gets a test (see `tests/test_core.py`)

## Commands (run from repo root)
```bash
venv/Scripts/python.exe -m pytest -q                                    # all tests (483 passing)
venv/Scripts/python.exe -m pytest -q tests/profile                      # one agent: also tests/test_job_intel.py, tests/test_writer.py,
                                                                        #   tests/test_critic.py, tests/test_interview_agent.py tests/test_interview_graph.py
venv/Scripts/python.exe -m pytest -q tests/test_real_graph.py           # full sessions, all five agents real, LLM stubbed
venv/Scripts/python.exe -m pytest -q tests/test_router.py tests/test_phase.py tests/test_checks.py tests/test_actions.py
venv/Scripts/python.exe -m scripts.run_session                          # full session, real agents (Groq); --interactive
                                                                        #   saves the tailored CV to data/private/output/ (.docx/.pdf)
venv/Scripts/python.exe -m uvicorn api.main:app --port 8000            # web app: UI at http://127.0.0.1:8000/, API at /api
venv/Scripts/python.exe -m scripts.deploy_hf --space <user>/careercrew # HF Space (needs a paid HF plan); live app = Render (render.yaml)
venv/Scripts/python.exe -m scripts.run_profile --fake                   # or --parse-only --show-text (no LLM)
venv/Scripts/python.exe -m scripts.run_eval                             # Critic eval, 40 cases (--mode critic = real Groq)
venv/Scripts/python.exe -m scripts.explain_fit                          # why a CV got its fit score (--from-cache: no LLM)
```
- Real runs need a valid `GROQ_API_KEY` in `.env` (copy `.env.example`) or the environment

## Context Index: read only the file the task needs
| Task | Read |
|---|---|
| Change GraphState, phases, routing, `ask_user` questions/answers, session API | `.claude/context/architecture_and_graph.md` |
| Edit an existing agent; its inputs/outputs, failure behavior, test patch targets | `.claude/context/agents_contracts.md` |
| Change or read a schema, or call anything in `core/`, `tools/`, `config.py` | `.claude/context/core_and_tools.md` |
| Add or change a config value | `core_and_tools.md` (loader) + the agent's block in `agents_contracts.md` |
| Before writing a new helper (check it doesn't exist yet) | `.claude/context/core_and_tools.md` |
| Write tests for an agent | `agents_contracts.md` (patch targets) + Test conventions above |
| Deep detail on one agent (pipeline, design notes) | `agents/<name>/README.md` |
| Web app: endpoints, session view, background runs, UI state machine, deployment | `.claude/context/api_and_ui.md` |

## Open issues (details in `agents_contracts.md` → Writer / Profile)
- Uncaught by the graph (the web API catches them in `api/sessions.py`, `status: "error"`; scripts exit): Profile
  `ProfileExtractionError`/`LLMConfigurationError`, Writer `WriterOutputError`, Job Intel `LLMUnavailableError`, any Groq error.
  Web sessions live in memory: a server restart loses them (SQLite checkpointer not written yet). Render free sleeps
  after 15 min idle (sessions lost) and has 512 MB RAM. The public app shares one Groq key: `api.max_running_sessions`
  caps concurrent runs (429), no per-user quota or session expiry
- Free tier = 8,000 tokens/min per model, counted as prompt + `max_completion_tokens` (Critic ~3,900 + 3,500). Critic call
  (~6,500 used) is over the 6,000 budget; Job Intel output varies run to run. The ESCO part of `tools/skill_normalizer.py`
  and the O*NET implied-skill search are not written yet, so `esco_id` is always null
- fit_check fills `gap.partial`, but the Writer prompt shows only `matched`/`missing` (Writer owner to decide)
- Critic: Match Score weights are provisional (team approval); a draft rejected only for a low score loops unchanged to `max_rounds`.
  Live Groq eval (`run_eval --mode critic`) and Langfuse tracing not verified yet

## Maintenance rule
- A change to schemas, GraphState, routing/phases, configs, `core/`/`tools/` APIs, or an agent's contract updates the
  matching `.claude/context/*.md` file (and the Index row above) **in the same edit**
- Fix or add an open issue above when you fix or find one
- Limits: this file < 100 lines; each context file ≤ 60 lines. Each fact lives in exactly one file; link, don't copy
