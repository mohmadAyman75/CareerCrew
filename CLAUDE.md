# CareerCrew: working rules for this repo

CV + job post → tailored, fact-grounded CV + mock interview. LangGraph hub-and-spoke: the Supervisor routes 5 worker
agents over one shared `GraphState`. LLMs are Groq models via LangChain. Python 3.10 in `venv/` (Windows).

## Architecture map
- `agents/<name>/`: one package per agent (`supervisor`, `profile`, `job_intel`, `writer`, `critic`, `interview`)
- `agents/fakes.py`: fixture-backed fake agents. Used by `graph/registry.py` and tests only
- `core/`: shared runtime: `llm.py` (only Groq caller), `env.py`, `events.py`, `prompts.py`
- `graph/`: `state.py` (GraphState), `builder.py`, `registry.py` (fake/real), `session.py`, `fit_check.py`, `validate.py`
- `schemas/`: Pydantic contracts between agents. A change needs every affected owner's approval
- `tools/`: deterministic tools any agent may call (PII, CV sections, parsing, docx, match score, interview bank/scoring)
- `observability/tracing.py`: optional Langfuse tracing (off by default). `data/eval/`: synthetic adversarial eval cases
- `configs/*.yaml` + `config.py` (`ROOT`, `load_yaml`): every number and model name
- `tests/` (+ `tests/profile/`, `tests/fixtures/*.json`), `scripts/` (CLI runners)
- `data/samples/`: synthetic only. `data/private/`: real CVs, git-ignored
- `api/`, `ui/`, `evaluation/`: empty placeholders
- `PROJECT_FULL_DOCUMENTATION.txt`: stale source dump made by `generate_docs.py`. **Never read it**; read the code

## Hard rules
- Every LLM call goes `agents/<name>/llm_client.py` → `core/llm.py`. Never call `init_chat_model`, `ChatGroq` or `load_dotenv` elsewhere
- Model names, temperatures, thresholds: only in `configs/<name>.yaml`, never hard-coded
- Timeline events: `core.events.make_event(agent, message, **extra)`. Prompts: `agents/<name>/prompts/*.md` read via `core.prompts.read_prompt`
- Production code never imports from `agents/fakes.py`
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
- Fixtures: `tests/fixtures/*.json` via `agents.fakes.load_fixture(name)`. Exact patch targets per agent: `.claude/context/agents_contracts.md`
- Every new shared helper in `core/` or `tools/` gets a test (see `tests/test_core.py`)

## Commands (run from repo root)
```bash
venv/Scripts/python.exe -m pytest -q                                    # all tests (281 passing)
venv/Scripts/python.exe -m pytest -q tests/profile                      # one agent: also tests/test_job_intel.py, tests/test_writer.py,
                                                                        #   tests/test_critic.py, tests/test_interview_agent.py tests/test_interview_graph.py
venv/Scripts/python.exe -m pytest -q tests/test_real_graph.py           # full sessions, all five agents real, LLM stubbed
venv/Scripts/python.exe -m pytest -q tests/test_router.py tests/test_phase.py tests/test_checks.py tests/test_actions.py
venv/Scripts/python.exe -m scripts.run_session --scenario happy         # also: not_a_job unclear_cv low_fit
                                                                        #   critic_rejects_once critic_rejects_always
venv/Scripts/python.exe -m scripts.run_profile --fake                   # or --parse-only --show-text (no LLM)
venv/Scripts/python.exe -m agents.interview.demo_session                # --interactive = real Groq
venv/Scripts/python.exe -m scripts.run_eval                             # Critic eval, 40 cases (--mode critic = real Groq)
```
- Fake ↔ real per agent: `configs/agents.yaml`. Real runs need `GROQ_API_KEY` in `.env` (copy `.env.example`)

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

## Open issues (details in `agents_contracts.md` → Writer / Profile)
- Uncaught by the graph, the API must catch them: Profile `ProfileExtractionError`/`LLMConfigurationError` (every LLM call
  failed), Writer `WriterOutputError` (no grounded first draft after the retry), Job Intel `LLMUnavailableError`.
  Any Groq/network error also propagates
- `configs/agents.yaml` still sets every agent to `fake` (all five real agents exist). `tools/skill_normalizer.py` (ESCO) and
  the O*NET implied-skill search are not written yet, so `esco_id` is always null
- Critic: Match Score weights are provisional (team approval); a draft rejected only for a low score loops unchanged to `max_rounds`.
  Live Groq eval (`run_eval --mode critic`) and Langfuse tracing not verified yet
- Nobody strips the CV contact block before the graph yet (API should call `agents.profile.tools.strip_contact`)

## Maintenance rule
- A change to schemas, GraphState, routing/phases, configs, `core/`/`tools/` APIs, or an agent's contract updates the
  matching `.claude/context/*.md` file (and the Index row above) **in the same edit**
- Fix or add an open issue above when you fix or find one
- Limits: this file < 100 lines; each context file ≤ 60 lines. Each fact lives in exactly one file; link, don't copy
