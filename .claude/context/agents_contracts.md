# Agent contracts (agents/*/). Format: reads → writes | config | on failure | event | test patch targets | gotchas

## Supervisor (`agents/supervisor/`, Member 1)
- Reads everything → writes routing keys + user-answer keys. No LLM. Full flow: `architecture_and_graph.md`
- Tests: `tests/test_router.py`, `test_phase.py`, `test_checks.py`, `test_actions.py`. Event: `actions.event(message, agent="supervisor")`
- `prompts/chat_route.md` is unused (planned chat router)

## Profile (`agents/profile/`, Member 2)
- `cv_text` (+ `session_id` for logs) → `profile`, `events`. Config `configs/profile.yaml` (model, chunking, grounding, confidence)
- Model `gpt-oss-20b`, fallback `gpt-oss-120b` **only on 429**; other errors re-raised raw, counted per chunk
- Pipeline: `textprep.clean_text` → strip contact (`tools.pii`) → `detect_sections` → `chunking.plan_chunks` (≤ `max_chars`)
  → one call per chunk → `grounding.apply_grounding` → coverage < 0.90 → one retry → `builder.merge_extractions` + `build_candidate_profile`
- Failure: no key → raises `LLMConfigurationError` · every chunk fails → raises `ProfileExtractionError` ·
  no readable sections → empty profile, `parse_confidence` 0 (the Supervisor asks the user)
- Event: `{"agent","message","status": "finished"|"failed","data": {parse_confidence, coverage, missing_sections, warnings, ...}}`
- Patch: `agents.profile.llm_client.structured_call` (fixture `fake_llm` in `tests/profile/conftest.py`),
  `agents.profile.tools.normalize_skills` (`with_normalizer`), `agents.profile.agent.MAX_CHUNK_CHARS`
- Gotchas: ids assigned in `builder.py` (`exp1`, `exp1_b1`, `proj1`, `edu1`). `Education` has no detail lines (GPA dropped).
  `load_cv` returns raw text WITH contact data; the API should call `agents.profile.tools.strip_contact(raw) -> (text, ContactBlock)`.
  `llm_output.py` is a re-export shim of `llm_schemas.py`; delete it once old branches are merged

## Interview Coach (`agents/interview/`, Member 6)
- `job`, `profile`, `interview` → `interview` (list[InterviewTurn]), `events`, `stopped`. Config `configs/interview.yaml`
- Roles: `planner` 20b → 120b (temp 0.6), `scorer` 120b → `qwen/qwen3.8-27b` (temp 0). Fallback on ANY error
- One step per call: 1st call plans 6-8 questions (≥2 technical, ≥1 behavioral) and returns them unanswered;
  later calls `interrupt({"kind": "interview_answer"|"interview_follow_up", "text", "index", "total"})`, resume `{"answer"}` or `{"stop": true}`
- Failure: any LLM failure → `LLMUnavailableError` → plan from `tools/interview/question_bank.py`, or neutral 3/5 scores
- Scores clamped to 1-5 in code; at most one follow-up per question; only compact job/profile JSON is sent
- Patch: `agents.interview.agent.structured_call` and `agents.interview.agent.interrupt` (tests: `test_interview_agent.py`, `test_interview_graph.py`)

## Resume Writer (`agents/writer/`, Member 4)
- `profile`, `job`, `gap`, `round`, `critique`, `draft`, `llm` → `draft`, `round`, `events`. Config `configs/writer.yaml` (120b, temp 0.4, effort medium)
- No draft → `generate_initial_draft` (version forced to 1); else critique → `delta_repair`: only `unsupported`/`partial` claim
  checks are re-sent (matched by `bullet_id` like `summary`/`sec_0_b_1`, then by index, then by text); supported bullets stay locked
- `validate_writer_output(draft, profile)` raises ValueError on empty or unknown `source_ids` (alias `validate_draft`)
- Prompts: Jinja2 `prompts/system.md`, `prompts/task.md` (`mode` = `initial` | `repair`). No fallback model; LLM errors propagate
- Patch: put a `MagicMock` in `state["llm"]` whose `.with_structured_output().invoke()` returns `WriterResumeOut`/`DeltaRepairOutput`
- Gotchas: `state["llm"]` is not a GraphState key and won't serialize in a checkpointer.
  `run` returns `round+1` while `route_to` already did `round+1` → double increment; after one rejection round = 4 and `decide` raises.
  The fake writer doesn't increment, so graph tests miss it. Inputs read with `state.get(...) or {}` (no `require`)

## Job Intel / Critic (not written: fakes only)
- `job_intel`: `job_text` → `job: JobAnalysis`, `events`. Must set `is_valid_job_post`. Owner Member 3 (also `tools/skill_normalizer.py`)
- `critic`: `draft` (+ profile, job) → `critique: Critique`, `events`. `passed` only with zero unsupported claims. Owner Member 5
- To build one: `agents/<name>/agent.py:run`, follow the layout rules in CLAUDE.md, flip `configs/agents.yaml` to `real`, update this file

## Fakes (`agents/fakes.py`)
- `get_fake(name, scenario="happy")` → `run(state)` loading `tests/fixtures/<name>.json`; `load_fixture(name)`; `FIXTURES_DIR`
- Scenarios: `not_a_job` (job invalid), `unclear_cv` (confidence 0.4), `low_fit` (no skills),
  `critic_rejects_once` (round 1 fails), `critic_rejects_always`. Fakes `require()` the same inputs as the real agents
