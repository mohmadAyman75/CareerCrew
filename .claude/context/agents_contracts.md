# Agent contracts (agents/*/). Format: reads → writes | config | on failure | event | test patch targets | gotchas

## Supervisor (`agents/supervisor/`, Member 1)
- Reads everything → writes routing keys + user-answer keys. No LLM. Full flow: `architecture_and_graph.md`
- Tests: `tests/test_router.py`, `test_phase.py`, `test_checks.py`, `test_actions.py`. Event: `actions.event(message, agent="supervisor")`.
  `prompts/chat_route.md` is unused (planned chat router)

## Profile (`agents/profile/`, Member 2)
- `cv_text` (+ `session_id` for logs) → `profile`, `events`. Config `configs/profile.yaml` (chunking, grounding, confidence)
- Model `gpt-oss-20b`, fallback `gpt-oss-120b` **only on 429**; other errors re-raised raw, counted per chunk
- Pipeline: `textprep.clean_text` → strip contact (`tools.pii`) → `detect_sections` → `chunking.plan_chunks` (≤ `max_chars`)
  → one call per chunk → `grounding.apply_grounding` → coverage < 0.90 → one retry → `builder.merge_extractions` + `build_candidate_profile`
- Failure: no key → raises `LLMConfigurationError` · every chunk fails → raises `ProfileExtractionError` ·
  no readable sections → empty profile, `parse_confidence` 0 (the Supervisor asks the user)
- Event `data`: parse_confidence, coverage, missing_sections, warnings, ... Patch: `agents.profile.llm_client.structured_call`
  (fixture `fake_llm`, `tests/profile/conftest.py`), `agents.profile.tools.normalize_skills` (`with_normalizer`), `agent.MAX_CHUNK_CHARS`
- Gotchas: ids assigned in `builder.py` (`exp1`, `exp1_b1`, `proj1`, `edu1`). `Education` has no detail lines (GPA dropped).
  `load_cv` returns raw text WITH contact data; the API should call `agents.profile.tools.strip_contact(raw) -> (text, ContactBlock)`.
  `llm_output.py` is a re-export shim of `llm_schemas.py`; delete it once old branches are merged

## Interview Coach (`agents/interview/`, Member 6)
- `job`, `profile`, `interview` → `interview` (list[InterviewTurn]), `events`, `stopped`. Models: `settings.yaml` → `models.interview`
- Roles: `planner` 20b → 120b (temp 0.6), `scorer` 120b → `qwen/qwen3.8-27b` (temp 0). Fallback on ANY error.
  Scores clamped to 1-5 in code; at most one follow-up per question; only compact job/profile JSON is sent
- One step per call: 1st call plans 6-8 questions (≥2 technical, ≥1 behavioral) and returns them unanswered;
  later calls `interrupt({"kind": "interview_answer"|"interview_follow_up", "text", "index", "total"})`, resume `{"answer"}` or `{"stop": true}`
- Failure: any LLM failure → `LLMUnavailableError` → plan from `tools/interview/question_bank.py`, or neutral 3/5 scores.
  Empty plan → returns `interview: []` + `status: "failed"` event; the Supervisor reads `[]` as DONE
- Patch: `agents.interview.agent.structured_call` and `agents.interview.agent.interrupt` (tests: `test_interview_agent.py`, `test_interview_graph.py`)

## Resume Writer (`agents/writer/`, Member 4)
- `profile`, `job`, `gap`, `draft`, `last_critique` → `draft`, `events` (never `round`). Model `settings.yaml` → `models.writer` (120b → 20b, effort low)
- No draft → `generate_initial_draft` (version forced to 1); else `last_critique` → `delta_repair`: only `unsupported`/`partial` claim
  checks re-sent (by `bullet_id`/index/text; `Not verified:` skipped), others locked. Draft gets `compact_profile`/`compact_job`
- `validate_writer_output` (alias `validate_draft`) raises ValueError on empty/unknown `source_ids`; `run` re-asks `validation_retries`
  (1) times with a `correction` (bad + valid ids). Still bad: repair → keep previous (`fallback: kept_previous`); first draft →
  `drop_ungrounded`, or `WriterOutputError` if nothing is left. Event `data`: `retries`, `invalid_source_ids`, `dropped_bullets`, `fallback`
- Jinja2 `prompts/system.md`, `task.md` (`mode` initial|repair). Fallback only on 429/bad JSON, errors propagate. Patch: `agents.writer.agent.structured_call`
- Gotchas: inputs read with `state.get(...) or {}` (no `require`). A profile with no ids skips the id check entirely.
  `ClaimCheck` has no `bullet_id`, so repair matches the Critic's exact text. `task.md` reads job fields that don't exist (`company`)

## Critic (`agents/critic/`, Member 5)
- `draft`, `profile`, `job`, `gap`, `fit_score` → `critique`, `events`. Model `settings.yaml` → `models.critic` (120b → 20b on ANY error); `critic.yaml`:
  provisional `match_score.weights`, `session.critic_pass_threshold` 75 (`settings.yaml`). `passed` = 0 unsupported AND match_score ≥ threshold
- Code checks win: ids = the Writer's citable set (exp1, exp1_b1, proj1, edu1); each number must be in the cited text (+ role
  title/org/dates). LLM gets compact job + each claim's cited sources only; verdicts matched by `bullet_id` only (LLM does not echo the text)
- LLM down (`LLMUnavailableError`) → code-only review, unflagged claims `partial`; event `status: failed`, `data.fallback: "code_only"`
  (`data` also: `match_score`, `passed`, `unsupported`, `partial`). Patch: `agents.critic.agent.structured_call` / `.PASS_THRESHOLD`
- Gotcha: a draft rejected only for a low score has nothing flagged, so it returns unchanged until `max_rounds`. Eval: `scripts/run_eval.py`

## Job Intel (`agents/job_intel/`, Member 3). Runs in parallel with Profile, never sees the profile
- `job_text` → `job`, `events`. `configs/job_intel.yaml`: 20b → 120b on ANY error, temp 0, effort low; `text.max_chars` 9000
- `compact_job_text` (long post: drop `skip_headings` sections, then cut) → one call → code: drop requirements < 80% of words
  in the post, merge duplicate labels (must wins), `min_years` outside 0..30 → null; `esco_id` null, never `implied`
- Not a job post → `is_valid_job_post=False`, event `status: failed` (Supervisor asks `not_a_job`). LLM error → raised (API catches).
  Event `data`: `requirements`, `must`, `dropped_ungrounded`, `warnings`. Patch: `agents.job_intel.agent.structured_call`

## Test stand-ins (`tests/fakes.py`, tests only: the app always runs the real agents)
- `fake_agents(scenario="happy", names=WORKER_AGENTS)` → `{name: run}` for `build_graph(agents=...)`; each loads `tests/fixtures/<name>.json`.
  Scenarios: `not_a_job`, `unclear_cv` (conf 0.4), `low_fit` (no skills), `critic_rejects_once`/`_always`. Same `require()`s as real
