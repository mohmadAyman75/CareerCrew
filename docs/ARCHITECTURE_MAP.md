# CareerCrew: architecture map (study guide)

How to read this file: Diagram 1 is the big picture (one session from start to end). Diagram 2 shows the
shared pieces every agent uses. Diagram 3 zooms into each real agent. The table at the end lists every
file in the order a request passes through it, so you can read the code top to bottom.

Legend: `file.py: function`. Dashed arrows = the user answers a paused session.
The graph always runs the five real agents (`graph/registry.py`). There is no fake mode in the app: tests swap in
offline stand-ins from `tests/fakes.py` with `build_graph(agents=...)`.

---

## Diagram 1: end-to-end pipeline and routing

Every node returns to the Supervisor. Only the Supervisor decides what runs next (hub and spoke).

```mermaid
flowchart TD
    IN["User or API: cv_text + job_text"] --> SS["session.py: start_session"]
    SS --> SR["supervisor/agent.py: run"]

    subgraph SUP["Supervisor hub, no LLM"]
        SR --> DEC["router.py: decide, stopped checked first"]
        DEC -->|"1. bad input?"| CHK["checks.py: run_input_checks"]
        DEC -->|"2. where are we?"| PH["phase.py: detect_phase"]
        DEC -->|"3. after-agent checks"| CHK2["checks.py: job_is_real, cv_is_clear, fit_is_high_enough"]
        DEC -->|"RoutingDecision"| RT["actions.py: route_to"]
    end

    RT --> NS["builder.py: next_steps"]

    NS -->|"start, parallel"| PRO["profile/agent.py: run"]
    NS -->|"start, parallel"| JOB["job_intel/agent.py: run"]
    NS -->|"analyzed"| FIT["fit_check.py: run"]
    NS -->|"ready_to_write, or rejected and round under 3"| WR["writer/agent.py: run"]
    NS -->|"drafted"| CR["critic/agent.py: run"]
    NS -->|"approved, or interviewing"| IV["interview/agent.py: run"]
    NS -->|"needs the user"| ASK["actions.py: ask_user"]
    NS -->|"stopped or done"| FIN(["END"])

    PRO -->|"profile"| SR
    JOB -->|"job"| SR
    FIT -->|"gap, fit_score"| SR
    WR -->|"draft"| SR
    CR -->|"critique passed or rejected"| SR
    IV -->|"interview turns"| SR
    ASK -->|"apply_answer"| SR

    ANS["session.py: answer_question"] -.->|"fix_input, not_a_job, unclear_cv, low_fit, approve"| ASK
    ANS -.->|"interview_answer, interview_follow_up"| IV
```

Phases (`phase.py`), checked in order: `start` (no profile or no job) → `analyzed` (no gap) →
`ready_to_write` (no draft) → `drafted` (no critique) → `interviewing` / `done` (interview present) →
`passed` / `rejected` (from `critique.passed`).

Loops:
- **Writer ↔ Critic.** On every trip to the writer, `route_to` adds 1 to `round`, moves `critique` to
  `last_critique` and clears `critique`. The loop stops at `max_rounds` = 3, then asks the user `approve`.
- **Interview.** The first call plans the questions. Each later call asks one question with `interrupt()`
  and scores the answer. An empty plan (`[]`) counts as `done`.
- **ask_user.** `interrupt()` pauses the graph. `apply_answer` sets a flag, ends the session (`stopped`),
  or replaces the texts and clears every old result (`RESET_RESULTS`).

---

## Diagram 2: shared core, configs, schemas and tools

```mermaid
flowchart LR
    subgraph CFG["configs and config.py"]
        CPY["config.py: load_yaml, load_settings, model_settings"]
        YSET["settings.yaml (models, paths, limits)"]
        YS["supervisor.yaml"]
        YP["profile.yaml"]
        YW["writer.yaml"]
        YC["critic.yaml"]
        YJ["job_intel.yaml"]
    end

    subgraph CORE["core"]
        ENV["env.py: load_env"]
        LLM["llm.py: structured_call"]
        EV["events.py: make_event"]
        PR["prompts.py: read_prompt"]
    end

    subgraph CLIENTS["one llm_client.py per agent"]
        PLC["profile/llm_client.py: structured_call"]
        WLC["writer/llm_client.py: structured_call"]
        ILC["interview/llm_client.py: structured_call"]
        CLC["critic/llm_client.py: structured_call"]
        JLC["job_intel/llm_client.py: structured_call"]
    end

    subgraph AG["agents and graph nodes"]
        SUPA["supervisor"]
        PROA["profile"]
        WRA["writer"]
        IVA["interview"]
        CRA["critic"]
        JIA["job_intel"]
        FITN["graph/fit_check.py"]
        REG["graph/registry.py: get_agent"]
    end

    subgraph TL["tools"]
        DP["document_parser.py: load_cv, load_job"]
        CS["cv_sections.py: detect_sections"]
        PII["pii.py: split_contact_block"]
        QB["interview/question_bank.py: search_question_bank"]
        SC["interview/scoring.py: score_answer"]
        DX["docx_export.py: generate_resume_docx"]
        MS["match_score.py: calculate_match_score"]
        OBS["observability/tracing.py: critic_trace"]
    end

    subgraph SCH["schemas, held in graph/state.py GraphState"]
        SP["profile.py: CandidateProfile"]
        SJ["job.py: JobAnalysis, GapReport"]
        SRS["resume.py: TailoredResume"]
        SCR["critique.py: Critique"]
        SI["interview.py: InterviewTurn"]
        SRO["routing.py: RoutingDecision, Question"]
    end

    GROQ(["Groq API"])

    CPY --> ENV
    ENV --> LLM
    LLM --> GROQ
    PLC --> LLM
    WLC --> LLM
    ILC --> LLM
    CLC --> LLM
    JLC --> LLM

    YS --> SUPA
    YS --> FITN
    YSET --> PLC
    YSET --> WLC
    YSET --> ILC
    YSET --> CLC
    YSET --> JLC
    YSET --> SUPA
    YSET --> CRA
    YP --> PROA
    YW --> WRA
    YC --> CRA
    YC --> MS
    YJ --> JIA

    PROA --> PLC
    WRA --> WLC
    IVA --> ILC
    CRA --> CLC
    JIA --> JLC

    EV --> SUPA
    EV --> PROA
    EV --> WRA
    EV --> IVA
    EV --> CRA
    EV --> JIA
    EV --> FITN
    PR --> PROA
    PR --> IVA
    PR --> CRA
    PR --> JIA

    PROA --> CS
    PROA --> PII
    IVA --> QB
    IVA --> SC
    CRA --> MS
    CRA --> OBS
    DP -.->|"scripts and tests"| SUPA
    DX -.->|"not wired in the graph yet"| SRS

    PROA --> SP
    JIA --> SJ
    FITN --> SJ
    WRA --> SRS
    CRA --> SCR
    IVA --> SI
    SUPA --> SRO
```

Rules this diagram shows:
- Only `core/llm.py` talks to Groq. Each agent reaches it through its own `llm_client.py`, which reads that
  agent's model from `configs/settings.yaml` (the control panel: models, run paths, session limits).
- Every timeline line comes from `core/events.py: make_event`.
- Profile, job intel, interview and critic prompts are read with `core/prompts.py`. The writer renders Jinja2 templates directly.

---

## Diagram 3: inside each real agent

```mermaid
flowchart TD
    subgraph SUPV["agents/supervisor"]
        S1["agent.py: run"] --> S2["router.py: decide"]
        S2 --> S3["checks.py: run_input_checks"]
        S2 --> S4["phase.py: detect_phase"]
        S2 --> S5["checks.py: job_is_real, cv_is_clear, fit_is_high_enough"]
        S2 -->|"RoutingDecision"| S6["actions.py: route_to"]
        S7["actions.py: ask_user"] -->|"interrupt, then answer"| S8["actions.py: apply_answer"]
        S8 -->|"new cv_text or job_text"| S9["actions.py: new_inputs, RESET_RESULTS"]
    end

    subgraph PROF["agents/profile"]
        P1["agent.py: run"] --> P2["agent.py: _ensure_no_contact"]
        P2 --> P3["textprep.py: clean_text"]
        P2 --> P4["tools.py: split_contact_block, redact_pii"]
        P1 --> P5["tools.py: detect_sections"]
        P5 --> P6["chunking.py: plan_chunks"]
        P6 --> P7["agent.py: _process_chunk"]
        P7 --> P8["agent.py: _call_llm"]
        P8 --> P9["llm_client.py: structured_call"]
        P7 --> P10["grounding.py: apply_grounding, coverage"]
        P10 -->|"coverage under 0.90: retry with missed lines"| P8
        P7 --> P11["builder.py: merge_extractions"]
        P11 --> P12["tools.py: normalize_skills_safe"]
        P12 --> P13["builder.py: build_candidate_profile"]
        P13 --> P14["cleaning.py: normalize_date, clean_text_field"]
        P13 --> P15["grounding.py: link_skill_evidence"]
        P13 --> P16["grounding.py: compute_parse_confidence"]
        P16 -->|"profile"| P17(["CandidateProfile"])
    end

    subgraph JOBI["agents/job_intel"]
        J1["agent.py: run"] --> J2["agent.py: compact_job_text"]
        J2 --> J3["agent.py: build_prompts"]
        J3 --> J4["llm_client.py: structured_call"]
        J4 --> J5["agent.py: to_requirements, is_grounded"]
        J5 --> J6["agent.py: clean_min_years, clean_lines"]
        J6 -->|"job"| J7(["JobAnalysis"])
    end

    subgraph WRIT["agents/writer"]
        W1["agent.py: run"] -->|"no draft"| W2["ResumeWriterAgent.generate_initial_draft"]
        W1 -->|"last_critique"| W3["ResumeWriterAgent.delta_repair"]
        W2 --> W4["llm_client.py: structured_call"]
        W3 --> W4
        W4 --> W5["ResumeWriterAgent._to_resume_model"]
        W5 --> W6["agent.py: validate_writer_output"]
        W6 -->|"invalid ids"| W7["agent.py: find_invalid_source_ids, build_correction"]
        W7 -->|"one retry"| W4
        W6 -->|"still invalid"| W8["agent.py: drop_ungrounded or keep previous draft"]
        W6 -->|"ok"| W9["agent.py: _result"]
        W8 --> W9
        W9 -->|"draft"| W10(["TailoredResume"])
    end

    subgraph INTV["agents/interview"]
        I1["agent.py: run"] -->|"first call"| I2["agent.py: plan_questions"]
        I2 --> I3["llm_client.py: structured_call planner"]
        I2 -->|"LLM down or bad plan"| I4["question_bank.py: search_question_bank"]
        I1 -->|"next calls"| I5["agent.py: _ask, interrupt"]
        I5 --> I6["agent.py: evaluate"]
        I6 --> I7["llm_client.py: structured_call scorer"]
        I6 --> I8["agent.py: to_score"]
        I8 --> I9["scoring.py: score_answer"]
        I9 -->|"interview"| I10(["list of InterviewTurn"])
    end

    subgraph CRIT["agents/critic"]
        C1["agent.py: run"] --> C2["match_score.py: calculate_match_score"]
        C1 --> C3["agent.py: extract_profile_facts, collect_claims"]
        C3 --> C4["agent.py: build_prompts"]
        C4 --> C5["llm_client.py: structured_call"]
        C5 -->|"LLM down: code-only review"| C7
        C3 --> C6["agent.py: _deterministic_claim_issue"]
        C5 --> C7["agent.py: merge verdicts, code checks win"]
        C6 --> C7
        C2 --> C7
        C7 -->|"critique"| C8(["Critique"])
    end
```

Outputs, failures and fallbacks:
- **Supervisor.** Writes only the routing keys (`next_steps`, `instruction`, `question`, `round`,
  `last_critique`) and the answer flags.
- **Profile.** An unreadable CV gives an empty profile with `parse_confidence` 0, so the Supervisor asks
  `unclear_cv`. If every LLM call fails, it raises `ProfileExtractionError`.
- **Job Intel.** Requirements whose words are not in the post are dropped, duplicates merge (must wins).
  A text that is not a job post gives `is_valid_job_post=False`, so the Supervisor asks `not_a_job`.
  An LLM error is raised (the API must catch it).
- **Writer.** If a draft cites an invented id, it asks the LLM once more. If that also fails:
  - on a repair trip, it keeps the previous draft;
  - on the first draft, it drops the ungrounded bullets, or raises `WriterOutputError` if nothing
    grounded is left.
- **Interview.** If the LLM is down, the questions come from the question bank and the scores are a
  neutral 3/5. `{"stop": true}` sets `stopped`.
- **Critic.** Code checks (each id must exist, each number must be in the cited source) cannot be overruled
  by the LLM. `passed` = no unsupported claim and Match Score ≥ 75. If the LLM is down, it returns a
  code-only review (unchecked claims `partial`, event `status: failed`) instead of crashing.

---

## File-by-file study guide (in request order)

| # | File Path | Main Functions / Classes | Role in 1 Line | Reads / Writes (State or Files) |
|---|---|---|---|---|
| 1 | `tools/document_parser.py` | `load_cv`, `load_job` | Turns the uploaded PDF and .txt into plain text | Reads CV PDF, job .txt |
| 2 | `scripts/run_session.py` | `main`, `AUTO_ANSWERS` | Terminal runner: one full session with auto answers | Reads `data/samples/*` |
| 3 | `graph/session.py` | `start_session`, `answer_question`, `open_question`, `get_session_state` | The only API to the graph (thread_id = session_id) | W: `session_id`, `cv_text`, `job_text`, `round`=0 |
| 4 | `graph/builder.py` | `build_graph`, `next_steps`, `PATH_MAP`, `SAVED_SCHEMAS` | Builds the hub-and-spoke graph and its checkpointer | R: `next_steps` |
| 5 | `graph/state.py` | `GraphState` | The shared state: one owner per key | Defines every key |
| 6 | `graph/registry.py` | `get_agent`, `WORKER_AGENTS` | Loads each real agent's `run` | Imports `agents/<name>/agent.py` |
| 7 | `config.py` | `load_yaml`, `load_settings`, `model_settings`, `ROOT` | Loads `configs/*.yaml` and the `settings.yaml` control panel | Reads `configs/` |
| 8 | `agents/supervisor/agent.py` | `run` | Supervisor node: `decide` then `route_to` | R: all |
| 9 | `agents/supervisor/router.py` | `decide`, `go`, `ask`, `approval_question` | Rule table: the state gives the next step | R: all, `round`, `stopped`, flags |
| 10 | `agents/supervisor/checks.py` | `run_input_checks`, `job_is_real`, `cv_is_clear`, `fit_is_high_enough` | Input problems → a message for the user | R: `cv_text`, `job_text`, `job`, `profile`, `fit_score`; `supervisor.yaml`, `settings.yaml` |
| 11 | `agents/supervisor/phase.py` | `detect_phase`, `has` | Which step comes next, from the keys present | R: `profile`, `job`, `gap`, `draft`, `critique`, `interview` |
| 12 | `schemas/routing.py` | `RoutingDecision`, `Question`, `NextStep`, `QuestionKind` | Allowed routes and question kinds | — |
| 13 | `agents/supervisor/actions.py` | `route_to`, `ask_user`, `apply_answer`, `new_inputs`, `RESET_RESULTS` | Applies the decision; pauses for the user | W: `next_steps`, `instruction`, `question`, `round`, `critique`, `last_critique`, flags |
| 14 | `core/events.py` | `make_event` | One timeline line `{agent, message, ...}` | W: `events` (append) |
| 15 | `graph/validate.py` | `require`, `require_dict` | A missing or wrong-typed key is our bug → raise | R: any key |
| 16 | `agents/profile/agent.py` | `run`, `_ensure_no_contact`, `_process_chunk`, `_call_llm`, `ProfileExtractionError` | CV text → `CandidateProfile` | R: `cv_text`; W: `profile`, `events` |
| 17 | `agents/profile/textprep.py` | `clean_text` | Removes page markers, odd glyphs, hyphen wraps | — |
| 18 | `agents/profile/tools.py` | `strip_contact`, `normalize_skills_safe` (+ re-exports) | The profile agent's access to the shared tools | — |
| 19 | `tools/pii.py` | `split_contact_block`, `find_contact_tokens`, `redact_pii`, `ContactBlock` | Keeps contact data away from the LLM | — |
| 20 | `tools/cv_sections.py` | `detect_sections`, `match_heading`, `Section` | Splits the CV into typed sections | — |
| 21 | `agents/profile/chunking.py` | `plan_chunks`, `Chunk` | Groups sections into chunks under `max_chars` | Reads `profile.yaml` |
| 22 | `core/prompts.py` | `read_prompt` | Reads `agents/<name>/prompts/*.md` | Reads prompt files |
| 23 | `agents/profile/llm_client.py` | `structured_call` | Profile → core LLM (fallback only on 429) | Reads `settings.yaml` |
| 24 | `core/llm.py` | `structured_call`, `build_chat_model`, `require_groq_key`, `LLMError` family | The only Groq caller, with model fallback | Reads `GROQ_API_KEY` |
| 25 | `core/env.py` | `load_env` | Loads `.env` once, never overrides | Reads `.env` |
| 26 | `agents/profile/llm_schemas.py` | `ProfileExtractionOut`, `ExperienceOut`, `EducationOut` | Strict LLM output for one chunk | — |
| 27 | `agents/profile/grounding.py` | `apply_grounding`, `coverage`, `uncovered_lines`, `link_skill_evidence`, `compute_parse_confidence` | Drops anything not in the CV; scores confidence | Reads `profile.yaml` |
| 28 | `agents/profile/builder.py` | `merge_extractions`, `build_candidate_profile` | Merges chunks, assigns ids (`exp1_b1`) | — |
| 29 | `agents/profile/cleaning.py` | `normalize_date`, `clean_bullet`, `clean_skill_list` | Tidies dates, bullets, skills | — |
| 30 | `agents/profile/settings.py` | `SETTINGS`, `MIN_PARSE_CONFIDENCE` | The profile agent's settings | Reads `profile.yaml`, `settings.yaml` |
| 31 | `schemas/profile.py` | `CandidateProfile`, `Experience`, `Bullet`, `Education`, `Skill` | The structured CV | — |
| 32 | `agents/job_intel/agent.py` | `run`, `compact_job_text`, `build_prompts`, `to_requirements`, `is_grounded` | Job post → grounded `JobAnalysis` | R: `job_text`; W: `job`, `events` |
| 33 | `agents/job_intel/llm_client.py` | `structured_call`, `MODEL` | Job Intel → core LLM (20b, then 120b) | Reads `settings.yaml` |
| 34 | `agents/job_intel/llm_schemas.py` | `JobAnalysisOut`, `RequirementOut` | Strict LLM output for the job | — |
| 35 | `schemas/job.py` | `JobAnalysis`, `SkillRequirement`, `GapReport` | Job requirements and gap report | — |
| 36 | `graph/fit_check.py` | `run`, `compute_gap`, `compute_fit_score` | Skill match via `tools/skill_normalizer.py`, weighted fit score 0-100 | R: `profile`, `job`; W: `gap`, `fit_score` |
| 37 | `agents/writer/agent.py` | `run`, `ResumeWriterAgent`, `validate_writer_output`, `drop_ungrounded`, `WriterOutputError` | Tailored, fact-grounded draft + delta repair | R: `profile`, `job`, `gap`, `draft`, `last_critique`; W: `draft`, `events` |
| 38 | `agents/writer/llm_client.py` | `structured_call` | Writer → core LLM (one model) | Reads `settings.yaml` |
| 39 | `agents/writer/llm_schemas.py` | `WriterResumeOut`, `DeltaRepairOutput`, `RepairedBullet` | Strict LLM output for draft and repair | — |
| 40 | `agents/writer/prompts/task.md` | Jinja `mode` = initial / repair, `correction` | The writer's task prompt | — |
| 41 | `schemas/resume.py` | `TailoredResume`, `TailoredRole`, `TailoredProject`, `SkillGroup`, `TailoredBullet` | The tailored CV: bullets grouped by role/project, headers copied from the profile (every bullet cites ids) | — |
| 42 | `agents/critic/agent.py` | `run`, `extract_profile_facts`, `collect_claims`, `build_prompts`, `format_issues` | Fact-checks every claim, scores the draft | R: `draft`, `profile`, `job`, `gap`, `fit_score`; W: `critique`, `events` |
| 43 | `tools/match_score.py` | `calculate_match_score`, `skill_coverage` | Deterministic Match Score, 5 weighted dimensions | Reads `critic.yaml` |
| 44 | `agents/critic/llm_client.py` | `structured_call`, `MODEL` | Critic → core LLM (120b, then 20b) | Reads `settings.yaml` |
| 45 | `agents/critic/llm_schemas.py` | `CriticReviewOut`, `ClaimCheckOut` | Strict LLM output: one verdict per claim | — |
| 46 | `observability/tracing.py` | `critic_trace` | Optional Langfuse trace (off by default) | Reads `LANGFUSE_*` env |
| 47 | `schemas/critique.py` | `Critique`, `ClaimCheck` | The critic's verdict | — |
| 48 | `agents/interview/agent.py` | `run`, `plan_questions`, `_ask`, `evaluate`, `to_score` | Mock interview: one question per call | R: `job`, `profile`, `interview`; W: `interview`, `stopped`, `events` |
| 49 | `agents/interview/llm_client.py` | `structured_call`, `ROLES` | Interview → core LLM (planner, scorer) | Reads `settings.yaml` |
| 50 | `agents/interview/llm_schemas.py` | `QuestionPlanOut`, `PlannedQuestion`, `AnswerEvalOut` | Strict LLM output for plan and score | — |
| 51 | `tools/interview/question_bank.py` | `search_question_bank` | Deterministic question plan (fallback) | — |
| 52 | `tools/interview/scoring.py` | `score_answer`, `calculate_overall_score` | Builds `AnswerScore` | — |
| 53 | `schemas/interview.py` | `InterviewTurn`, `AnswerScore` | One question, answer, score | — |
| 54 | `tools/docx_export.py` | `generate_resume_docx`, `convert_docx_to_pdf` | Exports the tailored CV in the executive Arial template (called by `scripts/run_session.py`, not by the graph) | Writes .docx / .pdf |
| 55 | `tools/dates.py` | `format_date`, `format_date_range` | "2025-08" → "Aug 2025", ranges with "Present" | — |

Where to go deeper: `.claude/context/architecture_and_graph.md` (state, routing),
`.claude/context/agents_contracts.md` (each agent's inputs, outputs, failures),
`.claude/context/core_and_tools.md` (shared APIs), `agents/<name>/README.md`.
