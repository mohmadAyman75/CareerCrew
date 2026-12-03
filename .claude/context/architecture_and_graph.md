# Architecture & graph (graph/, agents/supervisor/)

## GraphState (`graph/state.py`, TypedDict total=False). One owner per key
| Key | Type | Owner |
|---|---|---|
| `session_id`, `cv_text`, `job_text` | str | API (`start_session`); `ask_user` may replace the texts |
| `profile` | `CandidateProfile \| None` | profile |
| `job` | `JobAnalysis \| None` | job_intel |
| `gap`, `fit_score` (0-100) | `GapReport \| None`, `float \| None` | fit_check |
| `draft` | `TailoredResume \| None` | writer |
| `critique` | `Critique \| None` | critic (Supervisor resets it to None before each writer trip) |
| `interview` | `list[InterviewTurn] \| None` | interview. `interview_plan` exists but is unused |
| `next_steps: list[str]`, `instruction`, `question: Question \| None`, `round: int` | | Supervisor (only it writes `round`) |
| `last_critique` | `Critique \| None` | Supervisor: the rejected review the writer repairs from |
| `cv_confirmed`, `continue_low_fit`, `approved`, `stopped` | bool | `ask_user` (interview may set `stopped`) |
| `events` | `Annotated[list[dict], operator.add]` | everyone: append only, never replace |

## Graph (`graph/builder.py`)
- `build_graph(agents=None, checkpointer=None)`: always the real agents; `agents={name: run}` swaps nodes (tests only)
- Nodes: `supervisor`, `fit_check`, `ask_user`, + `WORKER_AGENTS = ("profile","job_intel","writer","critic","interview")`
- START → supervisor; every node → supervisor; supervisor → `next_steps(state)` via `PATH_MAP` (`"end"` → END)
- `next_steps` with >1 item = parallel fan-out (only profile + job_intel today)
- Default checkpointer: `InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=SAVED_SCHEMAS))`

## Supervisor pipeline (`agents/supervisor/agent.py:run`)
`detect_phase` (phase.py) → `run_input_checks` (checks.py) → `decide` (router.py) → `route_to` (actions.py). No LLM.

Phases, checked in this order (a missing key = step not run yet, not a bug):
no profile or no job → `start` · no gap → `analyzed` · no draft → `ready_to_write` · no critique → `drafted` ·
interview present → `done` if every turn scored (or `[]`: nothing could be planned), else `interviewing` · else `passed`/`rejected` from `critique.passed`

`decide(state) -> RoutingDecision`, first match wins:
1. `stopped` → end (first, so a stop always ends cleanly)
2. `round` not int in 0..`max_rounds` → **raises** ValueError
3. input check fails (CV < `min_cv_chars`, Arabic ratio > `max_arabic_ratio`, job length, < `min_job_keywords`) → ask `fix_input`
4. `start` → missing of [profile, job_intel] (parallel)
5. `job.is_valid_job_post` False → ask `not_a_job`
6. `parse_confidence < min_parse_confidence` and not `cv_confirmed` → ask `unclear_cv`
7. `analyzed` → fit_check · `ready_to_write` → ask `low_fit` if `fit_score < min_fit_score` and not `continue_low_fit`, else writer
8. `drafted` → critic · `rejected` and round < max_rounds → writer, `instruction` = critique feedback joined
9. `passed`/`rejected` → interview if `approved`, else ask `approve` · `interviewing` → interview · `done` → end
- Thresholds: `configs/settings.yaml` → `session` (`min_parse_confidence` 0.6, `min_fit_score` 40, `max_rounds` 3)

## Actions (`agents/supervisor/actions.py`)
- `route_to(state, decision)` writes `next_steps`, `instruction`, `question`, `events`; if `next_steps == ["writer"]` also `round+1`, `last_critique=critique`, `critique=None`
- `ask_user(state)` node: `interrupt({"kind", "text"})`, then `apply_answer(kind, answer)`, `question=None`, user event
- Answers: any `{"stop": true}` → `stopped` · `fix_input`/`not_a_job` → `{"cv_text"}` and/or `{"job_text"}` → `RESET_RESULTS` (incl. `last_critique`) + texts ·
  `unclear_cv` `{"confirmed": bool}` or new `cv_text` · `low_fit` `{"continue": bool}` · `approve` `{"approved": bool}` · a `false` → `stopped`
- Question kinds (`schemas/routing.py:QuestionKind`): `fix_input`, `not_a_job`, `unclear_cv`, `low_fit`, `approve`

## Session API (`graph/session.py`), thread_id = session_id
`start_session(graph, session_id, cv_text, job_text)` · `answer_question(graph, session_id, answer: dict)` → next question dict or None ·
`open_question(graph, session_id)` · `get_session_state(graph, session_id)`. Interview pauses use the same mechanism (payloads in agents_contracts.md).
The web API wraps these in background threads: `api_and_ui.md`

## Registry, fit_check, validation
- `graph/registry.py:get_agent(name)` → `agents.<name>.agent.run` (must be callable). No fake mode, no `configs/agents.yaml`
- `graph/fit_check.py:run`: `tools/skill_normalizer` match (matched/partial/missing); score = weighted coverage of non-empty
  groups (`supervisor.yaml:fit_score_weights`); event `data` = breakdown + `matches`. `compute_gap`, `compute_fit_score`, `score_breakdown`
- `graph/validate.py`: `require(state, key, type_or_tuple)` returns the value or raises KeyError/TypeError; `require_dict(state, fn_name)`
