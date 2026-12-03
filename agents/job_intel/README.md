# Job Intelligence Agent (Member 3)

Reads the job post and returns a `JobAnalysis`: is it a real job post, the title, seniority,
minimum years, the required skills (must / nice) and the responsibilities.

## Contract

| Reads | Writes | Config |
|---|---|---|
| `job_text` | `job: JobAnalysis`, `events` | `configs/job_intel.yaml` |

It runs in parallel with the Profile agent (the Supervisor's `start` step), so it never sees the
profile. The gap report and the first fit score come later from `graph/fit_check.py`.

## Pipeline (`agent.py:run`)

1. **`compact_job_text`**: tidies whitespace. A post longer than `text.max_chars` (9,000, about
   2,300 tokens) first loses its boilerplate sections (`text.skip_headings`: benefits, about us,
   how to apply ...), then is cut on a line boundary. Typical posts are sent unchanged.
2. **One LLM call** (`llm_client.structured_call` → `core/llm.py`): `gpt-oss-20b`, low reasoning
   effort, temperature 0; `gpt-oss-120b` after any error. Strict output `llm_schemas.JobAnalysisOut`.
   Static rules first (`prompts/system.md`), the post last (`prompts/task.md`), for prompt caching.
3. **Code checks** (the LLM never has the last word):
   - a requirement whose words are not in the post (below `grounding.requirement` = 80%) is dropped;
   - duplicate skills (same label, any case) merge, and `must` wins over `nice`;
   - `min_years` outside 0..`max_min_years` becomes `null`;
   - `esco_id` is always `null` until `tools/skill_normalizer.py` exists; `implied` is never set
     (it is for O*NET-added skills, not built yet).

## Failure behavior

- **Not a job post**: not an error. `is_valid_job_post=False`, event `status: "failed"`, and the
  Supervisor asks the user for the real post (`not_a_job`).
- **LLM down**: `LLMUnavailableError` (no key: `LLMConfigurationError`) is not caught; the API must
  catch it. Without the LLM there is no honest job analysis to fall back to.

Event: `{"agent": "job_intel", "message", "status": "finished"|"failed",
"data": {"requirements", "must", "dropped_ungrounded": [raw, ...], "warnings": [...]}}`.
Warnings: `dropped_boilerplate_sections`, `truncated`, `no_requirements`.

## Tests

```powershell
venv/Scripts/python.exe -m pytest -q tests/test_job_intel.py        # unit tests, LLM stubbed
venv/Scripts/python.exe -m pytest -q tests/test_real_graph.py       # full sessions, all five agents real
```

Patch target: `agents.job_intel.agent.structured_call`. `tests/test_job_intel.py:fixture_out()`
turns `tests/fixtures/job.json` into the LLM's answer.

## Not built yet (spec section 4)

- ESCO normalization (`tools/skill_normalizer.py`, shared with Profile and Critic).
- O*NET occupation search to add `implied` skills.
- Evaluation: must-have recall ≥ 0.85 and precision ≥ 0.80 on 30 labeled job posts.
