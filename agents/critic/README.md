# Critic Agent

The Critic Agent is Member 5's final resume-quality gate. It reads the Writer's
draft, the Profile ground truth, the job analysis, the gap report, and the fit
score, then returns a `Critique` through the existing LangGraph registry.

## Responsibilities

- Calculate a deterministic Match Score.
- Verify the summary and every role and project bullet against Profile source IDs.
- Classify evidence as `supported`, `partial`, or `unsupported`.
- Detect unsupported numbers, invalid source IDs, and invented factual claims.
- Check common resume formatting and writing-quality issues.
- Produce numbered, Writer-readable feedback.
- Pass only when there are no unsupported claims and the Match Score is at least 75.

## Inputs and outputs

Reads:

```text
draft, profile, job, gap, fit_score
```

Returns only:

```text
critique, events
```

`graph/registry.py` loads this `run` into the graph (the app always uses the real agents).

## Match Score methodology

The engine is [tools/match_score.py](../../tools/match_score.py). The dimensions
are must-have skills, nice-to-have skills, semantic relevance, seniority, and
formatting. Section headings are fixed by the export template, so the format check looks
only at pronouns, empty bullets, an empty summary, and a draft with no role and no project.

The default values in `configs/critic.yaml` are **provisional** and need team
approval:

```text
must      35%
nice      15%
semantic  25%
seniority 15%
format    10%
```

Weights must be numeric, non-negative, and sum to 1.0.

## Claim verification

1. **Code checks (cannot be overruled).** Every `source_id` must be an id the Writer may cite
   (`exp1`, `exp1_b1`, `proj1`, `edu1`: the same set as the Writer's own check). Every number in
   a claim must appear in the cited source text. A bullet's source text includes its role's
   title, organization, dates and tech stack, and the summary may also use the profile's own summary.
   Claims and their ids (`summary`, `role_0_b_1`, `project_1_b_0`) come from `draft.bullet_items()`.
2. **One LLM review** (`llm_client.structured_call` → `core/llm.py`, 120b then 20b on any error).
   It sends only the compact job and each claim with the text of its own cited sources, never
   the whole profile, to stay inside the 6,000-token budget. The LLM echoes `bullet_id` and
   `bullet_text`; its verdicts are matched by `bullet_id` first, then by exact text.
3. **Merge.** A code failure stays `unsupported`. A claim the LLM skipped is `unsupported`.

`passed` = zero unsupported claims AND Match Score ≥ `critic_pass_threshold` (75, `configs/settings.yaml`).

## Failure behavior

If every model fails (`LLMUnavailableError`), the Critic does not crash the session: it returns a
code-only review. Claims that pass the code checks get `partial` ("Not verified ..."), invented ids
and numbers are still `unsupported`, and the event has `status: "failed"`, `data.fallback: "code_only"`.

Event: `{"agent": "critic", "message", "status": "finished"|"failed",
"data": {match_score, passed, unsupported, partial, fallback}}`.

## Working with the Writer and the Supervisor

- The Supervisor alone counts `round`. Before a writer trip it moves `critique` to
  `last_critique`; the Writer repairs from `last_critique` (see `.claude/context/agents_contracts.md`).
- `ClaimCheck` has no `bullet_id` field, so the Writer finds each flagged claim by its exact
  `bullet_text`. The Critic always copies the draft's text, never the LLM's version of it.
- A draft rejected only for a low Match Score has nothing to repair: the Writer returns it
  unchanged and the loop ends at `max_rounds` with the `approve` question ("still has notes").

## Running

```powershell
venv/Scripts/python.exe -m pytest -q tests/test_critic.py           # unit tests, no key
venv/Scripts/python.exe -m pytest -q tests/test_real_graph.py       # full sessions with the real Critic, LLM stubbed
venv/Scripts/python.exe -m scripts.run_eval                         # offline 40-case baseline (no key)
venv/Scripts/python.exe -m scripts.run_eval --mode critic           # real Critic, needs GROQ_API_KEY
venv/Scripts/python.exe -m scripts.run_eval --mode baseline         # single 120b call, needs GROQ_API_KEY
```

The offline mode reads each case's category label, so its score is a baseline only, not a
measure of the Critic.

## Langfuse

Tracing (`observability/tracing.py`) is off unless `LANGFUSE_TRACING_ENABLED=true`
(keys in `.env`, see `.env.example`; `pip install langfuse`). Only ids, model name, status and
duration are sent, never CV or resume text. A tracing failure never fails the Critic.
Not verified against a live Langfuse project yet.

## Status

The graph runs the real Critic. The Match Score weights in `configs/critic.yaml` are provisional.
