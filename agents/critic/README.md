# Critic Agent

The Critic Agent is Member 5's final resume-quality gate. It reads the Writer's
draft, the Profile ground truth, the job analysis, the gap report, and the fit
score, then returns a `Critique` through the existing LangGraph registry.

## Responsibilities

- Calculate a deterministic Match Score.
- Verify every summary and section bullet against Profile source IDs.
- Classify evidence as `supported`, `partial`, or `unsupported`.
- Detect unsupported numbers, invalid source IDs, and invented factual claims.
- Check common resume formatting and writing-quality issues.
- Produce numbered, Writer-readable feedback.
- Pass only when there are no unsupported claims and the Match Score is at least 75.

## Inputs and outputs

Reads:

```text
draft, profile, job, gap, fit_score, round
```

Returns only:

```text
critique, events
```

The real implementation is loaded by `graph/registry.py` when
`configs/agents.yaml` contains `critic: real`.

## Match Score methodology

The engine is [tools/match_score.py](../../tools/match_score.py). The dimensions
are must-have skills, nice-to-have skills, semantic relevance, seniority, and
formatting.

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

The agent first rejects claims with missing or hallucinated `source_ids` and
numbers absent from the cited source text. It then sends the profile, job,
gap, and exact resume claims to a strict structured Groq call.

The LLM result is merged with deterministic checks. Deterministic evidence
failures cannot be converted back to supported by the LLM.

## Running

Unit tests:

```powershell
python -m pytest tests/test_critic.py tests/test_registry.py -q
```

Offline 40-case evaluation:

```powershell
python scripts/run_eval.py --mode offline
```

Real 120B baseline:

```powershell
$env:GROQ_API_KEY="..."
python scripts/run_eval.py --mode baseline
```

Real Critic evaluation:

```powershell
$env:GROQ_API_KEY="..."
python scripts/run_eval.py --mode critic
```

No API key is required for ordinary unit tests.

## Langfuse

Tracing is disabled by default. To enable optional tracing:

```text
LANGFUSE_TRACING_ENABLED=true
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
```

Install the Langfuse SDK only when tracing is needed:

```powershell
python -m pip install langfuse
```

Tracing never sends raw CV or resume text. Observability failures do not fail
the Critic run.

## Integration blockers

These issues require confirmation or minimal changes from Members 1 and 4:

1. The Supervisor clears `critique` before sending a rejected draft back to the Writer.
2. [agents/writer/agent.py](../writer/agent.py) and Supervisor routing both affect
   round progression, so the exact round ownership should be standardized.
3. `ClaimCheck` has no dedicated bullet ID. The Critic uses exact `bullet_text`,
   which is the compatibility mechanism used by the existing Writer.

The shared configuration remains `critic: fake` until the team approves
activation:

```yaml
critic: real
```
