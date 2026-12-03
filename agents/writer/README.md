# Resume Writer Agent (Agent 4, Member 4)

Writes a CV tailored to the job, using only facts from the candidate's profile, then
repairs only the bullets the Critic rejects.

## Inputs and output

- Reads: `state["profile"]`, `state["job"]`, `state["gap"]`, `state["draft"]`, `state["last_critique"]`
- Writes: `state["draft"]` (TailoredResume), `state["events"]`. `round` belongs to the Supervisor, which adds 1
  on every trip here, clears `critique`, and keeps the rejected review in `last_critique`
- Every bullet carries `source_ids` that must exist in the profile; `validate_writer_output()`
  raises if one is missing or invented.

## When the LLM invents a source_id

1. Ask again `validation_retries` times (`configs/writer.yaml`, default 1), adding a correction that names the bad ids
   and lists the valid ones.
2. Still bad on a repair trip: keep the previous draft (it already passed). Event `status: "failed"`, `fallback: "kept_previous"`.
3. Still bad on the first draft: `drop_ungrounded()` removes the bad ids and every bullet left without one
   (`fallback: "dropped_ungrounded"`). If the summary or every bullet is lost, raise `WriterOutputError`.

LLM errors (network, 429, missing key) are not retried here; they propagate.

## How it works

| Round | What happens |
|---|---|
| 0 (no draft yet) | One strict structured call writes the whole draft (`WriterResumeOut`). |
| After a rejection (`last_critique`) | Delta-repair: only bullets marked `unsupported` / `partial` are sent back to the LLM; supported bullets stay locked. |

## Model

Model in `configs/settings.yaml` → `models.writer` (`openai/gpt-oss-120b`, temperature 0.4, reasoning
effort low, fallback `openai/gpt-oss-20b` after a 429 or a cut-off JSON answer). The first draft gets a compact
profile and job (ids + facts only), which cut the prompt from ~4,300 to ~2,800 tokens. Every call goes `llm_client.py` → `core/llm.py:structured_call`.
Tests patch `agents.writer.agent.structured_call`.

## Files

- `agent.py`: `run(state) -> dict`, `ResumeWriterAgent`, `validate_writer_output()`
- `llm_client.py`: `structured_call(schema, system, user)`, the only LLM access
- `llm_schemas.py`: strict-safe LLM output models
- `prompts/`: `system.md`, `task.md` (Jinja2 templates, `mode` = `initial` or `repair`)
- `../../tools/docx_export.py`: export the draft to .docx / .pdf

## How to test

```
python -m pytest tests/test_writer.py -v       # no network, structured_call is stubbed
python -m pytest tests/test_real_graph.py -v    # full sessions with the real writer in the graph
```
