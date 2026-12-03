# Resume Writer Agent (Agent 4, Member 4)

Writes a CV tailored to the job, using only facts from the candidate's profile, then
repairs only the bullets the Critic rejects.

## Inputs and output

- Reads: `state["profile"]`, `state["job"]`, `state["gap"]`, `state["draft"]`, `state["last_critique"]`
- Writes: `state["draft"]` (TailoredResume), `state["events"]`. `round` belongs to the Supervisor, which adds 1
  on every trip here, clears `critique`, and keeps the rejected review in `last_critique`
- Every bullet carries `source_ids` that must exist in the profile; `validate_writer_output()`
  raises if one is missing or invented.

## Draft shape: the LLM writes bullets, code writes headers

`TailoredResume` (`schemas/resume.py`) groups bullets under their entry:
`experience: [TailoredRole(source_id, title, organization, date_range, bullets)]`,
`projects: [TailoredProject(..., tech_stack, links, bullets)]`, plus `headline`, `education`,
`technical_skills` (grouped by CV category) and `certifications` (with dates).

- The LLM answers `WriterResumeOut(summary, experience, projects)`, where each entry is only
  `WriterEntryOut(entry_id, bullets)`. It never writes a title, company, date, tech stack or link.
- `assemble_resume()` copies all of those from the profile (zero fabrication). Every work role is kept,
  in CV order; a role the LLM skipped keeps its own original bullets. Projects follow the LLM's choice
  and order. An unknown `entry_id` raises `ValueError`, which goes through the retry below.
- `clean_bullet_text()` removes a leading "Accomplished <role>, " and fixes the capital letter, as a
  safety net for the prompt rule (impact-first bullets, never starting with "Accomplished").
- Draft bullet ids (`summary`, `role_0_b_1`, `project_1_b_0`) come only from `TailoredResume.bullet_items()`;
  the Critic and the repair step use the same ids.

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
| 0 (no draft yet) | One strict structured call writes every bullet (`WriterResumeOut`); `assemble_resume()` builds the draft. |
| After a rejection (`last_critique`) | Delta-repair: only bullets marked `unsupported` / `partial` are sent back by draft id; `replace_bullets()` swaps them in, the rest stay locked. |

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
- `../../tools/docx_export.py`: export the draft to an executive, ATS-friendly .docx (Arial, one column,
  dates at a right tab stop) and .pdf; `scripts/run_session.py` adds the local contact header

## How to test

```
python -m pytest tests/test_writer.py -v       # no network, structured_call is stubbed
python -m pytest tests/test_real_graph.py -v    # full sessions with the real writer in the graph
```
