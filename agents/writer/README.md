# Resume Writer Agent (Agent 4, Member 4)

Writes a CV tailored to the job, using only facts from the candidate's profile, then
repairs only the bullets the Critic rejects.

## Inputs and output

- Reads: `state["profile"]`, `state["job"]`, `state["gap"]`, `state["round"]`, `state["critique"]`, `state["draft"]`
- Writes: `state["draft"]` (TailoredResume), `state["round"]` (+1), `state["events"]`
- Every bullet carries `source_ids` that must exist in the profile; `validate_writer_output()`
  raises if one is missing or invented.

## How it works

| Round | What happens |
|---|---|
| 0 (no draft yet) | One strict structured call writes the whole draft (`WriterResumeOut`). |
| After a critique | Delta-repair: only bullets marked `unsupported` / `partial` are sent back to the LLM; supported bullets stay locked. |

## Model

Settings in `configs/writer.yaml` (model `openai/gpt-oss-120b`, temperature 0.4,
reasoning effort medium). The model is built by the shared `core/llm.py:build_chat_model`.
Tests inject a fake model through `state["llm"]`.

## Files

- `agent.py`: `run(state) -> dict`, `ResumeWriterAgent`, `validate_writer_output()`
- `llm_schemas.py`: strict-safe LLM output models
- `prompts/`: `system.md`, `task.md` (Jinja2 templates, `mode` = `initial` or `repair`)
- `../../tools/docx_export.py`: export the draft to .docx / .pdf

## How to test

```
python -m pytest tests/test_writer.py -v     # no network, the LLM is a MagicMock
```
