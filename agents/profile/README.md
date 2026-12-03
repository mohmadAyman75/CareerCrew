# Agent 2: Profile (owner: Member 2)

Reads the CV text and returns the candidate as structured data (`schemas/profile.py`). Every bullet gets an
id (`exp1_b2`), and every skill is linked to the bullets that prove it. The agent never invents anything.

| | |
|---|---|
| Reads from the state | `cv_text` (and `session_id` for the logs) |
| Writes to the state | `profile`, `events` (nothing else, as `graph/state.py` requires) |
| Settings | `configs/profile.yaml` (chunk size, thresholds, confidence weights); model in `configs/settings.yaml` |
| Model | `openai/gpt-oss-20b`, fallback `openai/gpt-oss-120b` on a 429 (spec section 6) |

## Plug it in
Always on: the graph loads the real agent (`graph/registry.py`). Needs `GROQ_API_KEY` in `.env`.

## How it works
```
cv_text -> clean text (page markers, hidden characters, bullets)
        -> remove contact data if any is left (name, email, phone, address, links, birth date...)
        -> detect_sections -> plan_chunks (about 5,000 characters each, so every call stays under 6,000 tokens)
        -> ONE strict structured call per chunk                   (llm_client.py, prompts/)
        -> grounding: drop every bullet / title / skill that is not in the CV text      (grounding.py)
        -> coverage >= 90% of the CV words? if not: ONE retry of that chunk, naming the missed lines
        -> merge, normalize skills, ids, skill -> evidence, parse_confidence             (builder.py)
```

## Bug or a problem with the CV? (same rule as `agents/supervisor/checks.py`)
| Situation | What happens |
|---|---|
| `cv_text` missing from the state, no `GROQ_API_KEY` | **raises** (our bug / our setup) |
| every LLM call failed | **raises** `ProfileExtractionError` (the message has error names, never CV text) |
| some LLM calls failed | profile from the rest, lower `parse_confidence`, warning `chunks_failed:1/3` |
| no readable sections in the CV | returns an empty profile, `parse_confidence` 0 -> the Supervisor asks the user |
| the model invented a bullet / skill / title | removed by grounding (`events[0]["data"]["dropped"]`) |
| no skill normalizer yet (Member 3) | skills stay unmapped (`esco_id` None), warning `skill_normalizer_not_available` |

## The event
`{"agent": "profile", "message": "...", "status": "finished" | "failed", "data": {...}}`.
`data` has `parse_confidence`, `coverage`, `missing_sections` (`experience`, `education`, `skills`), `warnings`,
`dropped`, `retries`, `chunks`, `tokens_estimate`, `duration_ms`. The Supervisor's "unclear CV" question can use
`missing_sections` to tell the user what was not found.

## Files
`agent.py` run() | `llm_client.py` the only Groq call | `llm_schemas.py` what the model fills (strict schema) |
`chunking.py` | `grounding.py` coverage, grounding, evidence, confidence | `builder.py` ids and merge |
`cleaning.py` dates and skill lists | `textprep.py` | `tools.py` | `settings.py` | `metrics.py` field-level F1 |
`prompts/system.md`, `prompts/task.md`. Shared helpers it added: `tools/pii.py`, `tools/cv_sections.py`.

## Run and test
```bash
python -m pytest tests/profile                              # no key, no network
python -m scripts.run_profile --parse-only --show-text      # what would be sent to the LLM
python -m scripts.run_profile --fake                        # whole agent, canned model answer
python -m scripts.run_profile --cv data/private/my_cv.pdf --json scratch/profile.json   # REAL (needs a key)
```

## Things the team should know (found while integrating)
1. **Nobody removes the contact block yet.** `graph/state.py` says `cv_text` has it removed, but `load_cv()`
   returns the raw text (name, email and phone included). The Profile agent strips it before the LLM, but the
   contact data is then lost. For the DOCX export, the API should call `agents.profile.tools.strip_contact(raw)`
   at upload, put the first result in `cv_text` and keep the `ContactBlock` (`.save(path)` writes it as 0600 JSON).
2. **`Education` has no detail lines** (GPA, coursework). The agent reads them but cannot keep them.
3. **`tests/fixtures/profile.json`**: proj2's organization is "Personal project", which is not written in
   `synthetic_cv_01.pdf`, so a grounded agent leaves it empty. `tests/profile/test_profile_integration.py` documents it.
4. `fit_check` uses `label or raw` for skills, so unmapped skills (label None) still match by their raw text.
5. `load_cv()` adds `--- Page N ---` lines; the agent removes them.
