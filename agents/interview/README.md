# Interview Coach Agent (Agent 6, Member 6)

Runs a job-specific mock interview. Plans 6 to 8 questions, asks one at a time,
asks at most one follow-up per vague answer, scores each answer from 1 to 5,
and suggests a better answer outline grounded in the candidate's real experience.

## Inputs and output

- Reads: `state["job"]` (JobAnalysis), `state["profile"]` (CandidateProfile)
- Writes: `state["interview"]` (list of InterviewTurn), `state["events"]`, and `state["stopped"]` if the user quits
- Only compact JSON from the job and profile is sent to the LLM, never the CV text.

## How it works (one step per call)

The Supervisor calls this agent again and again while the interview is not finished.
Each call does one thing and has at most one pause (`interrupt`), so no LLM call is repeated.

| Call | What happens |
|---|---|
| 1st | Plan the questions (LLM, falls back to `tools/interview/question_bank.py`). Return them unanswered. |
| Next | Ask the first unscored question, score the answer. If it is vague, save a follow-up and return. |
| After a follow-up | Ask the follow-up, join both answers, score once. |

The interview is done when every turn has a score (the Supervisor checks this).

## Contract with the UI

The graph pauses with these payloads:

```
{"kind": "interview_answer",    "text": "<question>",  "index": 1, "total": 7}
{"kind": "interview_follow_up", "text": "<follow-up>", "index": 1, "total": 7}
```

Resume with `{"answer": "<text>"}` (must not be empty) or `{"stop": true}` to quit.

## Models

| Role | Model | Fallback |
|---|---|---|
| planner (questions, follow-ups) | openai/gpt-oss-20b | openai/gpt-oss-120b |
| scorer | openai/gpt-oss-120b | qwen/qwen3.8-27b |

If the LLM is unavailable: planning uses the fixed question bank, and scoring returns
neutral 3/5 scores with a feedback line that says automatic scoring was unavailable.

## Files

- `agent.py`: `run(state) -> dict`
- `llm_client.py`: `structured_call(role, schema, system, user)`, a thin adapter over `core/llm.py`; model settings in `configs/settings.yaml` → `models.interview`
- `llm_schemas.py`: strict-safe LLM output models
- `prompts/`: `system.md`, `question_planner.md`, `answer_evaluator.md`
- `demo_session.py`: runs the real agent inside the graph
- `../../tools/interview/`: `question_bank.py`, `scoring.py`

## How to test

```
python -m pytest tests/test_interview_agent.py -v     # no network, LLM and interrupt are stubbed
python -m agents.interview.demo_session --interactive # real Groq, needs GROQ_API_KEY in .env
```

## Rules

- Never invent experience. Grounding rules are in `prompts/system.md`.
- Scores are clamped to 1 to 5 in code.
- Keep `question_bank.py` deterministic.