# Shared APIs: core/, config.py, schemas/, tools/. Check here before writing any helper

## core/llm.py (the only Groq caller)
```python
structured_call(schema, system, user, *, models: list[str], temperature: float, reasoning_effort: str | None = None,
                fallback_on: "any" | "rate_limit" = "any", wrap_errors: bool = True, coerce: bool = True,
                user_role: "user" | "human" = "user", agent: str = "") -> schema
build_chat_model(model_id, temperature, reasoning_effort=None)   # init_chat_model("groq:<id>"), lazy import
require_groq_key()        # load_env(), raise LLMConfigurationError if GROQ_API_KEY is empty
supports_reasoning_effort(model_id) / is_rate_limited(error)
```
- Tries `models` in order. `fallback_on="rate_limit"`: next model only after a 429, other errors raised at once
- `wrap_errors=True`: all failed → `LLMUnavailableError("model: Type: msg; ...")`. False: re-raise the last error unchanged
- `coerce=True`: a dict answer → `schema.model_validate` (inside the try, so a bad answer counts as a model failure)
- `reasoning_effort` is sent only to `openai/gpt-oss*` models. Errors: `LLMError` > `LLMUnavailableError` > `LLMConfigurationError`

## core/ other + config.py
- `core.env.load_env()`: loads `ROOT/.env` once, never overrides existing vars (Docker env wins)
- `core.events.make_event(agent, message, **extra) -> dict`
- `core.prompts.read_prompt(prompts_dir: Path, name: str) -> str` (UTF-8, FileNotFoundError names the path)
- `config.ROOT`, `config.CONFIGS_DIR`, `config.load_yaml("x.yaml") -> dict` (raises if missing or not a mapping)

## schemas/ (all `StrictBase`: `extra="forbid"`)
- `profile.py`: `CandidateProfile(headline|None, summary|None, experiences, projects: list[Experience], education: list[Education],
  skills: list[Skill], certifications: list[str], parse_confidence: 0..1)` · `Experience(id, title, organization, start|None,
  end|None, bullets: list[Bullet])` · `Bullet(id, text)` · `Education(id, degree, institution, start, end)` ·
  `Skill(raw, esco_id|None, label|None, evidence_ids)`. Dates "YYYY-MM" or "YYYY"; end None = present
- `job.py`: `JobAnalysis(is_valid_job_post, title, seniority: intern|junior|mid|senior|lead, min_years|None,
  requirements: list[SkillRequirement], responsibilities)` · `SkillRequirement(raw, esco_id, label, importance: must|nice|implied)` ·
  `GapReport(matched, partial, missing: list[str], learning_plan: list[LearningItem(skill, suggestion)])`
- `resume.py`: `TailoredResume(version, summary: TailoredBullet, sections: list[TailoredSection(title, bullets)])` ·
  `TailoredBullet(text, source_ids)`: validator rejects empty `source_ids`
- `critique.py`: `Critique(match_score 0..100, score_breakdown: dict[str, float], claim_checks: list[ClaimCheck], feedback: list[str], passed)` ·
  `ClaimCheck(bullet_text, verdict: supported|partial|unsupported, reason)`. Not LLM-safe as is (dict field, ge/le): use an `llm_schemas` model
- `interview.py`: `InterviewTurn(question, kind: technical|behavioral|role, answer|None, follow_up|None, score: AnswerScore|None)` ·
  `AnswerScore(relevance, depth, structure, evidence: 1..5, feedback, better_answer_outline)`
- `routing.py`: `Question(kind: QuestionKind, text)` · `RoutingDecision(next_steps: list[NextStep], reason, instruction=None, question=None)`:
  validator: non-empty, no duplicates, question iff `ask_user`, `ask_user`/`end` alone. `NextStep` = the step names + `ask_user`, `end`

## tools/
- `document_parser`: `load_cv(path) -> str` (PDF, adds `--- Page N ---` lines), `load_job(path) -> str` (.txt)
- `cv_sections`: `detect_sections(text) -> list[Section(kind, heading, body, start_line, end_line)]`;
  kinds `header|summary|experience|projects|education|skills|certifications|other`; also `match_heading`, `MODELED_KINDS`
- `pii`: `split_contact_block(text) -> (clean_text, ContactBlock)`, `find_contact_tokens(text) -> list[str]`,
  `redact_pii(text, *, names=()) -> str` (for logs); `ContactBlock(name, emails, phones, address, links, removed_sensitive)`
  with `.to_dict/.from_dict/.save(path)` (0600 JSON)`/.load(path)`
- `docx_export`: `generate_resume_docx(resume, output_path, profile_meta=None, include_source_tags=False, font_name="Calibri") -> Path`
  (alias `export_to_docx`), `convert_docx_to_pdf(docx_path, output_dir=None, timeout_seconds=45) -> Path` (LibreOffice), `find_libreoffice_binary()`
- `interview/question_bank.search_question_bank(job, profile, limit=8) -> list[{"kind","question"}]` (deterministic)
- `interview/scoring`: `score_answer(relevance, depth, structure, evidence, feedback, better_answer_outline) -> AnswerScore`,
  `calculate_overall_score(score) -> float`
- `match_score.calculate_match_score(profile, job, gap, draft, fit_score=None, weights=None) -> (score 0..100, breakdown)`:
  dims `must|nice|semantic|seniority|format`, weights from `critic.yaml` (must sum to 1). `has_standard_heading(draft)`
- `observability/tracing.critic_trace(session_id, model)`: context manager, Langfuse only if `LANGFUSE_TRACING_ENABLED=true`; no CV text sent
- Profile-private but reusable: `agents/profile/textprep.clean_text`, `cleaning.normalize_date`, `metrics.evaluate_dir` (field F1)

## Not written yet: create in tools/, never inside an agent
- `tools/skill_normalizer.py:normalize_skills(raws) -> list[{esco_id, label}]` (Profile imports it optionally; same length as input)
- `graph/fit_check.compute_fit_score` is still a TEMPORARY exact-name match (the Critic's Match Score does not replace it)
