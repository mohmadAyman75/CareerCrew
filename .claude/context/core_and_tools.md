# Shared APIs: core/, config.py, schemas/, tools/. Check here before writing any helper

## core/llm.py (the only Groq caller)
```python
structured_call(schema, system, user, *, models: list[str], temperature: float, reasoning_effort: str | None = None,
                max_tokens: int | None = None, fallback_on: "any" | "transient" = "any", wrap_errors: bool = True,
                coerce: bool = True, user_role: "user" | "human" = "user", agent: str = "") -> schema
build_chat_model(model_id, temperature, reasoning_effort=None, max_tokens=None)   # init_chat_model("groq:<id>"), lazy
require_groq_key()        # load_env(), raise LLMConfigurationError if GROQ_API_KEY is empty
supports_reasoning_effort(model_id) / is_rate_limited(error) / is_bad_output(error) / is_transient(error)
```
- Tries `models` in order. `fallback_on="transient"`: next model only after a 429 or a 400 `json_validate_failed` (bad/cut-off
  JSON), other errors raised at once. `max_tokens` caps output INCLUDING reasoning; logs prompt/output/reasoning tokens (INFO)
- `wrap_errors=True`: all failed → `LLMUnavailableError("model: Type: msg; ...")`. False: re-raise the last error unchanged
- `coerce=True`: dict answer → `schema.model_validate` (a bad answer = model failure). `reasoning_effort` only to `gpt-oss*`. Errors: `LLMError` > `LLMUnavailableError` > `LLMConfigurationError`

## core/ other + config.py
- `core.env.load_env()`: loads `ROOT/.env` once, never overrides existing vars (Docker env wins)
- `core.events.make_event(agent, message, **extra) -> dict` · `core.prompts.read_prompt(prompts_dir, name) -> str` (UTF-8)
- `config.ROOT`, `config.CONFIGS_DIR`, `config.load_yaml("x.yaml") -> dict` (raises if missing or not a mapping)
- Control panel `configs/settings.yaml`: `load_settings("run"|"api"|"session"|"models")`, `model_settings(agent) -> {primary, fallback,
  reasoning_effort, temperature}` (interview: `{planner, scorer}`), `model_ids(cfg) -> [primary, fallback?]`. A value lives in one file only

## schemas/ (all `StrictBase`: `extra="forbid"`)
- `profile.py`: `CandidateProfile(headline|None, summary|None, experiences, projects: list[Experience], education: list[Education],
  skills: list[Skill], certifications: list[Certification(name, issuer|None, date|None)], parse_confidence: 0..1)` (a plain
  string cert still loads) · `Experience(id, title, organization, start|None, end|None, bullets: list[Bullet(id, text)],
  tech_stack=[], links=[])` · `Education(id, degree, institution, start, end)` · `Skill(raw, esco_id|None, label|None,
  evidence_ids, category=None)`. Dates "YYYY-MM" or "YYYY"; end None = present
- `job.py`: `JobAnalysis(is_valid_job_post, title, seniority: intern|junior|mid|senior|lead, min_years|None,
  requirements: list[SkillRequirement], responsibilities)` · `SkillRequirement(raw, esco_id, label, importance: must|nice|implied)` ·
  `GapReport(matched, partial, missing: list[str], learning_plan: list[LearningItem(skill, suggestion)])`
- `resume.py`: `TailoredResume(version, headline|None, summary: TailoredBullet, experience: list[TailoredRole(source_id, title,
  organization, date_range|None, bullets)], projects: list[TailoredProject(+ tech_stack, links; organization|None)], education=[],
  technical_skills: list[SkillGroup(category|None, skills)]=[], certifications=[])`. `TailoredBullet(text, source_ids)`: empty ids
  rejected. Draft bullet ids come only from `.bullet_items()` (`summary`, `role_0_b_1`, `project_2_b_0`); `.replace_bullets({id: b})`
- `critique.py`: `Critique(match_score 0..100, score_breakdown: dict[str, float], claim_checks: list[ClaimCheck], feedback: list[str], passed)` ·
  `ClaimCheck(bullet_text, verdict: supported|partial|unsupported, reason)`. Not LLM-safe as is (dict field, ge/le): use an `llm_schemas` model
- `interview.py`: `InterviewTurn(question, kind: technical|behavioral|role, answer|None, follow_up|None, score: AnswerScore|None)` ·
  `AnswerScore(relevance, depth, structure, evidence: 1..5, feedback, better_answer_outline)`
- `routing.py`: `Question(kind: QuestionKind, text)` · `RoutingDecision(next_steps: list[NextStep], reason, instruction=None, question=None)`:
  validator: non-empty, no duplicates, question iff `ask_user`, `ask_user`/`end` alone. `NextStep` = the step names + `ask_user`, `end`

## tools/
- `document_parser`: `load_cv(path)` (.pdf adds `--- Page N ---` lines; .docx paragraphs + table cells; .txt), `load_job(path)` (.txt). `cv_sections`: `detect_sections(text)
  -> list[Section(kind, heading, body, start_line, end_line)]`, kinds `header|summary|experience|projects|education|skills|certifications|other`
- `pii`: `split_contact_block(text) -> (clean_text, ContactBlock)` (name also found as "Name Title"/"Name, Title"), `remove_name(text, name)`, `find_contact_tokens(text)`, `redact_pii(text, *, names=())` (logs);
  `ContactBlock(name, emails, phones, address, links, removed_sensitive)`, `.to_dict/.from_dict/.save(path)` (0600 JSON)`/.load(path)`
- `docx_export`: `generate_resume_docx(resume, output_path, profile_meta=None, include_source_tags=False, font_name="Arial") -> Path`
  (alias `export_to_docx`; `contact_meta(ContactBlock)` → its `profile_meta`; template constants + section order in the module docstring), `convert_docx_to_pdf(docx_path, output_dir=None,
  timeout_seconds=45) -> Path` (LibreOffice). `dates`: `format_date("2025-08") -> "Aug 2025"`, `format_date_range(s, e) -> "… – Present"`
- `interview/question_bank.search_question_bank(job, profile, limit=8) -> [{"kind","question"}]` · `interview/scoring`:
  `score_answer(relevance, depth, structure, evidence, feedback, better_answer_outline) -> AnswerScore`, `calculate_overall_score(score)`
- `match_score.calculate_match_score(profile, job, gap, draft, fit_score=None, weights=None) -> (0..100, breakdown)`: dims `must|nice|
  semantic|seniority|format`, weights `critic.yaml`. Shared with fit_check: `skill_groups(job)`, `skill_coverage(reqs, gap, partial_credit)`
- `skill_normalizer` (no LLM; vocabulary `configs/skills.yaml`: aliases, families, exact_only, filler, partial_credit):
  `normalize_text`, `canonical`, `skill_terms`, `expand`, `candidate_terms(skills) -> {term: cv skill}`, `requirement_options`,
  `match_requirements(skills, reqs) -> [SkillMatch(requirement, importance, status, matched_by, via)]`. No ESCO `normalize_skills` hook yet
- `observability/tracing.critic_trace(session_id, model)`: Langfuse only if `LANGFUSE_TRACING_ENABLED=true`; no CV text sent.
  Profile-private but reusable: `agents/profile/textprep.clean_text`, `cleaning.normalize_date`, `metrics.evaluate_dir` (field F1)
