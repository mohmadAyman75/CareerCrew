"""Resume Writer Agent implementation for the CareerCrew multi-agent platform.

The LLM writes only bullet text and picks which projects to show (WriterResumeOut).
assemble_resume() builds the TailoredResume by code: every role of the profile in CV order,
the chosen projects in the LLM's order, and every header fact (title, organization, dates,
tech stack, links), education, skill groups and certifications copied from the profile.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from agents.writer.llm_client import structured_call
from agents.writer.llm_schemas import DeltaRepairOutput, WriterEntryOut, WriterResumeOut
from config import load_yaml
from core.events import make_event as event
from graph.state import GraphState
from schemas.critique import NOT_VERIFIED_PREFIX
from schemas.profile import Certification, Education
from schemas.resume import SkillGroup, TailoredBullet, TailoredProject, TailoredResume, TailoredRole
from tools.dates import format_date_range

AGENT_NAME = "writer"
# Extra LLM attempts after a draft fails validate_writer_output (configs/writer.yaml)
MAX_VALIDATION_RETRIES: int = load_yaml("writer.yaml")["validation_retries"]


class WriterOutputError(RuntimeError):
    """The LLM gave no grounded first draft, even after the retries (not the user's fault)."""


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_jinja_env = Environment(
    loader=FileSystemLoader(str(PROMPTS_DIR)),
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _to_dict(obj: Any) -> dict[str, Any]:
    """Convert a Pydantic model or mapping into a plain dict."""
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return {}


def _dates(item: dict[str, Any]) -> str | None:
    start, end = item.get("start"), item.get("end")
    if not start and not end:
        return None
    return f"{start or '?'} - {end or 'present'}"


def _without_empty(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if value not in (None, "", [], {})}


def compact_profile(profile: Any) -> dict[str, Any]:
    """Only what the writer needs, with the ids it must cite. Drops esco_id, evidence_ids,
    parse_confidence and empty fields (the full dump cost ~2x the tokens)."""
    data = _to_dict(profile)

    def entry(item: dict[str, Any]) -> dict[str, Any]:
        return _without_empty({
            "id": item.get("id"),
            "title": item.get("title"),
            "organization": item.get("organization"),
            "dates": _dates(item),
            "tech_stack": item.get("tech_stack") or [],
            "bullets": [{"id": b["id"], "text": b["text"]} for b in item.get("bullets") or []],
        })

    return _without_empty({
        "headline": data.get("headline"),
        "summary": data.get("summary"),
        "experiences": [entry(e) for e in data.get("experiences") or []],
        "projects": [entry(p) for p in data.get("projects") or []],
        "education": [
            _without_empty({"id": e.get("id"), "degree": e.get("degree"),
                            "institution": e.get("institution"), "dates": _dates(e)})
            for e in data.get("education") or []
        ],
        "skills": [s.get("label") or s.get("raw") for s in data.get("skills") or []],
        "certifications": [c.get("name") if isinstance(c, dict) else c for c in data.get("certifications") or []],
    })


def compact_job(job: Any) -> dict[str, Any]:
    """Title and skill names split by importance (what task.md shows), nothing else."""
    data = _to_dict(job)
    requirements = data.get("requirements") or []

    def names(importance: str) -> list[str]:
        return [r.get("label") or r.get("raw") for r in requirements if r.get("importance") == importance]

    return {"title": data.get("title"), "required_skills": names("must"), "preferred_skills": names("nice")}


def extract_profile_facts(profile: Any) -> dict[str, str]:
    """Recursively harvest all raw factual bullet IDs and their text from the profile."""
    facts: dict[str, str] = {}
    data = _to_dict(profile)

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if "id" in node and isinstance(node["id"], str):
                text_val = (
                    node.get("text")
                    or node.get("content")
                    or node.get("bullet")
                    or node.get("summary")
                    or node.get("title")
                    or node.get("degree")
                    or ""
                )
                facts[node["id"]] = str(text_val).strip()
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(data)
    return facts


def validate_writer_output(draft: TailoredResume, profile: Any) -> None:
    """Hard deterministic verification of Zero-Fabrication invariants.

    - Assert len(bullet.source_ids) > 0 for every bullet in every section and summary.
    - Collect all existing bullet IDs from profile (experiences, projects, education, etc.).
    - Assert every string in bullet.source_ids exists in the collected set of valid IDs.
    - Raise a descriptive ValueError if any ID is hallucinated or missing.
    """
    profile_facts = extract_profile_facts(profile)
    valid_ids: set[str] = set(profile_facts.keys())

    if not draft.summary:
        msg = "Deterministic Verification Failed: Resume draft is missing an executive summary."
        raise ValueError(msg)
    if not draft.summary.source_ids or len(draft.summary.source_ids) == 0:
        msg = (
            f"Deterministic Verification Failed: Executive summary bullet has empty source_ids: "
            f"'{draft.summary.text}'"
        )
        raise ValueError(msg)
    for src_id in draft.summary.source_ids:
        if valid_ids and src_id not in valid_ids:
            msg = (
                f"Deterministic Verification Failed: Summary references hallucinated source_id "
                f"'{src_id}' not found in candidate profile."
            )
            raise ValueError(msg)

    for bullet_id, bullet in draft.bullet_items()[1:]:
        if not bullet.source_ids:
            msg = (
                f"Deterministic Verification Failed: bullet {bullet_id} has empty source_ids: "
                f"'{bullet.text}'"
            )
            raise ValueError(msg)
        for src_id in bullet.source_ids:
            if valid_ids and src_id not in valid_ids:
                msg = (
                    f"Deterministic Verification Failed: bullet {bullet_id} references "
                    f"hallucinated source_id '{src_id}' not found in candidate profile."
                )
                raise ValueError(msg)


# Backwards compatibility alias
validate_draft = validate_writer_output


def _all_bullets(draft: TailoredResume) -> list[TailoredBullet]:
    return [bullet for _, bullet in draft.bullet_items()]


def find_invalid_source_ids(draft: TailoredResume, profile: Any) -> list[str]:
    """The source_ids in the draft that are not ids of the profile (sorted, no duplicates).

    Same rule as validate_writer_output: a profile without any id cannot be checked -> [].
    """
    valid_ids = set(extract_profile_facts(profile))
    if not valid_ids:
        return []
    return sorted({
        src_id for b in _all_bullets(draft) for src_id in b.source_ids if src_id not in valid_ids
    })


def build_correction(problem: str, invalid_ids: list[str], profile: Any) -> str:
    """The note added to the prompt when the writer asks the LLM again (compact: ids only)."""
    valid_ids = sorted(extract_profile_facts(profile))
    lines = [f"The fact check rejected your answer: {problem.splitlines()[0][:300]}"]
    if invalid_ids:
        lines.append(f"These source_ids do NOT exist in the profile: {', '.join(invalid_ids)}.")
    lines.append(
        "Every bullet (and the summary) needs at least one source_id, and you may use ONLY "
        f"these ids from the profile: {', '.join(valid_ids)}. Never invent an id."
    )
    return "\n".join(lines)


def drop_ungrounded(
    draft: TailoredResume, profile: Any
) -> tuple[TailoredResume | None, int]:
    """Last-resort cleanup of a first draft: remove the invalid ids and drop each bullet left
    without an id. Never invents: a role left with no bullet gets its ORIGINAL profile bullets
    back (verbatim, citing themselves); an empty project is dropped.

    Returns (draft, dropped_bullets), or (None, dropped_bullets) when the summary has no valid
    id left or no role and no project is left.
    """
    valid_ids = set(extract_profile_facts(profile))
    entries = _profile_entries(profile)

    def keep(bullet: TailoredBullet) -> TailoredBullet | None:
        ids = [src_id for src_id in bullet.source_ids if src_id in valid_ids]
        return TailoredBullet(text=bullet.text, source_ids=ids) if ids else None

    dropped = 0

    def kept_bullets(bullets: list[TailoredBullet]) -> list[TailoredBullet]:
        nonlocal dropped
        result = [b for b in map(keep, bullets) if b is not None]
        dropped += len(bullets) - len(result)
        return result

    roles = []
    for role in draft.experience:
        bullets = kept_bullets(role.bullets) or _original_bullets(entries.get(role.source_id, {}))
        roles.append(role.model_copy(update={"bullets": bullets}))
    projects = []
    for project in draft.projects:
        bullets = kept_bullets(project.bullets)
        if bullets:
            projects.append(project.model_copy(update={"bullets": bullets}))

    summary = keep(draft.summary)
    if summary is None or not (roles or projects):
        return None, dropped
    return draft.model_copy(update={"summary": summary, "experience": roles, "projects": projects}), dropped


# ---------------- Building the draft from the LLM's bullets ----------------

_ACCOMPLISHED_RE = re.compile(r"^\s*accomplished\s+[^,.;:]{0,120},\s*", re.IGNORECASE)


def clean_bullet_text(text: str) -> str:
    """Tidy one LLM bullet: collapse whitespace and drop a template lead-in such as
    "Accomplished AI Technical Instructor, " (the X-Y-Z template words, not content)."""
    text = " ".join(text.split())
    stripped = _ACCOMPLISHED_RE.sub("", text)
    if stripped and stripped != text:
        return stripped[0].upper() + stripped[1:]
    return text


def _profile_entries(profile: Any) -> dict[str, dict[str, Any]]:
    """Profile experience and project entries by id ("exp1", "proj2")."""
    data = _to_dict(profile)
    return {e["id"]: e for e in [*(data.get("experiences") or []), *(data.get("projects") or [])] if e.get("id")}


def _original_bullets(entry: dict[str, Any]) -> list[TailoredBullet]:
    """An entry's own CV bullets, verbatim, each citing itself."""
    return [TailoredBullet(text=b["text"], source_ids=[b["id"]]) for b in entry.get("bullets") or []]


def _tailored_bullets(entry: WriterEntryOut) -> list[TailoredBullet]:
    """The LLM's bullets for one entry (empty text skipped). Empty source_ids raise ValueError."""
    return [
        TailoredBullet(text=clean_bullet_text(b.text), source_ids=list(b.source_ids))
        for b in entry.bullets if b.text.strip()
    ]


def _skill_groups(data: dict[str, Any]) -> list[SkillGroup]:
    """The profile's skills grouped by their CV category, in CV order."""
    groups: dict[str | None, list[str]] = {}
    for skill in data.get("skills") or []:
        groups.setdefault(skill.get("category"), []).append(skill.get("raw") or skill.get("label"))
    return [SkillGroup(category=category, skills=names) for category, names in groups.items() if names]


def _certifications(data: dict[str, Any]) -> list[Certification]:
    return [
        Certification(name=c, issuer=None, date=None) if isinstance(c, str) else Certification(**c)
        for c in data.get("certifications") or []
    ]


def assemble_resume(out: WriterResumeOut, profile: Any, version: int = 1) -> TailoredResume:
    """Build the TailoredResume: the LLM's bullets under headers copied from the profile.

    Every profile role is kept, in CV order (a role the LLM skipped keeps its original bullets).
    Projects follow the LLM's order and choice. An entry_id that is not in the profile raises
    ValueError, so run() asks the LLM again with a correction.
    """
    data = _to_dict(profile)
    roles = data.get("experiences") or []
    projects = {p["id"]: p for p in data.get("projects") or []}
    role_ids = [r["id"] for r in roles]

    unknown = [e.entry_id for e in out.experience if e.entry_id not in role_ids]
    unknown += [p.entry_id for p in out.projects if p.entry_id not in projects]
    if unknown:
        raise ValueError(
            f"Unknown entry_id(s): {', '.join(unknown)}. experience uses only the role ids "
            f"({', '.join(role_ids) or 'none'}), projects only the project ids "
            f"({', '.join(projects) or 'none'})."
        )

    written: dict[str, list[TailoredBullet]] = {}
    for entry in out.experience:
        written.setdefault(entry.entry_id, []).extend(_tailored_bullets(entry))
    experience = [
        TailoredRole(
            source_id=role["id"], title=role.get("title") or "", organization=role.get("organization") or "",
            date_range=format_date_range(role.get("start"), role.get("end")),
            bullets=written.get(role["id"]) or _original_bullets(role),
        )
        for role in roles
    ]

    chosen: list[TailoredProject] = []
    for entry in out.projects:
        if any(p.source_id == entry.entry_id for p in chosen):
            continue
        bullets = _tailored_bullets(entry)
        if not bullets:
            continue
        project = projects[entry.entry_id]
        chosen.append(TailoredProject(
            source_id=project["id"], title=project.get("title") or "",
            organization=project.get("organization") or None,
            date_range=format_date_range(project.get("start"), project.get("end")),
            tech_stack=list(project.get("tech_stack") or []), links=list(project.get("links") or []),
            bullets=bullets,
        ))

    return TailoredResume(
        version=version,
        headline=data.get("headline"),
        summary=TailoredBullet(text=clean_bullet_text(out.summary.text), source_ids=list(out.summary.source_ids)),
        experience=experience,
        projects=chosen,
        education=[Education(**e) for e in data.get("education") or []],
        technical_skills=_skill_groups(data),
        certifications=_certifications(data),
    )


class ResumeWriterAgent:
    """Orchestrates initial draft generation and surgical delta-repair loops.

    Every LLM call goes through this module's `structured_call` (agents/writer/llm_client.py),
    so tests patch `agents.writer.agent.structured_call`.
    """

    def __init__(self) -> None:
        self.system_template = _jinja_env.get_template("system.md")
        self.task_template = _jinja_env.get_template("task.md")

    def _to_resume_model(self, draft_data: TailoredResume | dict[str, Any]) -> TailoredResume:
        if isinstance(draft_data, TailoredResume):
            return draft_data
        return TailoredResume.model_validate(draft_data)

    def generate_initial_draft(
        self,
        profile: Any,
        job: Any,
        gap: Any,
        correction: str | None = None,
    ) -> TailoredResume:
        """Generate the initial tailored resume draft (Round 0).

        correction  the fact-check note for a retry (see build_correction), else None
        """
        system_content = self.system_template.render()

        gap_dict = _to_dict(gap)

        # Compact JSON of only the needed fields: stays within the 6,000-token budget
        profile_json = json.dumps(compact_profile(profile), separators=(",", ":"), ensure_ascii=False)
        task_content = self.task_template.render(
            mode="initial",
            job=compact_job(job),
            gap={"matched": gap_dict.get("matched", []), "missing": gap_dict.get("missing", [])},
            profile_json=profile_json,
            correction=correction,
        )

        # Prompt Caching: Static system instructions first, dynamic data last
        result = structured_call(WriterResumeOut, system_content, task_content)
        if isinstance(result, dict):
            result = WriterResumeOut.model_validate(result)
        return assemble_resume(result, profile, version=1)

    def _index_draft_bullets(self, draft: TailoredResume) -> dict[str, TailoredBullet]:
        """Draft bullet id ("summary", "role_0_b_1", "project_1_b_0") -> bullet."""
        return dict(draft.bullet_items())

    def delta_repair(
        self,
        draft: TailoredResume,
        profile: Any,
        critique: Any,
        correction: str | None = None,
    ) -> TailoredResume:
        """Delta-Repair Algorithm (`correction`: the fact-check note for a retry, else None):
        1. Inspect critique. If passed, bypass regeneration and return unchanged.
        2. Inspect critique.claim_checks. Identify bullets flagged as unsupported or partial.
        3. Keep all supported bullets locked.
        4. Send prompt with ONLY flagged bullets, their source facts, and Critic feedback.
        5. Surgically re-integrate repaired bullets into exact section indices without
           disturbing supported bullets.
        """
        is_passed = getattr(critique, "passed", None)
        if is_passed is None and isinstance(critique, dict):
            is_passed = critique.get("passed", False)

        if is_passed is True:
            return draft

        profile_facts = extract_profile_facts(profile)
        bullet_map = self._index_draft_bullets(draft)

        claim_checks = getattr(critique, "claim_checks", None)
        if claim_checks is None and isinstance(critique, dict):
            claim_checks = (
                critique.get("claim_checks")
                or critique.get("bullets")
                or critique.get("critiques")
                or []
            )
        elif claim_checks is None:
            claim_checks = []

        flagged_items: list[dict[str, Any]] = []

        for chk in claim_checks:
            status = ""
            if hasattr(chk, "verdict"):
                status = str(chk.verdict or "").lower()
            elif hasattr(chk, "status"):
                status = str(chk.status or "").lower()
            elif isinstance(chk, dict):
                status = str(chk.get("verdict") or chk.get("status") or "").lower()

            reason_text = chk.get("reason") if isinstance(chk, dict) else getattr(chk, "reason", None)
            if str(reason_text or "").startswith(NOT_VERIFIED_PREFIX):
                continue        # the Critic LLM never read it: nothing to repair

            if status in ("unsupported", "partial"):
                b_id = None
                if hasattr(chk, "bullet_id"):
                    b_id = chk.bullet_id
                elif hasattr(chk, "claim_id"):
                    b_id = chk.claim_id
                elif isinstance(chk, dict):
                    b_id = chk.get("bullet_id") or chk.get("claim_id")

                target_bullet: TailoredBullet | None = None

                if b_id and b_id in bullet_map:
                    target_bullet = bullet_map[b_id]
                else:
                    if not target_bullet:
                        chk_text = ""
                        if hasattr(chk, "bullet_text"):
                            chk_text = str(chk.bullet_text or "")
                        elif hasattr(chk, "text"):
                            chk_text = str(chk.text or "")
                        elif hasattr(chk, "claim"):
                            chk_text = str(chk.claim or "")
                        elif isinstance(chk, dict):
                            chk_text = str(
                                chk.get("bullet_text")
                                or chk.get("text")
                                or chk.get("claim")
                                or ""
                            )

                        for candidate_id, candidate_bullet in bullet_map.items():
                            if candidate_bullet.text == chk_text or (
                                chk_text and chk_text in candidate_bullet.text
                            ):
                                b_id = candidate_id
                                target_bullet = candidate_bullet
                                break

                if not b_id or not target_bullet:
                    continue

                fb = ""
                if hasattr(chk, "reason"):
                    fb = str(chk.reason or "")
                elif hasattr(chk, "feedback"):
                    fb = str(chk.feedback or "")
                elif hasattr(chk, "critique"):
                    fb = str(chk.critique or "")
                elif isinstance(chk, dict):
                    fb = str(
                        chk.get("reason")
                        or chk.get("feedback")
                        or chk.get("critique")
                        or ""
                    )

                if not fb:
                    fb = "Fact-check failed: statement unsupported by profile."

                flagged_items.append(
                    {
                        "bullet_id": b_id,
                        "text": target_bullet.text,
                        "status": status,
                        "critique": fb,
                        "source_ids": target_bullet.source_ids,
                    }
                )

        if not flagged_items:
            return draft

        system_content = self.system_template.render()
        task_content = self.task_template.render(
            mode="repair",
            flagged_bullets=flagged_items,
            source_facts=profile_facts,
            correction=correction,
        )

        # Prompt Caching: Static system instructions first, dynamic data last
        repair_output = structured_call(DeltaRepairOutput, system_content, task_content)

        repaired = {
            rb.bullet_id: TailoredBullet(text=clean_bullet_text(rb.text), source_ids=rb.source_ids)
            for rb in repair_output.repaired_bullets
            if rb.bullet_id in bullet_map
        }
        new_draft = draft.replace_bullets(repaired)
        return new_draft.model_copy(update={"version": draft.version + 1})


def run(state: GraphState) -> dict[str, Any]:
    """LangGraph node execution function.

    Signature Contract: def run(state: GraphState) -> dict
    Reads: profile, job, gap, draft, last_critique
    Returns: {"draft": TailoredResume, "events": [...]}

    `round` is owned by the Supervisor (it adds 1 on every trip here), so it is not returned.
    The Supervisor clears `critique` before each trip and keeps the rejected one in
    `last_critique`: that is the review to repair from.

    Fact check (zero fabrication): every draft goes through validate_writer_output. A draft
    with an invented or missing source_id is asked for again MAX_VALIDATION_RETRIES times,
    naming the bad ids. If it still fails:
        repair trip   -> keep the previous (already valid) draft, event status "failed"
        first draft   -> drop_ungrounded(); nothing grounded left -> raise WriterOutputError
    LLM errors (network, 429, no key) still propagate unchanged.
    """
    profile = state.get("profile") or {}
    job = state.get("job") or {}
    gap = state.get("gap") or {}
    critique = state.get("last_critique")
    existing_draft = state.get("draft")

    agent = ResumeWriterAgent()
    previous = agent._to_resume_model(existing_draft) if existing_draft else None

    if previous is not None and not critique:      # nothing to repair from
        validate_writer_output(previous, profile)
        return _result(previous, f"Tailored draft v{previous.version} kept", "finished")

    def write(correction: str | None) -> TailoredResume:
        if previous is None:
            return agent.generate_initial_draft(profile=profile, job=job, gap=gap, correction=correction)
        return agent.delta_repair(draft=previous, profile=profile, critique=critique, correction=correction)

    correction: str | None = None
    invalid_seen: set[str] = set()
    last_draft: TailoredResume | None = None
    for attempt in range(MAX_VALIDATION_RETRIES + 1):
        draft: TailoredResume | None = None
        try:
            draft = write(correction)
            validate_writer_output(draft, profile)
        except ValueError as error:   # also pydantic's ValidationError (e.g. empty source_ids)
            invalid = find_invalid_source_ids(draft, profile) if draft is not None else []
            invalid_seen.update(invalid)
            last_draft = draft
            correction = build_correction(str(error), invalid, profile)
            continue
        return _result(draft, f"Tailored draft v{draft.version} generated", "finished",
                       retries=attempt, invalid_source_ids=sorted(invalid_seen))

    # Every attempt failed the fact check
    retries, invalid_ids = MAX_VALIDATION_RETRIES, sorted(invalid_seen)
    if previous is not None:
        return _result(
            previous,
            f"Repair failed the fact check {retries + 1} times; kept draft v{previous.version}",
            "failed", retries=retries, invalid_source_ids=invalid_ids, fallback="kept_previous",
        )

    salvaged, dropped = drop_ungrounded(last_draft, profile) if last_draft is not None else (None, 0)
    if salvaged is None:
        raise WriterOutputError(
            f"No grounded first draft after {retries + 1} attempts "
            f"(invalid source_ids: {', '.join(invalid_ids) or 'none'})"
        )
    validate_writer_output(salvaged, profile)
    return _result(
        salvaged,
        f"Tailored draft v{salvaged.version} generated; {dropped} ungrounded bullet(s) removed",
        "finished", retries=retries, invalid_source_ids=invalid_ids,
        dropped_bullets=dropped, fallback="dropped_ungrounded",
    )


def _result(
    draft: TailoredResume,
    message: str,
    status: str,
    *,
    retries: int = 0,
    invalid_source_ids: list[str] | None = None,
    dropped_bullets: int = 0,
    fallback: str | None = None,
) -> dict[str, Any]:
    """The writer's state update: the draft and one timeline event (Profile's status/data format)."""
    data = {
        "retries": retries,
        "invalid_source_ids": invalid_source_ids or [],
        "dropped_bullets": dropped_bullets,
        "fallback": fallback,
    }
    return {"draft": draft, "events": [event(AGENT_NAME, message, status=status, data=data)]}
