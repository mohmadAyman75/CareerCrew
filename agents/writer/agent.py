"""Resume Writer Agent implementation for the CareerCrew multi-agent platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from agents.writer.llm_client import structured_call
from agents.writer.llm_schemas import DeltaRepairOutput, WriterResumeOut
from config import load_yaml
from core.events import make_event as event
from graph.state import GraphState
from schemas.critique import NOT_VERIFIED_PREFIX
from schemas.resume import TailoredBullet, TailoredResume, TailoredSection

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
        "certifications": data.get("certifications") or [],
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

    for section in draft.sections:
        if not section.bullets:
            continue
        for b_idx, bullet in enumerate(section.bullets):
            if not bullet.source_ids or len(bullet.source_ids) == 0:
                msg = (
                    f"Deterministic Verification Failed: Section '{section.title}' "
                    f"bullet {b_idx} has empty source_ids: '{bullet.text}'"
                )
                raise ValueError(msg)
            for src_id in bullet.source_ids:
                if valid_ids and src_id not in valid_ids:
                    msg = (
                        f"Deterministic Verification Failed: Section '{section.title}' "
                        f"bullet {b_idx} references hallucinated source_id '{src_id}' "
                        f"not found in candidate profile."
                    )
                    raise ValueError(msg)


# Backwards compatibility alias
validate_draft = validate_writer_output


def _all_bullets(draft: TailoredResume) -> list[TailoredBullet]:
    return [draft.summary, *(b for section in draft.sections for b in section.bullets)]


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
    """Last-resort cleanup of a first draft: remove the invalid ids, drop each bullet left
    without an id, drop empty sections. Only removes, never invents.

    Returns (draft, dropped_bullets), or (None, dropped_bullets) when the summary has no valid
    id left or no bullet survives.
    """
    valid_ids = set(extract_profile_facts(profile))

    def keep(bullet: TailoredBullet) -> TailoredBullet | None:
        ids = [src_id for src_id in bullet.source_ids if src_id in valid_ids]
        return TailoredBullet(text=bullet.text, source_ids=ids) if ids else None

    dropped = 0
    sections: list[TailoredSection] = []
    for section in draft.sections:
        kept: list[TailoredBullet] = []
        for bullet in section.bullets:
            grounded = keep(bullet)
            if grounded is None:
                dropped += 1
            else:
                kept.append(grounded)
        if kept:
            sections.append(section.model_copy(update={"bullets": kept}))

    summary = keep(draft.summary)
    if summary is None or not sections:
        return None, dropped
    return TailoredResume(version=draft.version, summary=summary, sections=sections), dropped


class ResumeWriterAgent:
    """Orchestrates initial draft generation and surgical delta-repair loops.

    Every LLM call goes through this module's `structured_call` (agents/writer/llm_client.py),
    so tests patch `agents.writer.agent.structured_call`.
    """

    def __init__(self) -> None:
        self.system_template = _jinja_env.get_template("system.md")
        self.task_template = _jinja_env.get_template("task.md")

    def _to_resume_model(
        self, draft_data: TailoredResume | WriterResumeOut | dict[str, Any]
    ) -> TailoredResume:
        if isinstance(draft_data, TailoredResume):
            return draft_data
        if isinstance(draft_data, WriterResumeOut):
            return TailoredResume(
                version=draft_data.version,
                summary=TailoredBullet(
                    text=draft_data.summary.text,
                    source_ids=list(draft_data.summary.source_ids),
                ),
                sections=[
                    TailoredSection(
                        title=sec.title,
                        bullets=[
                            TailoredBullet(text=b.text, source_ids=list(b.source_ids))
                            for b in sec.bullets
                        ],
                    )
                    for sec in draft_data.sections
                ],
            )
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
        draft = self._to_resume_model(result)
        return draft.model_copy(update={"version": 1})

    def _index_draft_bullets(
        self, draft: TailoredResume
    ) -> tuple[dict[str, TailoredBullet], dict[str, tuple[int | None, int]]]:
        """Map bullet identifiers to draft bullet instances and their positional coordinates."""
        bullet_map: dict[str, TailoredBullet] = {}
        pos_map: dict[str, tuple[int | None, int]] = {}

        bullet_map["summary"] = draft.summary
        pos_map["summary"] = (None, 0)

        for s_idx, section in enumerate(draft.sections):
            for b_idx, bullet in enumerate(section.bullets):
                b_id = f"sec_{s_idx}_b_{b_idx}"
                bullet_map[b_id] = bullet
                pos_map[b_id] = (s_idx, b_idx)

        return bullet_map, pos_map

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
        bullet_map, _ = self._index_draft_bullets(draft)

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
                    s_idx = (
                        getattr(chk, "section_idx", None)
                        if hasattr(chk, "section_idx")
                        else (chk.get("section_idx") if isinstance(chk, dict) else None)
                    )
                    b_idx = (
                        getattr(chk, "bullet_idx", None)
                        if hasattr(chk, "bullet_idx")
                        else (chk.get("bullet_idx") if isinstance(chk, dict) else None)
                    )
                    if s_idx is not None and b_idx is not None:
                        pos_id = f"sec_{s_idx}_b_{b_idx}"
                        if pos_id in bullet_map:
                            b_id = pos_id
                            target_bullet = bullet_map[pos_id]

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

        repaired_map = {rb.bullet_id: rb for rb in repair_output.repaired_bullets}

        new_summary = draft.summary
        if "summary" in repaired_map:
            rep = repaired_map["summary"]
            new_summary = TailoredBullet(text=rep.text, source_ids=rep.source_ids)

        new_sections: list[TailoredSection] = []
        for s_idx, section in enumerate(draft.sections):
            new_bullets: list[TailoredBullet] = []
            for b_idx, orig_bullet in enumerate(section.bullets):
                b_id = f"sec_{s_idx}_b_{b_idx}"
                if b_id in repaired_map:
                    rep = repaired_map[b_id]
                    new_bullets.append(
                        TailoredBullet(text=rep.text, source_ids=rep.source_ids)
                    )
                else:
                    new_bullets.append(orig_bullet)
            new_sections.append(section.model_copy(update={"bullets": new_bullets}))

        return TailoredResume(
            version=draft.version + 1,
            summary=new_summary,
            sections=new_sections,
        )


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
