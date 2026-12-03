"""Resume Writer Agent implementation for the CareerCrew multi-agent platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agents.writer.llm_schemas import DeltaRepairOutput, WriterResumeOut
from config import load_yaml
from core.events import make_event as event
from core.llm import build_chat_model
from graph.state import GraphState
from schemas.resume import TailoredBullet, TailoredResume, TailoredSection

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


def get_default_llm() -> BaseChatModel:
    """Instantiate the Groq LLM under architectural engine constraints (configs/writer.yaml)."""
    cfg = load_yaml("writer.yaml")["model"]
    return build_chat_model(cfg["primary"], cfg["temperature"], cfg.get("reasoning_effort"))


class ResumeWriterAgent:
    """Orchestrates initial draft generation and surgical delta-repair loops."""

    def __init__(self, llm: BaseChatModel | None = None):
        self.llm = llm or get_default_llm()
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
    ) -> TailoredResume:
        """Generate the initial tailored resume draft (Round 0)."""
        system_content = self.system_template.render()

        profile_dict = _to_dict(profile)
        job_dict = _to_dict(job)
        gap_dict = _to_dict(gap)

        # Enforce compact JSON to stay strictly within the 6,000 token budget
        compact_profile = json.dumps(
            profile_dict, separators=(",", ":"), ensure_ascii=False
        )
        task_content = self.task_template.render(
            mode="initial",
            job=job_dict,
            gap=gap_dict,
            profile_json=compact_profile,
        )

        structured_llm = self.llm.with_structured_output(
            WriterResumeOut,
            method="json_schema",
            strict=True,
        )

        # Prompt Caching: Static system instructions first, dynamic data last
        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=task_content),
        ]
        result = structured_llm.invoke(messages)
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
    ) -> TailoredResume:
        """Delta-Repair Algorithm:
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
        )

        structured_llm = self.llm.with_structured_output(
            DeltaRepairOutput,
            method="json_schema",
            strict=True,
        )

        # Prompt Caching: Static system instructions first, dynamic data last
        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=task_content),
        ]
        repair_output: DeltaRepairOutput = structured_llm.invoke(messages)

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
    Reads: profile, job, gap, round, critique, draft
    Returns: {"draft": TailoredResume, "round": state.get("round", 0) + 1, "events": [...]}
    """
    profile = state.get("profile") or {}
    job = state.get("job") or {}
    gap = state.get("gap") or {}
    current_round = state.get("round", 0)
    critique = state.get("critique")
    existing_draft = state.get("draft")
    llm = state.get("llm")

    agent = ResumeWriterAgent(llm=llm)

    if current_round == 0 or not existing_draft:
        draft = agent.generate_initial_draft(profile=profile, job=job, gap=gap)
    else:
        resume_model = agent._to_resume_model(existing_draft)
        if critique:
            draft = agent.delta_repair(
                draft=resume_model,
                profile=profile,
                critique=critique,
            )
        else:
            draft = resume_model

    # Hard deterministic verification
    validate_writer_output(draft, profile)

    return {
        "draft": draft,
        "round": current_round + 1,
        "events": [event("writer", f"Tailored draft v{draft.version} generated")],
    }
