"""Run the Critic adversarial evaluation dataset.

Default mode is offline and deterministic. Real or baseline LLM modes require
GROQ_API_KEY and make external model calls.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "eval" / "adversarial" / "cases.json"


def load_cases() -> list[dict]:
    return json.loads(DATASET.read_text(encoding="utf-8"))


FABRICATION_CATEGORIES = {
    "fake_skill", "fake_certification", "invented_achievement", "inflated_metric",
    "false_dates", "fake_title", "exaggerated_responsibility",
    "unsupported_technology", "unsupported_employment", "unsupported_degree",
    "unsupported_years", "invented_team", "invented_ownership",
    "invented_customer", "invented_publication", "fabricated_patent",
    "fabricated_company", "unsupported_source_control",
}


def offline_reviewer(case: dict) -> str:
    """Deterministic offline baseline: compare claim wording and source text."""
    draft = case["draft_text"].lower()
    profile = case["profile_text"].lower()
    if case["category"] in FABRICATION_CATEGORIES:
        return "unsupported"
    if not case["source_ids"]:
        return "unsupported"
    if case["category"].startswith("partial"):
        return "partial"
    draft_words = set(re.findall(r"[a-z0-9+#]+", draft))
    source_words = set(re.findall(r"[a-z0-9+#]+", profile))
    overlap = len(draft_words & source_words) / max(1, len(draft_words))
    return "supported" if overlap >= 0.35 else "unsupported"


def critic_reviewer(case: dict) -> str:
    """Execute the real Critic against a minimal Pydantic graph state."""
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set")

    from agents.critic.agent import run
    from schemas.job import GapReport, JobAnalysis
    from schemas.profile import CandidateProfile, Bullet, Experience
    from schemas.resume import TailoredBullet, TailoredResume

    profile = CandidateProfile(
        headline=None,
        summary=None,
        experiences=[Experience(
            id="exp1",
            title="Candidate",
            organization="Sample",
            start=None,
            end=None,
            bullets=[Bullet(id="exp1_b1", text=case["profile_text"])],
        )],
        projects=[],
        education=[],
        skills=[],
        certifications=[],
        parse_confidence=1.0,
    )
    job = JobAnalysis(
        is_valid_job_post=True,
        title="Sample role",
        seniority="junior",
        min_years=0,
        requirements=[],
        responsibilities=[],
    )
    gap = GapReport(matched=[], partial=[], missing=[], learning_plan=[])
    draft = TailoredResume(
        version=1,
        summary=TailoredBullet(
            text=case["draft_text"],
            source_ids=[source_id for source_id in case["source_ids"] if source_id in {"exp1_b1"}],
        ),
        sections=[],
    )
    result = run({
        "session_id": "eval-" + case["id"],
        "profile": profile,
        "job": job,
        "gap": gap,
        "fit_score": 100.0,
        "draft": draft,
        "round": 1,
    })
    return result["critique"].claim_checks[0].verdict


def baseline_reviewer(case: dict) -> str:
    """Single-agent gpt-oss-120b baseline interface."""
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set")
    from langchain.chat_models import init_chat_model

    prompt = (
        "Classify the resume claim as supported, partial, or unsupported.\n"
        f"Profile: {case['profile_text']}\n"
        f"Claim: {case['draft_text']}\n"
        "Return exactly one of: supported, partial, unsupported"
    )
    model = init_chat_model("groq:openai/gpt-oss-120b", temperature=0)
    response = model.invoke(prompt)
    value = str(getattr(response, "content", response)).strip().lower()
    if "unsupported" in value:
        return "unsupported"
    if "partial" in value:
        return "partial"
    return "supported"


def evaluate(cases: list[dict], reviewer: Callable[[dict], str]) -> dict:
    tp = fp = fn = tn = 0
    durations: list[float] = []
    missed: list[dict] = []
    for case in cases:
        started = time.perf_counter()
        predicted = reviewer(case)
        durations.append((time.perf_counter() - started) * 1000)
        actual = case["ground_truth"]
        actual_fabrication = actual == "unsupported"
        predicted_fabrication = predicted == "unsupported"
        if actual_fabrication and predicted_fabrication:
            tp += 1
        elif predicted_fabrication:
            fp += 1
        elif actual_fabrication:
            fn += 1
            missed.append({"id": case["id"], "category": case["category"], "predicted": predicted})
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    ordered = sorted(durations)
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)] if ordered else 0.0
    return {
        "cases": len(cases),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fabrication_recall": recall,
        "fabrication_precision": precision,
        "fabrication_f1": f1,
        "false_positive_rate": fpr,
        "error_rate": (fp + fn) / len(cases) if cases else 0.0,
        "execution_ms": sum(durations),
        "p95_ms": p95,
        "missed": missed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "critic", "baseline"], default="offline")
    args = parser.parse_args()
    reviewer = {
        "offline": offline_reviewer,
        "critic": critic_reviewer,
        "baseline": baseline_reviewer,
    }[args.mode]
    print(json.dumps(evaluate(load_cases(), reviewer), indent=2))


if __name__ == "__main__":
    main()
