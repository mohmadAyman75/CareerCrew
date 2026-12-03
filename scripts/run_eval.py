"""Run the Critic adversarial evaluation dataset (data/eval/adversarial/cases.json).

    venv/Scripts/python.exe -m scripts.run_eval                    # offline (default)
    venv/Scripts/python.exe -m scripts.run_eval --mode critic      # the real Critic, Groq
    venv/Scripts/python.exe -m scripts.run_eval --mode baseline    # one plain 120b call, Groq

offline is a deterministic baseline that also reads each case's category label, so its
score says nothing about the Critic: use --mode critic for that. critic and baseline need
GROQ_API_KEY and make real model calls.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Callable

from config import ROOT, load_yaml, model_settings
from core.llm import build_chat_model, require_groq_key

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
    require_groq_key()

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
            # The case's profile_text is stored as exp1_b1, so a cited case points there.
            # No citation -> an id the profile lacks (TailoredBullet forbids an empty list),
            # which the Critic's code check rejects like a missing source.
            source_ids=["exp1_b1"] if case["source_ids"] else ["no_source"],
        ),
        headline=None,
        experience=[],
        projects=[],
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
    require_groq_key()

    prompt = (
        "Classify the resume claim as supported, partial, or unsupported.\n"
        f"Profile: {case['profile_text']}\n"
        f"Claim: {case['draft_text']}\n"
        "Return exactly one of: supported, partial, unsupported"
    )
    model = build_chat_model(model_settings("critic")["primary"], temperature=0)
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
