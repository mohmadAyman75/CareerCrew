"""
explain_fit.py  —  show why a CV got its fit score against a job post.

Runs the real Profile and Job Intel agents once (Groq), caches their output, then prints
every job requirement with its status (matched / partial / missing), the CV skill that
matched it, and the fit-score formula with the numbers filled in.

The cache holds real CV data, so it lives in data/private/fit_debug/ (git-ignored).
--from-cache scores the cached profile/job again with no LLM call: use it to compare the
fit score before and after a change to the matching code on the SAME Job Intel output.

Run it from the project root:
    python -m scripts.explain_fit
    python -m scripts.explain_fit --cv my_cv.pdf --job my_job.txt
    python -m scripts.explain_fit --from-cache
"""

import argparse
import json
import sys
from pathlib import Path

from config import ROOT, load_settings
from graph import fit_check
from schemas.job import JobAnalysis
from schemas.profile import CandidateProfile

DEFAULT_CACHE = ROOT / "data" / "private" / "fit_debug"


def analyze(cv_path: str, job_path: str) -> tuple[CandidateProfile, JobAnalysis]:
    """Run the real Profile and Job Intel agents (Groq). Contact data never reaches the LLM."""
    from agents.job_intel import run as run_job_intel
    from agents.profile import run as run_profile
    from agents.profile.tools import strip_contact
    from core.llm import require_groq_key
    from tools.document_parser import load_cv, load_job

    require_groq_key()
    cv_text, _contact = strip_contact(load_cv(cv_path))
    profile = run_profile({"cv_text": cv_text})["profile"]
    job = run_job_intel({"job_text": load_job(job_path)})["job"]
    return profile, job


def save_cache(cache: Path, profile: CandidateProfile, job: JobAnalysis) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "profile.json").write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    (cache / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")


def load_cache(cache: Path) -> tuple[CandidateProfile, JobAnalysis]:
    profile = CandidateProfile(**json.loads((cache / "profile.json").read_text(encoding="utf-8")))
    job = JobAnalysis(**json.loads((cache / "job.json").read_text(encoding="utf-8")))
    return profile, job


def _status(name: str, gap) -> str:
    if name in gap.matched:
        return "matched"
    if name in gap.partial:
        return "partial"
    return "missing"


def explain(profile: CandidateProfile, job: JobAnalysis) -> str:
    """The report text: CV skills, one row per requirement, then the score and its formula."""
    update = fit_check.run({"profile": profile, "job": job})
    gap, score = update["gap"], update["fit_score"]
    data = update["events"][0].get("data") or {}
    matches = data.get("matches", {})

    lines = ["CV skills: " + "; ".join(s.label or s.raw for s in profile.skills), ""]
    lines.append(f"{'importance':<10} {'status':<8} {'requirement (label | raw)':<70} matched by")
    lines.append("-" * 110)
    for requirement in job.requirements:
        name = requirement.label or requirement.raw
        shown = f"{requirement.label} | {requirement.raw}" if requirement.label else requirement.raw
        lines.append(f"{requirement.importance:<10} {_status(name, gap):<8} {shown[:70]:<70} {matches.get(name, '')}")

    lines.append("")
    for group in ("must", "nice"):
        if group in data:
            g = data[group]
            lines.append(f"{group:<5}: {g['matched']} matched + {g['partial']} partial of {g['total']}"
                         f" -> coverage {g['coverage']}")
    if "formula" in data:
        lines.append(f"formula: {data['formula']}")
    lines.append(f"fit_score = {score}")
    return "\n".join(lines)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    defaults = load_settings("run")
    parser = argparse.ArgumentParser(description="Explain the fit score of a CV against a job post.")
    parser.add_argument("--cv", default=defaults["cv_path"])
    parser.add_argument("--job", default=defaults["job_path"])
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="where profile.json and job.json go")
    parser.add_argument("--from-cache", action="store_true", help="reuse the cached profile/job (no LLM call)")
    args = parser.parse_args()

    if args.from_cache:
        profile, job = load_cache(args.cache)
    else:
        profile, job = analyze(args.cv, args.job)
        save_cache(args.cache, profile, job)
        print(f"(cached in {args.cache})\n")
    print(explain(profile, job))


if __name__ == "__main__":
    main()
