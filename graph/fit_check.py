"""
fit_check.py  —  graph node: compare the CV with the job (owner: Member 1).

It runs after Profile and Job Intel, because it needs BOTH results.
It writes the gap report and the first fit score (0 to 100). No LLM.

Matching: tools/skill_normalizer.py (aliases, skill families, "such as X or Y" alternatives).
Each requirement is matched, partial or missing.

Score: a weighted average of the coverage of two groups, must and nice (nice + implied).
    coverage = (matched + partial_credit x partial) / requirements in the group
    fit      = 100 x sum(weight x coverage) / sum(weight), over the groups that HAVE requirements
An empty group gives no free points. A job with no requirements at all scores 100.
Weights: configs/supervisor.yaml -> fit_score_weights. Partial credit: configs/skills.yaml.
The event's `data` shows the whole calculation and which CV skill matched each requirement.
"""

from config import load_yaml
from core.events import make_event
from graph.validate import require
from schemas.job import GapReport, JobAnalysis
from schemas.profile import CandidateProfile
from tools.match_score import skill_coverage, skill_groups
from tools.skill_normalizer import PARTIAL_CREDIT, SkillMatch, match_requirements, normalize_text

WEIGHTS: dict[str, float] = load_yaml("supervisor.yaml")["fit_score_weights"]


def run(state: dict) -> dict:
    """Graph node: build the gap report and the fit score."""
    profile = require(state, "profile", CandidateProfile)
    job = require(state, "job", JobAnalysis)

    matches = match_skills(profile, job)
    gap = build_gap(matches)
    breakdown = score_breakdown(gap, job)
    score = breakdown["score"]

    data = {
        **breakdown,
        "matches": {m.requirement: m.matched_by for m in matches if m.matched_by is not None},
    }
    message = (f"Fit score {score:.0f}/100: {len(gap.matched)} matched, "
               f"{len(gap.partial)} partial, {len(gap.missing)} missing")
    return {"gap": gap, "fit_score": score, "events": [make_event("fit_check", message, data=data)]}


def match_skills(profile: CandidateProfile, job: JobAnalysis) -> list[SkillMatch]:
    """One SkillMatch per job requirement, in the job's order."""
    if not isinstance(profile, CandidateProfile):
        raise TypeError("match_skills() needs a CandidateProfile")
    if not isinstance(job, JobAnalysis):
        raise TypeError("match_skills() needs a JobAnalysis")
    return match_requirements(profile.skills, job.requirements)


def build_gap(matches: list[SkillMatch]) -> GapReport:
    """Sort the requirement names into matched / partial / missing."""
    by_status: dict[str, list[str]] = {"matched": [], "partial": [], "missing": []}
    for match in matches:
        by_status[match.status].append(match.requirement)
    return GapReport(**by_status, learning_plan=[])


def compute_gap(profile: CandidateProfile, job: JobAnalysis) -> GapReport:
    """Split the job's skills into matched, partial and missing."""
    return build_gap(match_skills(profile, job))


def score_breakdown(gap: GapReport, job: JobAnalysis, weights: dict[str, float] = WEIGHTS) -> dict:
    """The fit score and every number behind it (JSON-safe, shown in the fit_check event)."""
    if not isinstance(gap, GapReport):
        raise TypeError("score_breakdown() needs a GapReport")
    if not isinstance(job, JobAnalysis):
        raise TypeError("score_breakdown() needs a JobAnalysis")

    # same name lookup as skill_coverage(): normalized, matched wins over partial
    gap_status = {normalize_text(n): s for s, names in (("partial", gap.partial), ("matched", gap.matched))
                  for n in names}
    result: dict = {"weights": dict(weights), "partial_credit": PARTIAL_CREDIT}
    weighted, used_weight, terms = 0.0, 0.0, []
    for group, requirements in skill_groups(job).items():
        coverage = skill_coverage(requirements, gap)
        statuses = [gap_status.get(normalize_text(r.label or r.raw), "missing") for r in requirements]
        result[group] = {
            "total": len(requirements),
            "matched": statuses.count("matched"),
            "partial": statuses.count("partial"),
            "coverage": None if coverage is None else round(coverage, 3),
        }
        if coverage is not None:
            weighted += weights[group] * coverage
            used_weight += weights[group]
            terms.append(f"{weights[group]} x {coverage:.3f}")

    score = 100.0 if used_weight == 0 else round(100 * weighted / used_weight, 1)
    result["score"] = score
    result["formula"] = (f"100 x ({' + '.join(terms)}) / {used_weight:g} = {score}" if terms
                         else "no requirements: 100")
    return result


def compute_fit_score(gap: GapReport, job: JobAnalysis) -> float:
    """Score 0-100: the weighted coverage of must and nice requirements (see the module docstring)."""
    return score_breakdown(gap, job)["score"]
