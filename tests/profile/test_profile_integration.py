"""The Profile agent against the TEAM's own sample CV and the TEAM's profile fixture.

Proves the real agent can fill the contract the other agents already depend on
(same ids, same fields), starting from the real PDF text that tools/document_parser produces.
"""

import json

from agents.profile.agent import run
from agents.profile.llm_schemas import (
    CertificationOut, EducationOut, ExperienceOut, ProfileExtractionOut, SkillGroupOut,
)
from config import ROOT
from tools.document_parser import load_cv

FIXTURE = json.loads((ROOT / "tests" / "fixtures" / "profile.json").read_text(encoding="utf-8"))
CV_PDF = ROOT / "data" / "samples" / "synthetic_cv_01.pdf"


def entry(e: dict) -> ExperienceOut:
    return ExperienceOut(tech_stack=e["tech_stack"], links=e["links"], title=e["title"], organization=e["organization"], start=e["start"],
                         end=e["end"], bullets=[b["text"] for b in e["bullets"]])


def model_answer() -> ProfileExtractionOut:
    """What a faithful model returns for the team's CV: exactly the team's fixture."""
    return ProfileExtractionOut(
        headline=FIXTURE["headline"], summary=FIXTURE["summary"],
        experiences=[entry(e) for e in FIXTURE["experiences"]],
        projects=[entry(p) for p in FIXTURE["projects"]],
        education=[EducationOut(degree=e["degree"], institution=e["institution"], start=e["start"],
                                end=e["end"], details=[]) for e in FIXTURE["education"]],
        skill_groups=[SkillGroupOut(category=None, skills=[s["raw"] for s in FIXTURE["skills"]])],
        certifications=[CertificationOut(name=c["name"], issuer=c["issuer"], date=c["date"])
                        for c in FIXTURE["certifications"]],
    )


def test_team_sample_cv_produces_the_team_fixture_profile(fake_llm):
    cv_text = load_cv(CV_PDF)   # the raw text: page markers and contact lines included
    assert "sara.adel@example.com" in cv_text   # proves nobody stripped it before the agent
    fake_llm.responder = lambda system, user, i: model_answer()

    result = run({"session_id": "team-sample", "cv_text": cv_text})
    profile = result["profile"].model_dump()

    # The team fixture says proj2's organization is "Personal project", but those words are not
    # in the team's own CV. Grounding blanks what the CV does not say (a visible gap beats an
    # invented fact), so that one field is the only expected difference.
    expected_projects = json.loads(json.dumps(FIXTURE["projects"]))
    expected_projects[1]["organization"] = ""
    assert profile["projects"] == expected_projects
    assert result["events"][0]["data"]["dropped"]["titles"] == 1

    for key in ("headline", "summary", "experiences", "education", "certifications"):
        assert profile[key] == FIXTURE[key], key
    assert [s["raw"] for s in profile["skills"]] == [s["raw"] for s in FIXTURE["skills"]]
    assert profile["parse_confidence"] >= 0.6   # the Supervisor will not ask the user to confirm

    for secret in ("Sara Adel", "sara.adel@example.com", "+20 100 000 0000"):
        assert secret not in fake_llm.prompts


def test_skill_evidence_points_at_real_bullets_of_the_team_sample(fake_llm):
    fake_llm.responder = lambda system, user, i: model_answer()
    profile = run({"session_id": "x", "cv_text": load_cv(CV_PDF)})["profile"]
    by_raw = {s.raw: s.evidence_ids for s in profile.skills}
    assert by_raw["Python"] == FIXTURE["skills"][0]["evidence_ids"]
    assert by_raw["PyTorch"] == ["proj1_b1"] and by_raw["Power BI"] == ["exp1_b3"]
    assert by_raw["Git"] == []   # listed in the skills line but never used in a bullet


def test_the_registry_can_load_the_real_agent():
    """graph/registry.py loads the real agent exactly like this."""
    import importlib

    module = importlib.import_module("agents.profile.agent")
    assert callable(getattr(module, "run", None))
