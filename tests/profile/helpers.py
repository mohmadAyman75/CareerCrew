"""Shared helpers for the Profile agent tests: sample CV, fake model outputs."""

import re
from pathlib import Path

from agents.profile.llm_schemas import (
    CertificationOut, EducationOut, ExperienceOut, ProfileExtractionOut, SkillGroupOut,
)
from tools.pii import split_contact_block

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLE_CV = HERE / "cv_sample_backend_en.txt"


def sample_raw() -> str:
    return SAMPLE_CV.read_text(encoding="utf-8")


def sample_clean() -> str:
    return split_contact_block(sample_raw())[0]


# ---- what a well-behaved model returns for the sample CV, by section ---------------

JOB1 = ExperienceOut(
    tech_stack=[], links=[], title="Backend Engineer", organization="Nile Tech Solutions, Cairo", start="2023-03", end=None,
    bullets=[
        "Built FastAPI services handling 2 million requests per day with PostgreSQL and Redis.",
        "Reduced average API latency from 420 ms to 180 ms by adding Redis caching.",
        "Containerized 6 services with Docker and automated deployments with GitHub Actions.",
    ],
)
JOB2 = ExperienceOut(
    tech_stack=[], links=[], title="Junior Software Engineer", organization="Delta Systems, Giza", start="2021-07", end="2023-02",
    bullets=[
        "Developed Django REST endpoints for an inventory platform used by 40 stores.",
        "Wrote unit tests that raised coverage from 55% to 85%.",
    ],
)
PROJECT = ExperienceOut(
    tech_stack=[], links=[], title="Job Alert Bot", organization="", start=None, end=None,
    bullets=[
        "Python bot that scrapes public job feeds and sends daily email digests to 300 subscribers.",
        "Deployed with Docker on a small cloud VM.",
    ],
)
EDU = EducationOut(
    degree="B.Sc. in Computer Engineering", institution="Cairo University",
    start="2016", end="2021", details=["GPA: 3.5 / 4.0"],
)
SKILL_GROUPS = [
    SkillGroupOut(category="Languages", skills=["Python", "SQL", "JavaScript"]),
    SkillGroupOut(category="Frameworks", skills=["FastAPI", "Django"]),
    SkillGroupOut(category="Tools", skills=["Docker", "Git", "PostgreSQL", "Redis"]),
]
SKILLS = [s for group in SKILL_GROUPS for s in group.skills]
CERTS = [CertificationOut(name="AWS Certified Cloud Practitioner", issuer=None, date=None),
         CertificationOut(name="Meta Back-End Developer Professional Certificate", issuer=None, date=None)]
SUMMARY = "Backend engineer with 3 years of experience building REST APIs and data pipelines in Python."


def out_for_kinds(kinds: set[str], *, jobs: tuple[ExperienceOut, ...] = (JOB1, JOB2)) -> ProfileExtractionOut:
    return ProfileExtractionOut(
        headline="Backend Engineer" if "header" in kinds else None,
        summary=SUMMARY if "summary" in kinds else None,
        experiences=list(jobs) if "experience" in kinds else [],
        projects=[PROJECT] if "projects" in kinds else [],
        education=[EDU] if "education" in kinds else [],
        skill_groups=list(SKILL_GROUPS) if "skills" in kinds else [],
        certifications=list(CERTS) if "certifications" in kinds else [],
    )


def full_output(**kw) -> ProfileExtractionOut:
    return out_for_kinds({"header", "summary", "experience", "projects", "education",
                          "skills", "certifications"}, **kw)


def kinds_in_prompt(user: str) -> set[str]:
    return set(re.findall(r"### SECTION: (\w+)", user))


def stub_normalizer(raw_skills):
    """Stands in for Member 3's normalizer: every skill is 'mapped' to stub:<name>."""
    return [{"raw": s, "esco_id": f"stub:{s.lower().replace(' ', '')}", "label": s} for s in raw_skills]
