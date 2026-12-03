"""Tests for schemas/resume.py (draft bullet ids) and the newer CandidateProfile fields."""

import pytest
from pydantic import ValidationError

from schemas.profile import CandidateProfile, Certification
from schemas.resume import TailoredBullet, TailoredResume
from tests.fakes import load_fixture
from tests.helpers import make_draft, make_profile


def test_bullet_items_give_stable_ids_in_reading_order():
    draft = make_draft()
    ids = [bullet_id for bullet_id, _ in draft.bullet_items()]
    assert ids == ["summary", "role_0_b_0", "role_0_b_1", "role_0_b_2",
                   "project_0_b_0", "project_0_b_1", "project_1_b_0"]
    assert dict(draft.bullet_items())["project_1_b_0"] == draft.projects[1].bullets[0]


def test_replace_bullets_changes_only_the_named_bullets():
    draft = make_draft()
    new = TailoredBullet(text="Built a recommender.", source_ids=["proj2_b1"])
    summary = TailoredBullet(text="New summary.", source_ids=["exp1_b1"])
    changed = draft.replace_bullets({"project_1_b_0": new, "summary": summary, "role_9_b_9": new})
    assert changed.projects[1].bullets == [new] and changed.summary == summary
    assert changed.experience == draft.experience and changed.projects[0] == draft.projects[0]
    assert draft.projects[1].bullets[0].text != new.text          # the original is not mutated


def test_every_bullet_still_needs_a_source():
    with pytest.raises(ValidationError, match="source_id"):
        TailoredResume.model_validate({**make_draft().model_dump(), "summary": {"text": "x", "source_ids": []}})


def test_old_plain_string_certifications_still_load():
    data = {**load_fixture("profile"), "certifications": ["AWS Certified Cloud Practitioner"]}
    profile = CandidateProfile(**data)
    assert profile.certifications == [Certification(name="AWS Certified Cloud Practitioner", issuer=None, date=None)]


def test_profile_without_the_new_fields_still_loads():
    data = load_fixture("profile")
    for entry in data["experiences"]:
        entry.pop("tech_stack"), entry.pop("links")
    for skill in data["skills"]:
        skill.pop("category")
    profile = CandidateProfile(**data)
    assert profile.experiences[0].tech_stack == [] and profile.skills[0].category is None
    assert profile == make_profile()      # the defaults equal what the fixture spells out
