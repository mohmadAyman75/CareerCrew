"""Unit tests for CareerCrew Resume Writer Agent and Document Export Tools."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from tests.fakes import load_fixture
from agents.writer.agent import (
    WriterOutputError,
    assemble_resume,
    clean_bullet_text,
    extract_profile_facts,
    find_invalid_source_ids,
    run,
    validate_draft,
    validate_writer_output,
)
from agents.writer.llm_schemas import (
    DeltaRepairOutput,
    RepairedBullet,
    WriterBulletOut,
    WriterEntryOut,
    WriterResumeOut,
)
from schemas.critique import ClaimCheck, Critique
from schemas.job import GapReport, JobAnalysis
from schemas.profile import CandidateProfile
from schemas.resume import TailoredBullet, TailoredResume, TailoredRole
from tools.docx_export import convert_docx_to_pdf


@pytest.fixture
def sample_profile() -> CandidateProfile:
    return CandidateProfile(**load_fixture("profile"))


@pytest.fixture
def sample_job() -> JobAnalysis:
    return JobAnalysis(**load_fixture("job"))


@pytest.fixture
def sample_gap() -> GapReport:
    return GapReport(**load_fixture("gap"))


@pytest.fixture
def sample_draft() -> TailoredResume:
    return TailoredResume(**load_fixture("draft"))


class FakeWriterLLM:
    """Stands in for agents.writer.agent.structured_call: records each call, returns `reply`."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reply = None
        self.replies: list = []           # when set, one reply per call, in order

    def __call__(self, schema, system, user):
        self.calls.append({"schema": schema, "system": system, "user": user})
        return self.replies.pop(0) if self.replies else self.reply


@pytest.fixture
def fake_llm(monkeypatch) -> FakeWriterLLM:
    fake = FakeWriterLLM()
    monkeypatch.setattr("agents.writer.agent.structured_call", fake)
    return fake


# ==============================================================================
# 1. Schema & Strict-Mode Compliance Tests
# ==============================================================================


def test_schema_extra_forbid():
    """Verify strict JSON schema compliance: extra fields are forbidden."""
    with pytest.raises(ValidationError):
        WriterBulletOut(
            text="Valid text",
            source_ids=["exp1_b1"],
            unauthorized_field="illegal",  # type: ignore
        )


def test_schema_no_defaults_and_strict_json_schema():
    """Verify WriterResumeOut has no defaults and generates valid strict JSON schema."""
    with pytest.raises(ValidationError):
        WriterEntryOut(entry_id="proj1")  # type: ignore

    schema = WriterResumeOut.model_json_schema()
    assert schema.get("additionalProperties") is False


def test_extract_profile_facts_recursive(sample_profile):
    """Ensure recursive fact extraction gathers all valid IDs and text."""
    facts = extract_profile_facts(sample_profile)
    assert "exp1_b1" in facts
    assert "exp1_b2" in facts
    assert "proj1_b1" in facts


# ==============================================================================
# 2. Hard Deterministic Verification Tests
# ==============================================================================


def test_validate_writer_output_success(sample_draft, sample_profile):
    """Valid draft passes without error."""
    validate_writer_output(sample_draft, sample_profile)
    validate_draft(sample_draft, sample_profile)


def test_validate_writer_output_empty_source_ids(sample_draft, sample_profile):
    """Fails deterministically when any bullet has empty source_ids."""
    # Bypass Pydantic field_validator via model_construct to test guardrail directly
    bad_bullet = TailoredBullet.model_construct(
        text="Ungrounded bullet.", source_ids=[]
    )
    bad_role = TailoredRole.model_construct(
        source_id="exp1", title="Data Science Intern", organization="Fawry", date_range=None, bullets=[bad_bullet]
    )
    bad_draft = sample_draft.model_copy(update={"experience": [bad_role]})
    with pytest.raises(ValueError, match="empty source_ids"):
        validate_writer_output(bad_draft, sample_profile)


def test_validate_writer_output_empty_summary_source_ids(sample_draft, sample_profile):
    """Fails deterministically when summary has empty source_ids."""
    bad_summary = TailoredBullet.model_construct(
        text="Summary without sources.", source_ids=[]
    )
    bad_draft = sample_draft.model_copy(update={"summary": bad_summary})
    with pytest.raises(ValueError, match="empty source_ids"):
        validate_writer_output(bad_draft, sample_profile)


def test_validate_writer_output_hallucinated_id(sample_draft, sample_profile):
    """Fails deterministically when referencing an ungrounded hallucinated ID."""
    bad_bullet = TailoredBullet(
        text="Fabricated metric.", source_ids=["hallucinated_id_999"]
    )
    bad_role = TailoredRole(
        source_id="exp1", title="Data Science Intern", organization="Fawry", date_range=None, bullets=[bad_bullet]
    )
    bad_draft = sample_draft.model_copy(update={"experience": [bad_role]})
    with pytest.raises(
        ValueError, match="hallucinated source_id 'hallucinated_id_999'"
    ):
        validate_writer_output(bad_draft, sample_profile)


# ==============================================================================
# 3. Initial Draft Generation (Round 0)
# ==============================================================================


def test_run_initial_draft_round_0(
    sample_profile, sample_job, sample_gap, sample_draft, fake_llm
):
    """No draft yet: one call writes the whole draft. `round` belongs to the Supervisor."""
    llm_out = WriterResumeOut(
        summary=WriterBulletOut(
            text=sample_draft.summary.text,
            source_ids=sample_draft.summary.source_ids,
        ),
        experience=[entry_out(role) for role in sample_draft.experience],
        projects=[entry_out(project) for project in sample_draft.projects],
    )

    fake_llm.reply = llm_out

    state = {
        "profile": sample_profile,
        "job": sample_job,
        "gap": sample_gap,
        "round": 1,
    }

    result = run(state)

    assert set(result) == {"draft", "events"}          # never writes `round`
    assert isinstance(result["draft"], TailoredResume)
    assert result["draft"].version == 1
    assert result["draft"].summary.source_ids == sample_draft.summary.source_ids
    assert [c["schema"] for c in fake_llm.calls] == [WriterResumeOut]
    # headers, education and skills were copied from the profile: the fixture draft exactly
    assert result["draft"] == sample_draft


# ==============================================================================
# 4. Delta-Repair Algorithm (Round > 0 with Critic Feedback)
# ==============================================================================


def test_delta_repair_bypasses_when_critique_passed(sample_profile, sample_draft, fake_llm):
    """When critique.passed is True, regeneration is bypassed and draft returns unchanged."""
    critique = Critique(**load_fixture("critique_pass"))

    state = {
        "profile": sample_profile,
        "job": {},
        "gap": {},
        "round": 2,
        "critique": None,                 # the Supervisor clears it before each trip
        "last_critique": critique,
        "draft": sample_draft,
    }

    result = run(state)

    assert fake_llm.calls == []
    assert "round" not in result
    assert result["draft"] == sample_draft


def test_writer_ignores_cleared_critique_and_repairs_from_last_critique(
    sample_profile, sample_draft, fake_llm
):
    """Regression: `critique` is always None on a repair trip; the review is in `last_critique`."""
    state = {
        "profile": sample_profile,
        "job": {},
        "gap": {},
        "round": 2,
        "critique": None,
        "last_critique": None,
        "draft": sample_draft,
    }
    result = run(state)
    assert fake_llm.calls == []
    assert result["draft"] == sample_draft


def test_run_delta_repair_preserves_supported_bullets(sample_profile, sample_draft, fake_llm):
    """Critic rejection isolates only flagged bullets and preserves supported bullets untouched."""
    original_supported_text = sample_draft.experience[0].bullets[0].text
    original_supported_ids = list(sample_draft.experience[0].bullets[0].source_ids)
    flagged_bullet_text = sample_draft.experience[0].bullets[1].text
    flagged_source_ids = list(sample_draft.experience[0].bullets[1].source_ids)

    critique = Critique(
        match_score=72.0,
        score_breakdown={"experience": 72.0},
        claim_checks=[
            ClaimCheck(
                bullet_text=original_supported_text,
                verdict="supported",
                reason="Factually verified.",
            ),
            ClaimCheck(
                bullet_text=flagged_bullet_text,
                verdict="unsupported",
                reason="Metric must match raw profile exactly.",
            ),
        ],
        feedback=["Fix bullet 2 metric."],
        passed=False,
    )

    repaired_output = DeltaRepairOutput(
        repaired_bullets=[
            RepairedBullet(
                bullet_id="role_0_b_1",
                text="Built a Scikit-learn churn prediction model validated on the test set.",
                source_ids=flagged_source_ids,
            )
        ]
    )

    fake_llm.reply = repaired_output

    state = {
        "profile": sample_profile,
        "job": {},
        "gap": {},
        "round": 2,
        "critique": None,                 # cleared by the Supervisor's route_to
        "last_critique": critique,
        "draft": sample_draft,
    }

    result = run(state)

    assert "round" not in result
    assert [c["schema"] for c in fake_llm.calls] == [DeltaRepairOutput]
    assert "role_0_b_1" in fake_llm.calls[0]["user"]   # only the flagged bullet is sent
    assert "role_0_b_0" not in fake_llm.calls[0]["user"]
    updated_draft = result["draft"]
    assert updated_draft.version == sample_draft.version + 1

    # 1. Supported bullet was NOT modified
    assert updated_draft.experience[0].bullets[0].text == original_supported_text
    assert updated_draft.experience[0].bullets[0].source_ids == original_supported_ids
    assert updated_draft.projects == sample_draft.projects

    # 2. Flagged bullet was surgically repaired
    assert (
        updated_draft.experience[0].bullets[1].text
        == "Built a Scikit-learn churn prediction model validated on the test set."
    )
    assert updated_draft.experience[0].bullets[1].source_ids == flagged_source_ids


# ==============================================================================
# 4b. Fact-check retry and fallback (an invented source_id must not crash the session)
# ==============================================================================


def entry_out(entry) -> WriterEntryOut:
    """The LLM answer that reproduces one entry of a TailoredResume."""
    return WriterEntryOut(
        entry_id=entry.source_id,
        bullets=[WriterBulletOut(text=b.text, source_ids=b.source_ids) for b in entry.bullets],
    )


def resume_out(summary_ids: list[str], *bullets: tuple[str, list[str]]) -> WriterResumeOut:
    return WriterResumeOut(
        summary=WriterBulletOut(text="Data scientist with Python and NLP.", source_ids=summary_ids),
        experience=[WriterEntryOut(
            entry_id="exp1",
            bullets=[WriterBulletOut(text=text, source_ids=ids) for text, ids in bullets],
        )],
        projects=[],
    )


GOOD = ("Analyzed 2 million payment transactions with Python.", ["exp1_b1"])
INVENTED = ("Led a team of 12 engineers.", ["exp9_b9"])


@pytest.fixture
def first_draft_state(sample_profile, sample_job, sample_gap) -> dict:
    return {"profile": sample_profile, "job": sample_job, "gap": sample_gap, "round": 1}


def test_find_invalid_source_ids(sample_profile, sample_draft):
    assert find_invalid_source_ids(sample_draft, sample_profile) == []
    bad = sample_draft.model_copy(update={"summary": TailoredBullet(text="x", source_ids=["exp1_b1", "zz9", "aa1"])})
    assert find_invalid_source_ids(bad, sample_profile) == ["aa1", "zz9"]


def test_invented_id_is_retried_once_with_feedback(first_draft_state, fake_llm):
    fake_llm.replies = [resume_out(["exp1_b1"], GOOD, INVENTED), resume_out(["exp1_b1"], GOOD)]

    result = run(first_draft_state)

    assert len(fake_llm.calls) == 2
    first, retry = fake_llm.calls[0]["user"], fake_llm.calls[1]["user"]
    assert "CORRECTION" not in first
    assert "CORRECTION" in retry and "exp9_b9" in retry
    assert "exp1_b1" in retry.split("CORRECTION")[1]            # the valid ids are listed
    assert texts_of(result["draft"]) == [GOOD[0]]
    event = result["events"][0]
    assert event["status"] == "finished"
    assert event["data"]["retries"] == 1
    assert event["data"]["invalid_source_ids"] == ["exp9_b9"]
    assert event["data"]["fallback"] is None


def test_empty_source_ids_from_the_llm_are_retried(first_draft_state, fake_llm):
    # WriterResumeOut allows [], TailoredBullet does not: that ValidationError is retried too
    fake_llm.replies = [resume_out(["exp1_b1"], GOOD, ("No source.", [])), resume_out(["exp1_b1"], GOOD)]
    result = run(first_draft_state)
    assert len(fake_llm.calls) == 2
    assert result["events"][0]["data"]["retries"] == 1


def test_first_draft_still_invented_after_retry_drops_the_ungrounded_bullet(first_draft_state, fake_llm):
    fake_llm.reply = resume_out(["exp1_b1", "exp9_b1"], GOOD, INVENTED)

    result = run(first_draft_state)

    assert len(fake_llm.calls) == 2                              # 1 + validation_retries
    draft = result["draft"]
    assert texts_of(draft) == [GOOD[0]]                          # the invented bullet is gone
    assert draft.summary.source_ids == ["exp1_b1"]               # the invented id is stripped
    validate_writer_output(draft, first_draft_state["profile"])
    data = result["events"][0]["data"]
    assert data["fallback"] == "dropped_ungrounded"
    assert data["dropped_bullets"] == 1
    assert data["invalid_source_ids"] == ["exp9_b1", "exp9_b9"]


def test_first_draft_with_nothing_grounded_raises_writer_output_error(first_draft_state, fake_llm):
    fake_llm.reply = resume_out(["exp9_b1"], INVENTED)
    with pytest.raises(WriterOutputError, match="exp9_b1"):
        run(first_draft_state)
    assert len(fake_llm.calls) == 2


def test_repair_still_invented_after_retry_keeps_the_previous_draft(sample_profile, sample_draft, fake_llm):
    critique = make_failing_critique(sample_draft)
    fake_llm.reply = DeltaRepairOutput(repaired_bullets=[
        RepairedBullet(bullet_id="role_0_b_1", text="Invented again.", source_ids=["exp9_b9"]),
    ])
    state = {"profile": sample_profile, "job": {}, "gap": {}, "round": 2,
             "critique": None, "last_critique": critique, "draft": sample_draft}

    result = run(state)

    assert [c["schema"] for c in fake_llm.calls] == [DeltaRepairOutput, DeltaRepairOutput]
    assert "exp9_b9" in fake_llm.calls[1]["user"]
    assert result["draft"] == sample_draft                       # version unchanged
    event = result["events"][0]
    assert event["status"] == "failed"
    assert event["data"]["fallback"] == "kept_previous"


def test_retry_count_comes_from_config(first_draft_state, fake_llm, monkeypatch):
    monkeypatch.setattr("agents.writer.agent.MAX_VALIDATION_RETRIES", 0)
    fake_llm.reply = resume_out(["exp1_b1"], GOOD, INVENTED)
    run(first_draft_state)
    assert len(fake_llm.calls) == 1


def texts_of(draft: TailoredResume) -> list[str]:
    return [b.text for _, b in draft.bullet_items()[1:]]


def make_failing_critique(draft: TailoredResume) -> Critique:
    return Critique(
        match_score=60.0, score_breakdown={"must": 0.6},
        claim_checks=[ClaimCheck(bullet_text=draft.experience[0].bullets[1].text,
                                 verdict="unsupported", reason="Not in the CV.")],
        feedback=["Fix bullet 2."], passed=False,
    )


def test_llm_client_uses_writer_config_and_core_llm(monkeypatch):
    """agents/writer/llm_client.py goes through core.llm.structured_call with configs/settings.yaml."""
    from agents.writer import llm_client
    from config import model_ids, model_settings

    seen = {}

    def fake_core_call(schema, system, user, **kwargs):
        seen.update(kwargs, schema=schema)
        return "ok"

    monkeypatch.setattr("core.llm.structured_call", fake_core_call)
    assert llm_client.structured_call(WriterResumeOut, "sys", "user") == "ok"

    cfg = model_settings("writer")
    assert seen["schema"] is WriterResumeOut
    assert seen["models"] == model_ids(cfg)
    assert seen["max_tokens"] == cfg["max_completion_tokens"] and seen["fallback_on"] == "transient"
    assert seen["temperature"] == cfg["temperature"]
    assert seen["agent"] == "writer"


# ==============================================================================
# 5. Document Export & PDF Conversion Tests
# ==============================================================================


def test_convert_docx_to_pdf_missing_binary(tmp_path):
    """Raises FileNotFoundError when LibreOffice is not installed/found."""
    dummy_docx = tmp_path / "test.docx"
    dummy_docx.write_bytes(b"PK0304")

    with (
        patch("tools.docx_export.find_libreoffice_binary", return_value=None),
        pytest.raises(FileNotFoundError, match="LibreOffice headless binary"),
    ):
        convert_docx_to_pdf(dummy_docx, output_dir=tmp_path)


def test_convert_docx_to_pdf_called_process_error(tmp_path):
    """Captures subprocess.CalledProcessError and raises RuntimeError with diagnostics."""
    dummy_docx = tmp_path / "test.docx"
    dummy_docx.write_bytes(b"PK0304")

    def mock_subprocess_error(cmd, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=cmd,
            output="Error output",
            stderr="LibreOffice crash: font configuration error",
        )

    with (
        patch(
            "tools.docx_export.find_libreoffice_binary",
            return_value="/usr/bin/libreoffice",
        ),
        patch("subprocess.run", side_effect=mock_subprocess_error),
        pytest.raises(RuntimeError, match="LibreOffice crash"),
    ):
        convert_docx_to_pdf(dummy_docx, output_dir=tmp_path)


def test_convert_docx_to_pdf_successful_invocation(tmp_path):
    """Verifies headless CLI command execution and return path."""
    dummy_docx = tmp_path / "test.docx"
    dummy_docx.write_bytes(b"PK0304")
    expected_pdf = tmp_path / "test.pdf"

    def mock_subprocess_run(cmd, **kwargs):
        expected_pdf.write_bytes(b"%PDF-1.4 mock")
        res = MagicMock()
        res.returncode = 0
        res.stdout = "Converted test.docx -> test.pdf"
        res.stderr = ""
        return res

    with (
        patch(
            "tools.docx_export.find_libreoffice_binary",
            return_value="/usr/bin/libreoffice",
        ),
        patch("subprocess.run", side_effect=mock_subprocess_run) as mock_run,
    ):
        pdf_path = convert_docx_to_pdf(dummy_docx, output_dir=tmp_path)
        assert pdf_path == expected_pdf
        assert pdf_path.exists()
        mock_run.assert_called_once()
        cmd_args = mock_run.call_args[0][0]
        assert cmd_args[0] == "/usr/bin/libreoffice"
        assert "--headless" in cmd_args
        assert "--convert-to" in cmd_args
        assert "pdf" in cmd_args


# ==============================================================================
# Token budget: compact prompt inputs, no repair of claims nobody read
# ==============================================================================


def test_compact_profile_keeps_ids_and_facts_but_drops_noise(sample_profile):
    from agents.writer.agent import compact_profile, extract_profile_facts

    compact = compact_profile(sample_profile)
    text = str(compact)
    assert "esco_id" not in text and "evidence_ids" not in text and "parse_confidence" not in text
    for fact_id in extract_profile_facts(sample_profile):           # every citable id is still there
        assert f"'{fact_id}'" in text
    first = sample_profile.experiences[0]
    assert compact["experiences"][0]["bullets"][0] == {"id": first.bullets[0].id, "text": first.bullets[0].text}
    assert len(str(compact)) < len(str(sample_profile.model_dump()))


def test_compact_job_splits_skill_names_by_importance(sample_job):
    from agents.writer.agent import compact_job

    job = compact_job(sample_job)
    musts = [r.label or r.raw for r in sample_job.requirements if r.importance == "must"]
    assert job["title"] == sample_job.title and job["required_skills"] == musts
    assert "esco_id" not in str(job)


def test_initial_prompt_lists_skill_names_not_dict_dumps(first_draft_state, fake_llm):
    fake_llm.reply = resume_out(["exp1_b1"], ("Built models.", ["exp1_b1"]))
    run(first_draft_state)
    user = fake_llm.calls[0]["user"]
    assert "'importance'" not in user and "esco_id" not in user and "parse_confidence" not in user


def test_claims_the_critic_could_not_verify_are_not_repaired(sample_profile, sample_draft, fake_llm):
    from agents.critic.agent import NOT_VERIFIED

    critique = Critique(
        match_score=60.0, score_breakdown={}, feedback=[], passed=False,
        claim_checks=[ClaimCheck(bullet_text=sample_draft.summary.text, verdict="partial", reason=NOT_VERIFIED)],
    )
    state = {"profile": sample_profile, "job": {}, "gap": {}, "round": 2, "critique": None,
             "last_critique": critique, "draft": sample_draft}
    result = run(state)
    assert fake_llm.calls == []                                     # nothing actionable: no LLM call
    assert result["draft"].summary == sample_draft.summary


# ==============================================================================
# 6. Assembly: the LLM writes bullets, code copies every header fact from the profile
# ==============================================================================


@pytest.fixture
def rich_profile(sample_profile) -> CandidateProfile:
    """Two roles, projects with tech stack and links, skill categories and a dated certification."""
    from schemas.profile import Bullet, Certification, Experience

    second_role = Experience(
        id="exp2", title="AI Technical Instructor", organization="GDG on Campus", start="2026-09", end=None,
        bullets=[Bullet(id="exp2_b1", text="Deliver AI training sessions from foundations to advanced topics.")],
    )
    projects = [
        sample_profile.projects[0].model_copy(update={
            "tech_stack": ["Python", "PyTorch", "FastAPI"],
            "links": ["GitHub: https://github.com/example/sentiment"],
        }),
        sample_profile.projects[1],
    ]
    skills = [s.model_copy(update={"category": "Programming" if s.raw in ("Python", "SQL") else "ML & Data"})
              for s in sample_profile.skills]
    return sample_profile.model_copy(update={
        "experiences": [*sample_profile.experiences, second_role],
        "projects": projects,
        "skills": skills,
        "certifications": [Certification(name="Machine Learning", issuer="NVIDIA", date="2025-08")],
    })


def writer_answer(experience: list[tuple[str, list[tuple[str, list[str]]]]],
                  projects: list[tuple[str, list[tuple[str, list[str]]]]]) -> WriterResumeOut:
    def entries(items):
        return [WriterEntryOut(entry_id=entry_id, bullets=[WriterBulletOut(text=t, source_ids=ids) for t, ids in bullets])
                for entry_id, bullets in items]
    return WriterResumeOut(
        summary=WriterBulletOut(text="Data scientist building NLP models.", source_ids=["exp1_b1"]),
        experience=entries(experience), projects=entries(projects),
    )


def test_headers_skills_and_certifications_come_from_the_profile(rich_profile):
    out = writer_answer([("exp1", [("Analyzed 2 million transactions.", ["exp1_b1"])])],
                        [("proj1", [("Fine-tuned BERT on Arabic reviews.", ["proj1_b1"])])])
    draft = assemble_resume(out, rich_profile)

    role = draft.experience[0]
    assert (role.source_id, role.title, role.organization, role.date_range) == (
        "exp1", "Data Science Intern", "Fawry", "Jul 2025 – Sep 2025")
    project = draft.projects[0]
    assert project.tech_stack == ["Python", "PyTorch", "FastAPI"]
    assert project.links == ["GitHub: https://github.com/example/sentiment"]
    assert project.organization == "Graduation project" and project.date_range is None
    assert [(g.category, g.skills[:2]) for g in draft.technical_skills] == [
        ("Programming", ["Python", "SQL"]), ("ML & Data", ["Pandas", "Scikit-learn"])]
    assert [(c.name, c.issuer, c.date) for c in draft.certifications] == [("Machine Learning", "NVIDIA", "2025-08")]
    assert draft.education == rich_profile.education and draft.headline == rich_profile.headline


def test_every_role_is_kept_in_cv_order_and_a_skipped_role_keeps_its_own_bullets(rich_profile):
    out = writer_answer([("exp1", [("Analyzed 2 million transactions.", ["exp1_b1"])])], [])
    draft = assemble_resume(out, rich_profile)
    assert [r.source_id for r in draft.experience] == ["exp1", "exp2"]
    assert draft.experience[1].date_range == "Sep 2026 – Present"
    assert [(b.text, b.source_ids) for b in draft.experience[1].bullets] == [
        ("Deliver AI training sessions from foundations to advanced topics.", ["exp2_b1"])]


def test_projects_follow_the_writers_choice_and_order(rich_profile):
    out = writer_answer([], [
        ("proj2", [("Built a recommender with Scikit-learn.", ["proj2_b1"])]),
        ("proj2", [("Duplicate entry.", ["proj2_b1"])]),
        ("proj1", []),                                   # no bullets: left out
    ])
    draft = assemble_resume(out, rich_profile)
    assert [p.source_id for p in draft.projects] == ["proj2"]
    assert draft.projects[0].bullets[0].text == "Built a recommender with Scikit-learn."


def test_unknown_entry_id_is_retried_with_the_valid_ids(first_draft_state, fake_llm):
    bad = writer_answer([("exp7", [("Analyzed 2 million transactions.", ["exp1_b1"])])], [])
    good = writer_answer([("exp1", [("Analyzed 2 million transactions.", ["exp1_b1"])])], [])
    fake_llm.replies = [bad, good]
    result = run(first_draft_state)
    retry = fake_llm.calls[1]["user"].split("CORRECTION")[1]
    assert "exp7" in retry and "exp1" in retry
    assert [r.source_id for r in result["draft"].experience] == ["exp1"]
    with pytest.raises(ValueError, match="Unknown entry_id"):
        assemble_resume(bad, first_draft_state["profile"])


@pytest.mark.parametrize("text, expected", [
    ("Accomplished AI Technical Instructor, delivered weekly AI sessions.", "Delivered weekly AI sessions."),
    ("accomplished Data Science Intern,   built a churn model.", "Built a churn model."),
    ("Built a churn model with Scikit-learn.", "Built a churn model with Scikit-learn."),
    ("Accomplished 3 releases on time.", "Accomplished 3 releases on time."),   # no lead-in comma: real content
])
def test_the_accomplished_lead_in_is_removed(text, expected):
    assert clean_bullet_text(text) == expected


def test_assembly_cleans_every_bullet(rich_profile):
    out = writer_answer([("exp1", [("Accomplished Data Science Intern, analyzed 2 million transactions.", ["exp1_b1"])])], [])
    assert assemble_resume(out, rich_profile).experience[0].bullets[0].text == "Analyzed 2 million transactions."


def test_drop_ungrounded_gives_an_emptied_role_its_own_bullets_back(sample_profile, sample_draft):
    from agents.writer.agent import drop_ungrounded

    invented = TailoredBullet(text="Led a team of 12 engineers.", source_ids=["exp9_b9"])
    bad = sample_draft.model_copy(update={
        "experience": [sample_draft.experience[0].model_copy(update={"bullets": [invented]})],
        "projects": [sample_draft.projects[0].model_copy(update={"bullets": [invented]}), sample_draft.projects[1]],
    })
    cleaned, dropped = drop_ungrounded(bad, sample_profile)
    assert dropped == 2
    assert [b.source_ids for b in cleaned.experience[0].bullets] == [["exp1_b1"], ["exp1_b2"], ["exp1_b3"]]
    assert [p.source_id for p in cleaned.projects] == ["proj2"]


def test_compact_profile_sends_the_tech_stack_but_not_the_links(rich_profile):
    from agents.writer.agent import compact_profile

    project = compact_profile(rich_profile)["projects"][0]
    assert project["tech_stack"] == ["Python", "PyTorch", "FastAPI"] and "links" not in project
