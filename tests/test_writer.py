"""Unit tests for CareerCrew Resume Writer Agent and Document Export Tools."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from agents.fakes import load_fixture
from agents.writer.agent import (
    extract_profile_facts,
    run,
    validate_draft,
    validate_writer_output,
)
from agents.writer.llm_schemas import (
    DeltaRepairOutput,
    RepairedBullet,
    WriterBulletOut,
    WriterResumeOut,
    WriterSectionOut,
)
from schemas.critique import ClaimCheck, Critique
from schemas.job import GapReport, JobAnalysis
from schemas.profile import CandidateProfile
from schemas.resume import TailoredBullet, TailoredResume, TailoredSection
from tools.docx_export import (
    convert_docx_to_pdf,
    export_to_docx,
    generate_resume_docx,
)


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
        WriterSectionOut(title="Projects")  # type: ignore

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
    bad_section = TailoredSection.model_construct(
        title="Experience", bullets=[bad_bullet]
    )
    bad_draft = TailoredResume.model_construct(
        version=1, summary=sample_draft.summary, sections=[bad_section]
    )
    with pytest.raises(ValueError, match="empty source_ids"):
        validate_writer_output(bad_draft, sample_profile)


def test_validate_writer_output_empty_summary_source_ids(sample_draft, sample_profile):
    """Fails deterministically when summary has empty source_ids."""
    bad_summary = TailoredBullet.model_construct(
        text="Summary without sources.", source_ids=[]
    )
    bad_draft = TailoredResume.model_construct(
        version=1, summary=bad_summary, sections=sample_draft.sections
    )
    with pytest.raises(ValueError, match="empty source_ids"):
        validate_writer_output(bad_draft, sample_profile)


def test_validate_writer_output_hallucinated_id(sample_draft, sample_profile):
    """Fails deterministically when referencing an ungrounded hallucinated ID."""
    bad_bullet = TailoredBullet(
        text="Fabricated metric.", source_ids=["hallucinated_id_999"]
    )
    bad_section = TailoredSection(title="Experience", bullets=[bad_bullet])
    bad_draft = TailoredResume(
        version=1, summary=sample_draft.summary, sections=[bad_section]
    )
    with pytest.raises(
        ValueError, match="hallucinated source_id 'hallucinated_id_999'"
    ):
        validate_writer_output(bad_draft, sample_profile)


# ==============================================================================
# 3. Initial Draft Generation (Round 0)
# ==============================================================================


def test_run_initial_draft_round_0(
    sample_profile, sample_job, sample_gap, sample_draft
):
    """Round 0 generates initial draft and increments round to 1."""
    llm_out = WriterResumeOut(
        version=1,
        summary=WriterBulletOut(
            text=sample_draft.summary.text,
            source_ids=sample_draft.summary.source_ids,
        ),
        sections=[
            WriterSectionOut(
                title=s.title,
                bullets=[
                    WriterBulletOut(text=b.text, source_ids=b.source_ids)
                    for b in s.bullets
                ],
            )
            for s in sample_draft.sections
        ],
    )

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = llm_out
    mock_llm.with_structured_output.return_value = mock_structured

    state = {
        "profile": sample_profile,
        "job": sample_job,
        "gap": sample_gap,
        "round": 0,
        "llm": mock_llm,
    }

    result = run(state)

    assert result["round"] == 1
    assert isinstance(result["draft"], TailoredResume)
    assert result["draft"].summary.source_ids == sample_draft.summary.source_ids
    assert "events" in result
    mock_llm.with_structured_output.assert_called_once_with(
        WriterResumeOut, method="json_schema", strict=True
    )


# ==============================================================================
# 4. Delta-Repair Algorithm (Round > 0 with Critic Feedback)
# ==============================================================================


def test_delta_repair_bypasses_when_critique_passed(sample_profile, sample_draft):
    """When critique.passed is True, regeneration is bypassed and draft returns unchanged."""
    mock_llm = MagicMock()
    critique = Critique(**load_fixture("critique_pass"))

    state = {
        "profile": sample_profile,
        "job": {},
        "gap": {},
        "round": 1,
        "critique": critique,
        "draft": sample_draft,
        "llm": mock_llm,
    }

    result = run(state)

    mock_llm.with_structured_output.assert_not_called()
    assert result["round"] == 2
    assert result["draft"] == sample_draft


def test_run_delta_repair_preserves_supported_bullets(sample_profile, sample_draft):
    """Critic rejection isolates only flagged bullets and preserves supported bullets untouched."""
    original_supported_text = sample_draft.sections[0].bullets[0].text
    original_supported_ids = list(sample_draft.sections[0].bullets[0].source_ids)
    flagged_bullet_text = sample_draft.sections[0].bullets[1].text
    flagged_source_ids = list(sample_draft.sections[0].bullets[1].source_ids)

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
                bullet_id="sec_0_b_1",
                text="Built a Scikit-learn churn prediction model validated on the test set.",
                source_ids=flagged_source_ids,
            )
        ]
    )

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = repaired_output
    mock_llm.with_structured_output.return_value = mock_structured

    state = {
        "profile": sample_profile,
        "job": {},
        "gap": {},
        "round": 1,
        "critique": critique,
        "draft": sample_draft,
        "llm": mock_llm,
    }

    result = run(state)

    assert result["round"] == 2
    updated_draft = result["draft"]

    # 1. Supported bullet was NOT modified
    assert updated_draft.sections[0].bullets[0].text == original_supported_text
    assert updated_draft.sections[0].bullets[0].source_ids == original_supported_ids

    # 2. Flagged bullet was surgically repaired
    assert (
        updated_draft.sections[0].bullets[1].text
        == "Built a Scikit-learn churn prediction model validated on the test set."
    )
    assert updated_draft.sections[0].bullets[1].source_ids == flagged_source_ids


# ==============================================================================
# 5. Document Export & PDF Conversion Tests
# ==============================================================================


def test_generate_resume_docx_full(tmp_path, sample_draft):
    """Generates valid .docx file matching ATS specifications with full metadata."""
    out_docx = tmp_path / "tailored_resume.docx"
    profile_meta = {
        "name": "Alex Mercer",
        "email": "alex.mercer@example.com",
        "phone": "+1-555-0199",
        "location": "San Francisco, CA",
    }
    result_path = generate_resume_docx(
        resume=sample_draft,
        output_path=out_docx,
        profile_meta=profile_meta,
        include_source_tags=True,
    )

    assert result_path.exists()
    assert result_path.stat().st_size > 0

    import docx

    doc = docx.Document(str(result_path))
    headings = [p.text for p in doc.paragraphs if p.runs and p.runs[0].bold]
    assert "Alex Mercer" in headings[0]
    full_text = " ".join(p.text for p in doc.paragraphs)
    assert "EXPERIENCE" in full_text
    assert "[src: exp1_b1]" in full_text


def test_generate_resume_docx_missing_optional_fields(tmp_path, sample_draft):
    """Handles missing profile_meta cleanly."""
    out_docx = tmp_path / "sparse_resume.docx"
    result_path = export_to_docx(
        resume=sample_draft,
        output_path=out_docx,
        profile_meta=None,
        include_source_tags=False,
    )

    assert result_path.exists()
    assert result_path.stat().st_size > 0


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
