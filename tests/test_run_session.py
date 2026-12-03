"""Tests for the tailored-CV export of scripts/run_session.py (no LLM, no LibreOffice needed)."""

import docx

from scripts import run_session
from tests.helpers import make_draft
from tools.pii import ContactBlock

CONTACT = ContactBlock(name="Sara Example", emails=["sara@example.com", "old@example.com"],
                       phones=["+20 100 000 0000"], address="Cairo, Egypt",
                       links=["linkedin.com/in/sara-example", "github.com/sara-example"])


def paragraphs(path) -> list[str]:
    return [p.text for p in docx.Document(str(path)).paragraphs]


def test_contact_header_uses_the_local_contact_block():
    assert run_session.contact_header(CONTACT) == {
        "name": "Sara Example", "email": "sara@example.com", "phone": "+20 100 000 0000",
        "location": "Cairo, Egypt", "linkedin": "linkedin.com/in/sara-example | github.com/sara-example",
    }
    empty = run_session.contact_header(ContactBlock())
    assert all(value is None for value in empty.values())


def test_export_writes_the_docx_with_the_contact_header(tmp_path):
    draft = make_draft()
    [path] = run_session.export_draft(draft, CONTACT, tmp_path, pdf=False, stamp="test")
    assert path == (tmp_path / "tailored_cv_test.docx").resolve() and path.exists()
    text = paragraphs(path)
    assert text[0] == "Sara Example"
    assert text[1] == draft.headline
    assert text[2].split("  |  ")[:3] == ["sara@example.com", "+20 100 000 0000", "Cairo, Egypt"]
    assert draft.summary.text in text


def test_missing_libreoffice_keeps_the_docx(tmp_path, monkeypatch, capsys):
    def no_libreoffice(_path):
        raise FileNotFoundError("LibreOffice headless binary was not found")

    monkeypatch.setattr(run_session, "convert_docx_to_pdf", no_libreoffice)
    saved = run_session.export_draft(make_draft(), CONTACT, tmp_path, pdf=True, stamp="test")
    assert [p.suffix for p in saved] == [".docx"]
    assert "PDF skipped" in capsys.readouterr().out


def test_pdf_is_listed_when_conversion_works(tmp_path, monkeypatch):
    monkeypatch.setattr(run_session, "convert_docx_to_pdf", lambda path: path.with_suffix(".pdf"))
    saved = run_session.export_draft(make_draft(), CONTACT, tmp_path, pdf=True, stamp="test")
    assert [p.suffix for p in saved] == [".docx", ".pdf"]
