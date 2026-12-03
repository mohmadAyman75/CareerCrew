"""Tests for tools/document_parser.load_cv: PDF, DOCX and TXT CVs (no network)."""

import docx
import pytest

from tests.helpers import CV_TEXT
from tools.document_parser import load_cv


def test_pdf_cv_is_read_page_by_page():
    assert CV_TEXT.startswith("--- Page 1 ---")


def test_docx_cv_reads_paragraphs_then_table_cells(tmp_path):
    document = docx.Document()
    document.add_paragraph("Sara Example")
    document.add_paragraph("   ")
    document.add_paragraph("Data Analyst with 3 years of SQL")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Python"
    table.cell(0, 1).text = "Power BI"
    path = tmp_path / "cv.docx"
    document.save(str(path))

    assert load_cv(path).splitlines() == ["Sara Example", "Data Analyst with 3 years of SQL", "Python", "Power BI"]


def test_merged_table_cells_are_read_once(tmp_path):
    document = docx.Document()
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Skills"
    path = tmp_path / "cv.docx"
    document.save(str(path))
    assert load_cv(path) == "Skills"


def test_txt_cv(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("Plain text CV\nSQL, Python", encoding="utf-8")
    assert load_cv(path) == "Plain text CV\nSQL, Python"


def test_broken_docx_and_unknown_type_raise_value_error(tmp_path):
    broken = tmp_path / "cv.docx"
    broken.write_bytes(b"not a zip file")
    with pytest.raises(ValueError, match="DOCX"):
        load_cv(broken)
    other = tmp_path / "cv.odt"
    other.write_bytes(b"x")
    with pytest.raises(ValueError, match="must be"):
        load_cv(other)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cv(tmp_path / "missing.pdf")
