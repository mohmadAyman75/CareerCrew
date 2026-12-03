"""
document_parser.py

Reads the CV and the job description from files and returns plain text.

This file only READS. It does not decide if the text is good or bad.
That is the job of agents/supervisor/checks.py.
"""

from pathlib import Path
from zipfile import BadZipFile

import docx
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

CV_SUFFIXES = (".pdf", ".docx", ".txt")


def load_cv(cv_path: str | Path) -> str:
    """Read a CV (.pdf, .docx or .txt) and return its text. PDF text is split by page."""
    cv_path = Path(cv_path)

    # 1) The file must exist
    if not cv_path.exists():
        raise FileNotFoundError(f"CV file not found: {cv_path}")

    # 2) Only the formats we can read
    suffix = cv_path.suffix.lower()
    if suffix not in CV_SUFFIXES:
        raise ValueError(f"The CV must be a {', '.join(CV_SUFFIXES)} file, got: '{cv_path.suffix}'")
    if suffix == ".docx":
        return _load_docx(cv_path)
    if suffix == ".txt":
        return cv_path.read_text(encoding="utf-8", errors="replace")

    # 3) Open the PDF (a broken file raises PdfReadError)
    try:
        reader = PdfReader(cv_path)
    except PdfReadError as error:
        raise ValueError(f"Could not open the PDF, the file may be broken: {cv_path}") from error

    # 4) Extract the text of every page
    extracted_text = ""
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            extracted_text += f"--- Page {page_num} ---\n" + text + "\n"

    # If the PDF is a scanned image, extracted_text will be empty.
    # We do NOT raise here: checks.py will notice it and ask the user.
    return extracted_text


def _load_docx(cv_path: Path) -> str:
    """The text of a .docx CV: body paragraphs, then table cells (CV templates often use tables)."""
    try:
        document = docx.Document(str(cv_path))
    except (BadZipFile, PackageNotFoundError, KeyError, ValueError) as error:
        raise ValueError(f"Could not open the DOCX, the file may be broken: {cv_path}") from error

    lines = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells: list[str] = []
            for cell in row.cells:
                if cell.text.strip() and cell.text not in cells:    # merged cells repeat their text
                    cells.append(cell.text)
            lines.extend(cells)
    return "\n".join(line for line in lines if line.strip())


def load_job(job_path: str | Path) -> str:
    """Read the job description from a .txt file."""
    job_path = Path(job_path)

    if not job_path.exists():
        raise FileNotFoundError(f"Job file not found: {job_path}")

    if job_path.suffix.lower() != ".txt":
        raise ValueError(f"The job description must be a .txt file, got: '{job_path.suffix}'")

    return job_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    # Quick manual test. Run it from the project root:
    #   uv run python -m careercrew.tools.document_parser
    cv_text = load_cv("data/samples/synthetic_cv_01.pdf")
    job_text = load_job("data/samples/job_01.txt")

    print(cv_text[:500])
    print("-" * 40)
    print(job_text[:500])