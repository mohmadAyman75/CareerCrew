"""Executive, ATS-friendly CV export (.docx) and headless PDF conversion.

Template (one column, real text, no tables or text boxes, so ATS parsers read it in order):
    Name            26pt bold #1A5276, centered
    Subtitle        the profile headline, 11.5pt, centered
    Contact bar     9pt #555555, centered, #1A5276 bottom border
    Section header  12pt bold #1A5276, upper case, #1A5276 bottom border
    Entry header    10.5pt bold title (+ organization), date right-aligned at a 10080-twip tab, 9pt #555555
    Tech stack      9pt #4F81BD          Bullets   9pt #1C1C1C, 0.22in left indent
Arial throughout. Section order: Summary, Technical Skills, Experience, Projects, Education,
Certifications & Licenses; an empty section is left out.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor, Twips

from schemas.resume import TailoredBullet, TailoredResume
from tools.dates import DASH, format_date, format_date_range
from tools.pii import ContactBlock

logger = logging.getLogger(__name__)

# ---------------- template ----------------
FONT = "Arial"
PRIMARY = "1A5276"          # name, section headers, rules
MUTED = "555555"            # contact bar, dates, links
BODY = "1C1C1C"             # body text and bullets
TECH = "4F81BD"             # project tech stack
NAME_SIZE, SUBTITLE_SIZE, CONTACT_SIZE = 26, 11.5, 9
SECTION_SIZE, ENTRY_SIZE, DATE_SIZE, BODY_SIZE = 12, 10.5, 9, 9
SUMMARY_SIZE = 9.5
DATE_TAB_TWIPS = 10080      # = 7in: the right edge of the text with 0.75in side margins
SIDE_MARGIN, TOP_MARGIN = Inches(0.75), Inches(0.6)
BULLET_INDENT, BULLET_HANG = Inches(0.22), Inches(0.14)

SECTION_TITLES = {
    "summary": "Professional Summary",
    "skills": "Technical Skills",
    "experience": "Professional Experience",
    "projects": "Projects",
    "education": "Education",
    "certifications": "Certifications & Licenses",
}
_URL_RE = re.compile(r"https?://\S+|(?:www\.|github\.com/|linkedin\.com/)\S+", re.IGNORECASE)


def _rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def _set_font(run, name: str, size: float, color: str, *, bold: bool = False, italic: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = _rgb(color)
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), name)


def _add_run(paragraph, text: str, size: float, color: str = BODY, font: str = FONT, **style):
    run = paragraph.add_run(text)
    _set_font(run, font, size, color, **style)
    return run


def _bottom_border(paragraph, color: str = PRIMARY, size: str = "8", space: str = "2") -> None:
    p_pr = paragraph._element.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for key, value in (("w:val", "single"), ("w:sz", size), ("w:space", space), ("w:color", color)):
        bottom.set(qn(key), value)
    borders.append(bottom)
    p_pr.append(borders)


def _spacing(paragraph, before: float = 0, after: float = 0, line: float | None = None) -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before, fmt.space_after = Pt(before), Pt(after)
    if line is not None:
        fmt.line_spacing = line


def _add_hyperlink(paragraph, url: str, text: str, size: float, color: str, font: str) -> None:
    """A clickable link run (python-docx has no public API for it)."""
    target = url if url.lower().startswith("http") else f"https://{url}"
    r_id = paragraph.part.relate_to(target, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(key), font)
    props.append(fonts)
    for tag, value in (("w:color", color), ("w:sz", str(int(size * 2)))):
        element = OxmlElement(tag)
        element.set(qn("w:val"), value)
        props.append(element)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(underline)
    run.append(props)
    text_node = OxmlElement("w:t")
    text_node.text = text
    text_node.set(qn("xml:space"), "preserve")
    run.append(text_node)
    link.append(run)
    paragraph._p.append(link)


def _add_text_with_links(paragraph, text: str, size: float, color: str, font: str) -> None:
    position = 0
    for match in _URL_RE.finditer(text):
        if match.start() > position:
            _add_run(paragraph, text[position:match.start()], size, color, font)
        _add_hyperlink(paragraph, match.group(0), match.group(0), size, color, font)
        position = match.end()
    if position < len(text):
        _add_run(paragraph, text[position:], size, color, font)


def _setup_document(font: str) -> docx.Document:
    doc = docx.Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = SIDE_MARGIN
        section.top_margin = section.bottom_margin = TOP_MARGIN
    for style_name in ("Normal", "List Bullet"):
        style = doc.styles[style_name]
        style.font.name = font
        style.font.size = Pt(BODY_SIZE)
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), font)
    return doc


def _header(doc, resume: TailoredResume, meta: dict[str, Any], font: str) -> None:
    name = doc.add_paragraph()
    name.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _spacing(name, after=2)
    _add_run(name, meta.get("name") or "CANDIDATE NAME", NAME_SIZE, PRIMARY, font, bold=True)

    if resume.headline:
        subtitle = doc.add_paragraph()
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(subtitle, after=2)
        _add_run(subtitle, resume.headline, SUBTITLE_SIZE, BODY, font)

    parts = [meta.get(key) for key in ("email", "phone", "location", "linkedin")]
    contact = doc.add_paragraph()
    contact.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _spacing(contact, after=6)
    _add_run(contact, "  |  ".join(part for part in parts if part), CONTACT_SIZE, MUTED, font)
    _bottom_border(contact, PRIMARY, size="12", space="4")


def _section(doc, key: str, font: str) -> None:
    heading = doc.add_paragraph()
    _spacing(heading, before=10, after=4)
    heading.paragraph_format.keep_with_next = True
    _add_run(heading, SECTION_TITLES[key].upper(), SECTION_SIZE, PRIMARY, font, bold=True)
    _bottom_border(heading, PRIMARY)


def _entry_header(doc, title: str, detail: str | None, date: str | None, font: str, before: float = 4):
    """Bold title (+ regular " – detail") on the left, the date at the right tab stop."""
    paragraph = doc.add_paragraph()
    _spacing(paragraph, before=before, after=1)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.tab_stops.add_tab_stop(Twips(DATE_TAB_TWIPS), WD_TAB_ALIGNMENT.RIGHT)
    _add_run(paragraph, title, ENTRY_SIZE, BODY, font, bold=True)
    if detail:
        _add_run(paragraph, f" {DASH} {detail}", ENTRY_SIZE, BODY, font)
    if date:
        _add_run(paragraph, f"\t{date}", DATE_SIZE, MUTED, font)
    return paragraph


def _bullet(doc, bullet: TailoredBullet, font: str, include_source_tags: bool) -> None:
    paragraph = doc.add_paragraph(style="List Bullet")
    fmt = paragraph.paragraph_format
    fmt.left_indent, fmt.first_line_indent = BULLET_INDENT, -BULLET_HANG
    _spacing(paragraph, after=1, line=1.1)
    _add_run(paragraph, bullet.text, BODY_SIZE, BODY, font)
    if include_source_tags and bullet.source_ids:
        _add_run(paragraph, f" [src: {', '.join(bullet.source_ids)}]", 7, MUTED, font, italic=True)


def _small_line(doc, text: str, color: str, font: str, links: bool = False) -> None:
    paragraph = doc.add_paragraph()
    _spacing(paragraph, after=1)
    if links:
        _add_text_with_links(paragraph, text, BODY_SIZE, color, font)
    else:
        _add_run(paragraph, text, BODY_SIZE, color, font)


def contact_meta(contact: ContactBlock) -> dict[str, str | None]:
    """The header fields (profile_meta) from the locally kept contact block: first email/phone, all links."""
    return {
        "name": contact.name,
        "email": contact.emails[0] if contact.emails else None,
        "phone": contact.phones[0] if contact.phones else None,
        "location": contact.address,
        "linkedin": " | ".join(contact.links) or None,
    }


def generate_resume_docx(
    resume: TailoredResume,
    output_path: str | Path,
    profile_meta: dict[str, Any] | None = None,
    include_source_tags: bool = False,
    font_name: str = FONT,
) -> Path:
    """Export a TailoredResume to an executive, ATS-friendly .docx (see the module docstring).

    profile_meta: the contact header {name, email, phone, location, linkedin}, kept locally;
    it never comes from an LLM.
    """
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    doc = _setup_document(font_name)
    _header(doc, resume, profile_meta or {}, font_name)

    if resume.summary.text.strip():
        _section(doc, "summary", font_name)
        paragraph = doc.add_paragraph()
        _spacing(paragraph, after=2, line=1.15)
        _add_run(paragraph, resume.summary.text, SUMMARY_SIZE, BODY, font_name)
        if include_source_tags:
            _add_run(paragraph, f" [src: {', '.join(resume.summary.source_ids)}]", 7, MUTED, font_name, italic=True)

    if resume.technical_skills:
        _section(doc, "skills", font_name)
        for group in resume.technical_skills:
            paragraph = doc.add_paragraph()
            _spacing(paragraph, after=1, line=1.1)
            if group.category:
                _add_run(paragraph, f"{group.category}: ", BODY_SIZE, BODY, font_name, bold=True)
            _add_run(paragraph, ", ".join(group.skills), BODY_SIZE, BODY, font_name)

    if resume.experience:
        _section(doc, "experience", font_name)
        for role in resume.experience:
            _entry_header(doc, role.title, role.organization, role.date_range, font_name)
            for bullet in role.bullets:
                _bullet(doc, bullet, font_name, include_source_tags)

    if resume.projects:
        _section(doc, "projects", font_name)
        for project in resume.projects:
            _entry_header(doc, project.title, project.organization, project.date_range, font_name)
            if project.tech_stack:
                _small_line(doc, ", ".join(project.tech_stack), TECH, font_name)
            for bullet in project.bullets:
                _bullet(doc, bullet, font_name, include_source_tags)
            if project.links:
                _small_line(doc, "  |  ".join(project.links), MUTED, font_name, links=True)

    if resume.education:
        _section(doc, "education", font_name)
        for education in resume.education:
            _entry_header(doc, education.degree, education.institution,
                          format_date_range(education.start, education.end), font_name)

    if resume.certifications:
        _section(doc, "certifications", font_name)
        for cert in resume.certifications:
            _entry_header(doc, cert.name, cert.issuer, format_date(cert.date), font_name, before=1)

    doc.save(str(out_file))
    return out_file


# Backwards compatibility alias
export_to_docx = generate_resume_docx


def find_libreoffice_binary() -> str | None:
    """Find available LibreOffice or soffice executable across platforms."""
    candidates = [
        "libreoffice",
        "soffice",
        "/usr/bin/libreoffice",
        "/usr/bin/soffice",
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ]
    for candidate in candidates:
        if shutil.which(candidate) or (
            os.path.isfile(candidate) and os.access(candidate, os.X_OK)
        ):
            return candidate
    return None


def convert_docx_to_pdf(
    docx_path: str | Path,
    output_dir: str | Path | None = None,
    timeout_seconds: int = 45,
) -> Path:
    """Convert a DOCX file to PDF using headless LibreOffice."""
    in_file = Path(docx_path).resolve()
    if not in_file.exists():
        raise FileNotFoundError(f"Input DOCX file not found: {in_file}")

    target_dir = Path(output_dir).resolve() if output_dir else in_file.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    expected_pdf = target_dir / f"{in_file.stem}.pdf"

    lo_bin = find_libreoffice_binary()
    if not lo_bin:
        msg = (
            "LibreOffice headless binary ('libreoffice' or 'soffice') "
            "was not found on PATH or common installation paths."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    cmd = [
        lo_bin,
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(target_dir),
        str(in_file),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr_msg = exc.stderr.strip() if exc.stderr else "No stderr output"
        stdout_msg = exc.stdout.strip() if exc.stdout else "No stdout output"
        msg = (
            f"LibreOffice headless conversion failed with exit code {exc.returncode}.\n"
            f"STDOUT: {stdout_msg}\n"
            f"STDERR: {stderr_msg}"
        )
        logger.error(msg)
        raise RuntimeError(msg) from exc
    except subprocess.TimeoutExpired as exc:
        msg = f"Headless PDF conversion timed out after {timeout_seconds} seconds."
        logger.error(msg)
        raise RuntimeError(msg) from exc

    if not expected_pdf.exists():
        msg = (
            f"LibreOffice conversion completed (output: {result.stdout.strip()}) "
            f"but expected PDF was not found at {expected_pdf}"
        )
        logger.error(msg)
        raise RuntimeError(msg)

    return expected_pdf
