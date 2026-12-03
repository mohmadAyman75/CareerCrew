"""Tests for tools/docx_export.py: the executive ATS template, checked by reading the .docx back."""

import docx
import pytest
from docx.shared import Inches, Pt, RGBColor, Twips

from schemas.profile import Certification
from schemas.resume import SkillGroup
from tests.helpers import make_draft
from tools.docx_export import DATE_TAB_TWIPS, contact_meta, export_to_docx, generate_resume_docx
from tools.pii import ContactBlock

META = {"name": "Sara Example", "email": "sara@example.com", "phone": "+20 100 000 0000",
        "location": "Cairo, Egypt", "linkedin": "linkedin.com/in/sara-example"}
PRIMARY, MUTED, BODY, TECH = (RGBColor.from_string(c) for c in ("1A5276", "555555", "1C1C1C", "4F81BD"))


def rich_draft():
    draft = make_draft()
    projects = [draft.projects[0].model_copy(update={
        "tech_stack": ["Python", "PyTorch", "FastAPI"],
        "links": ["GitHub: https://github.com/example/sentiment", "LinkedIn: View Post"],
    }), draft.projects[1]]
    return draft.model_copy(update={
        "projects": projects,
        "technical_skills": [SkillGroup(category="Programming", skills=["Python", "SQL"]),
                             SkillGroup(category="ML & Data", skills=["PyTorch", "Pandas"])],
        "certifications": [Certification(name="Machine Learning", issuer="NVIDIA", date="2025-08")],
    })


@pytest.fixture
def document(tmp_path):
    path = generate_resume_docx(rich_draft(), tmp_path / "cv.docx", profile_meta=META)
    return docx.Document(str(path))


def paragraph_with(doc, text: str):
    return next(p for p in doc.paragraphs if text in p.text)


def has_bottom_border(paragraph, color: str) -> bool:
    return f'w:color="{color}"' in paragraph._p.xml and "<w:bottom" in paragraph._p.xml


def test_header_name_subtitle_and_contact_bar(document):
    name, subtitle, contact = document.paragraphs[:3]
    run = name.runs[0]
    assert name.text == "Sara Example"
    assert (run.font.name, run.font.size, run.font.bold, run.font.color.rgb) == ("Arial", Pt(26), True, PRIMARY)
    assert subtitle.text == "Junior Data Scientist" and subtitle.runs[0].font.size == Pt(11.5)
    assert contact.text == "sara@example.com  |  +20 100 000 0000  |  Cairo, Egypt  |  linkedin.com/in/sara-example"
    assert (contact.runs[0].font.size, contact.runs[0].font.color.rgb) == (Pt(9), MUTED)
    assert has_bottom_border(contact, "1A5276")
    assert all(p.alignment == 1 for p in (name, subtitle, contact))          # centered


def test_sections_come_in_order_with_styled_headers(document):
    titles = ["PROFESSIONAL SUMMARY", "TECHNICAL SKILLS", "PROFESSIONAL EXPERIENCE", "PROJECTS",
              "EDUCATION", "CERTIFICATIONS & LICENSES"]
    found = [p.text for p in document.paragraphs if p.text in titles]
    assert found == titles
    for title in titles:
        heading = paragraph_with(document, title)
        run = heading.runs[0]
        assert (run.font.size, run.font.bold, run.font.color.rgb) == (Pt(12), True, PRIMARY)
        assert has_bottom_border(heading, "1A5276")


def test_arial_everywhere(document):
    assert document.styles["Normal"].font.name == "Arial"
    fonts = {run.font.name for p in document.paragraphs for run in p.runs}
    assert fonts == {"Arial"}


def test_bullets_sit_under_their_own_role_with_the_date_at_the_right_tab(document):
    texts = [p.text for p in document.paragraphs]
    header = paragraph_with(document, "Data Science Intern")
    assert header.text == "Data Science Intern – Fawry\tJul 2025 – Sep 2025"
    title, organization, date = header.runs
    assert (title.font.size, title.font.bold) == (Pt(10.5), True) and not organization.font.bold
    assert (date.font.size, date.font.color.rgb) == (Pt(9), MUTED)
    stop = header.paragraph_format.tab_stops[0]
    assert stop.position == Twips(DATE_TAB_TWIPS) and DATE_TAB_TWIPS == 10080 and stop.alignment == 2   # right
    start = texts.index(header.text)
    role_bullets = [b.text for b in make_draft().experience[0].bullets]
    assert texts[start + 1:start + 4] == role_bullets
    assert not any(t.startswith("Accomplished") for t in texts)


def test_bullet_style_and_indent(document):
    bullet = paragraph_with(document, "Analyzed 2 million payment transactions")
    assert bullet.style.name == "List Bullet"
    # Word stores indents in whole twips: 0.22in is saved as 317 twips
    assert abs(bullet.paragraph_format.left_indent - Inches(0.22)) < Twips(1)
    run = bullet.runs[0]
    assert (run.font.size, run.font.color.rgb) == (Pt(9), BODY)


def test_project_has_tech_stack_then_bullets_then_clickable_links(document):
    texts = [p.text for p in document.paragraphs]
    start = texts.index("Arabic Review Sentiment Classifier – Graduation project")
    tech = document.paragraphs[start + 1]
    assert tech.text == "Python, PyTorch, FastAPI"
    assert (tech.runs[0].font.size, tech.runs[0].font.color.rgb) == (Pt(9), TECH)
    assert texts[start + 2].startswith("Fine-tuned BERT")
    links = document.paragraphs[start + 4]
    assert "GitHub: https://github.com/example/sentiment" in links.text and "LinkedIn: View Post" in links.text
    assert "<w:hyperlink" in links._p.xml
    targets = [rel.target_ref for rel in document.part.rels.values() if rel.is_external]
    assert "https://github.com/example/sentiment" in targets


def test_skill_groups_and_dated_certifications(document):
    skills = paragraph_with(document, "Programming:")
    assert skills.text == "Programming: Python, SQL" and skills.runs[0].font.bold
    assert paragraph_with(document, "ML & Data:").text == "ML & Data: PyTorch, Pandas"
    cert = paragraph_with(document, "Machine Learning – NVIDIA")
    assert cert.text == "Machine Learning – NVIDIA\tAug 2025"
    assert cert.runs[0].font.bold and cert.runs[0].font.size == Pt(10.5)
    assert paragraph_with(document, "B.Sc. Computer Science").text == "B.Sc. Computer Science – Cairo University\t2021 – 2025"


def test_page_margins_put_the_tab_stop_at_the_right_edge(document):
    section = document.sections[0]
    text_width = section.page_width - section.left_margin - section.right_margin
    assert text_width == Twips(DATE_TAB_TWIPS)


def test_empty_sections_are_left_out_and_source_tags_are_optional(tmp_path):
    draft = make_draft().model_copy(update={"projects": [], "certifications": [], "technical_skills": []})
    path = export_to_docx(draft, tmp_path / "sparse.docx", profile_meta=None, include_source_tags=True)
    texts = [p.text for p in docx.Document(str(path)).paragraphs]
    assert "PROJECTS" not in texts and "CERTIFICATIONS & LICENSES" not in texts and "TECHNICAL SKILLS" not in texts
    assert texts[0] == "CANDIDATE NAME"
    assert any("[src: exp1_b1]" in t for t in texts)


def test_contact_meta_builds_the_header_from_the_local_contact_block():
    contact = ContactBlock(name="Sara Example", emails=["sara@example.com", "old@example.com"],
                           phones=["+20 100 000 0000"], address="Cairo, Egypt",
                           links=["linkedin.com/in/sara", "github.com/sara"])
    assert contact_meta(contact) == {
        "name": "Sara Example", "email": "sara@example.com", "phone": "+20 100 000 0000",
        "location": "Cairo, Egypt", "linkedin": "linkedin.com/in/sara | github.com/sara",
    }
    assert set(contact_meta(ContactBlock()).values()) == {None}
