"""Tests for tools/pii.py: contact block removal, fairness fields, redaction."""
from __future__ import annotations

import json

import pytest

from tests.profile.helpers import sample_raw

from tools.pii import ContactBlock, find_contact_tokens, redact_pii, remove_name, split_contact_block


def test_sample_cv_contact_block_is_split_off():
    clean, contact = split_contact_block(sample_raw())
    assert contact.name == "Omar Fathy Ibrahim"
    assert contact.emails == ["omar.fathy@example.com"]
    assert contact.phones == ["+20 100 123 4567"]
    assert contact.address == "Cairo, Egypt"
    assert contact.links == ["linkedin.com/in/omar-fathy-example", "github.com/omarfathy-example"]
    assert clean.splitlines()[0] == "Backend Engineer"  # headline survives
    for gone in ("Omar", "example.com", "+20", "Cairo, Egypt", "linkedin"):
        assert gone not in clean
    assert "Built FastAPI services" in clean  # content untouched
    assert find_contact_tokens(clean) == []


def test_fairness_fields_are_removed_and_their_values_never_stored():
    clean, contact = split_contact_block(sample_raw())
    for gone in ("12/05/1999", "Egyptian", "Completed", "Date of Birth", "Nationality"):
        assert gone not in clean
    assert contact.removed_sensitive == ["date of birth", "nationality", "military status"]
    stored = json.dumps(contact.to_dict())
    assert "1999" not in stored and "Egyptian" not in stored


def test_everything_on_one_header_line():
    clean, c = split_contact_block(
        "Ahmed Hassan | ahmed.h@mail.com | 01001234567 | Nasr City, Cairo\nData Analyst\n\nSKILLS\nSQL, Excel"
    )
    assert (c.name, c.emails, c.phones, c.address) == (
        "Ahmed Hassan", ["ahmed.h@mail.com"], ["01001234567"], "Nasr City, Cairo")
    assert clean.splitlines()[0] == "Data Analyst"


def test_labeled_contact_lines_and_inline_sensitive_parts():
    clean, c = split_contact_block(
        "Sara Mostafa\nEmail: sara@mail.com\nMobile: 0100-123-4567\nAddress: 12 Tahrir St, Dokki, Giza\n"
        "Age: 24 | Gender: Female | Nationality: Egyptian\nProduct Designer\n\nEXPERIENCE\nDesigner at X"
    )
    assert c.name == "Sara Mostafa" and c.phones == ["0100-123-4567"]
    assert c.address == "12 Tahrir St, Dokki, Giza"
    assert clean.startswith("Product Designer")
    assert "Female" not in clean and "Age" not in clean and "Mobile" not in clean


def test_years_and_plain_numbers_are_not_phones():
    text = ("Backend Engineer\n\nEXPERIENCE\nDev at X\n2018 - 2022\n2016 - 2018 - 2020\n"
            "- Processed 120000000 records and saved 1,200,000 EGP per year\n- Scored 3.75 / 4.00")
    clean, contact = split_contact_block(text)
    assert contact.phones == [] and clean.count("2018 - 2022") == 1
    assert "120000000" in clean and "2016 - 2018 - 2020" in clean


def test_national_id_number_is_removed_and_not_stored():
    clean, contact = split_contact_block("Mona Adel\nID 29901011234567\nQA Engineer\n\nSKILLS\nSelenium")
    assert "29901011234567" not in clean and contact.phones == []
    assert "29901011234567" not in json.dumps(contact.to_dict())


def test_profile_urls_are_removed_in_body_but_project_links_are_kept():
    text = ("Dev\n\nPROJECTS\nBot\n- Source: github.com/omar/job-bot\n- Profile https://linkedin.com/in/omar-x\n"
            "- Portfolio github.com/omar")
    clean, contact = split_contact_block(text)
    assert "github.com/omar/job-bot" in clean  # a repo is project content, not contact
    assert "linkedin.com/in/omar-x" not in clean and "github.com/omar\n" not in clean + "\n"
    assert "https://linkedin.com/in/omar-x" in contact.links


def test_name_repeated_in_page_footer_is_removed_everywhere():
    text = "Omar Fathy Ibrahim\nBackend Engineer\n\nSKILLS\nPython\n\nOmar Fathy Ibrahim - Page 2\nEDUCATION\nB.Sc."
    clean, _ = split_contact_block(text)
    assert "Omar" not in clean and "Page 2" in clean


def test_ordinary_bullets_are_not_mistaken_for_sensitive_labels():
    text = "Dev\n\nEXPERIENCE\nEngineer at X\n- Age-appropriate content filter built with Python\n- Sex-ed app backend"
    clean, contact = split_contact_block(text)
    assert "Age-appropriate content filter" in clean and "Sex-ed app" in clean
    assert contact.removed_sensitive == []


def test_title_lines_are_not_taken_for_a_name():
    _, contact = split_contact_block("Software Engineer\nSenior Backend Developer\n\nSKILLS\nPython")
    assert contact.name is None


@pytest.mark.parametrize("header", [
    "Mohmad Ayman AI Engineer",
    "MOHMAD AYMAN    AI ENGINEER",
    "Mohmad Ayman, AI Engineer",
    "Mohmad Ayman | AI Engineer",
    "Cairo, Egypt\nMohmad Ayman Machine Learning Engineer",
])
def test_name_and_job_title_on_one_line(header):
    clean, contact = split_contact_block(header + "\nme@mail.com\n\nSKILLS\nPython")
    assert contact.name.lower() == "mohmad ayman"
    assert "mohmad" not in clean.lower()
    assert "engineer" in clean.splitlines()[0].lower()   # the job title stays for the LLM


def test_a_place_before_a_comma_is_an_address_not_a_name():
    _, contact = split_contact_block("New Cairo, Egypt\nSara Ali\n\nSKILLS\nPython")
    assert (contact.name, contact.address) == ("Sara Ali", "New Cairo, Egypt")


def test_remove_name_drops_every_occurrence():
    text = "SARA ALI | Data Analyst\nSKILLS\nPython\nsara ali - Page 2"
    assert remove_name(text, "  Sara   Ali ") == "Data Analyst\nSKILLS\nPython\nPage 2"
    assert remove_name(text, "  ") == text


def test_redact_pii_for_logs():
    out = redact_pii("Mail omar@x.com or +20 100 123 4567, see https://github.com/omar. Omar Fathy",
                     names=("Omar Fathy",))
    assert out == "Mail [EMAIL] or [PHONE], see [URL]. [NAME]"


def test_find_contact_tokens_flags_leaks():
    assert find_contact_tokens("write to a@b.co") == ["email"]
    assert find_contact_tokens("call +20 100 123 4567") == ["phone"]
    assert find_contact_tokens("2018 - 2022 Python") == []


def test_contact_block_roundtrip(tmp_path):
    _, contact = split_contact_block(sample_raw())
    path = tmp_path / "s" / "contact.json"
    contact.save(path)
    assert ContactBlock.load(path) == contact
