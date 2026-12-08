"""PII protection for CVs.  Owner: Member 2.

Spec sections 7.5 and 14: the contact block (name, phone, email, address) never
reaches an LLM. ``split_contact_block`` removes it from the CV text and returns
it so it can be kept locally and put back only when the DOCX is exported.

Fairness (section 14): date of birth, age, gender, nationality, marital status,
religion, military status and ID numbers are also removed and are NOT stored,
so no agent can ever use them in a score or a prompt.

Everything here is deterministic regex logic (no LLM, no network).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tools.cv_sections import first_heading_line

# --------------------------------------------------------------------------- patterns

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s|,;<>()]+"
    r"|(?:linkedin\.com|github\.com|gitlab\.com|behance\.net|medium\.com)/[^\s|,;<>()]+",
    re.IGNORECASE,
)
_SITE_HOSTS=(
    r"github\.io|gitlab\.io|netlify\.app|vercel\.app|pages\.dev|web\.app|herokuapp\.com|"
    r"wixsite\.com|notion\.site|blogspot\.com|wordpress\.com|about\.me|linktr\.ee|"
    r"medium\.com|behance\.net|dribbble\.com|kaggle\.com|leetcode\.com|codeforces\.com|"
    r"hackerrank\.com|stackoverflow\.com|twitter\.com|x\.com|facebook\.com|instagram\.com"
)
BARE_SITE_RE= re.compile(
    r"(?<![\w@./\-])(?:"
    r"(?:[\w\-]+\.)*(?:" +_SITE_HOSTS + r")(?:/[^\s|,;<>()]*)?"
    r"|(?:[\w\-]+\.)+(?:io|me|dev|app|co|com|org)/[^\s|,;<>()]+"
    r"|[\w\-]+\.(?:me|dev)(?![\w\-])"
    r")",
    re.IGNORECASE,
)
_PROFILE_URL_RE = re.compile(
    r"(?:linkedin\.com/(?:in|pub|company)/|(?:github|gitlab)\.com/[^/\s]+/?$)", re.IGNORECASE
)
PHONE_RE = re.compile(r"(?<![\w@/.\-])\+?\(?\d[\d\s().\-]{7,}\d(?![\w@])")
_YEAR_TOKEN_RE = re.compile(r"(?:19|20)\d{2}")

_SENSITIVE_LABEL_RE = re.compile(
    r"^\W*(date of birth|dob|d\.o\.b|birth ?date|birthday|born|age|gender|sex|"
    r"marital status|nationality|religion|military status|military service|military|"
    r"national id|id number|id no|passport number|passport no|passport|visa status)"
    r"\s*[:：]",
    re.IGNORECASE,
)
_DROP_HEADER_LINE_RE = re.compile(
    r"^\W*(curriculum vitae|resume|résumé|cv)\W*$", re.IGNORECASE
)
_LABEL_WORDS = {
    "email", "e-mail", "mail", "mobile", "phone", "tel", "telephone", "whatsapp",
    "linkedin", "github", "portfolio", "website", "web", "contact",
}
_LABEL_PREFIX_RE = re.compile(
    r"^(?:e-?mail|mail|mobile|phone|tel(?:ephone)?|whatsapp|linkedin|github|portfolio|"
    r"website|web|contact)\s*[:\-]?\s*",
    re.IGNORECASE,
)
_ADDRESS_LABEL_RE = re.compile(r"^(?:address|location)\s*[:：]\s*(.+)$", re.IGNORECASE)

_HEADER_SEP_RE = re.compile(r"\s*[|•·●▪]\s*|\s+[-–—]\s+")
_BODY_SEP_RE = re.compile(r"\s*[|•·●▪]\s*")

_TITLE_WORDS = {
    "engineer", "developer", "analyst", "manager", "designer", "scientist", "intern",
    "student", "specialist", "consultant", "architect", "officer", "administrator",
    "accountant", "lead", "senior", "junior", "resume", "cv", "curriculum", "vitae",
    "profile", "summary", "software", "data", "backend", "frontend", "full", "stack",
    "graduate", "university", "faculty", "college", "technician", "assistant",
    # Field words that start a job title on the name line ("Mohmad Ayman AI Engineer")
    "ai", "ml", "machine", "learning", "devops", "cloud", "mobile", "web", "qa", "ui", "ux",
    "network", "security", "computer", "nlp", "it",
}
_LOCATION_VOCAB = {
    "cairo", "giza", "alexandria", "mansoura", "tanta", "assiut", "asyut", "luxor",
    "aswan", "suez", "port", "said", "ismailia", "zagazig", "fayoum", "minya", "sohag",
    "qena", "damietta", "october", "6th", "of", "new", "nasr", "city", "maadi",
    "heliopolis", "zamalek", "dokki", "mohandessin", "sheikh", "zayed", "egypt",
    "governorate", "district", "dubai", "abu", "dhabi", "riyadh", "jeddah", "doha",
    "kuwait", "saudi", "arabia", "uae", "street", "st", "road", "rd", "avenue", "ave",
}
_ADDRESS_KEYWORD_RE = re.compile(
    r"\b(street|st\.?|road|rd\.?|avenue|ave\.?|district|governorate|apt|apartment|"
    r"building|floor|block|zip|postal)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- data


@dataclass
class ContactBlock:
    """Everything removed from the CV text. Kept locally, never sent to an LLM."""

    name: str | None = None
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    address: str | None = None
    links: list[str] = field(default_factory=list)
    # Labels only (never values) of fairness-sensitive lines that were dropped.
    removed_sensitive: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ContactBlock:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})

    def save(self, path: str | Path) -> None:
        """Write as JSON readable only by the current user (0600)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> ContactBlock:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- internal helpers
    def _add(self, bucket: list[str], value: str) -> None:
        value = value.strip()
        if value and value.lower() not in (v.lower() for v in bucket):
            bucket.append(value)


# --------------------------------------------------------------------------- phones


def _phone_kind(candidate: str) -> str | None:
    """Classify a digit-ish token: 'phone', 'national_id' or None."""
    digits = re.sub(r"\D", "", candidate)
    if not 9 <= len(digits) <= 15:
        return None
    groups = [g for g in re.split(r"\D+", candidate) if g]
    if groups and all(_YEAR_TOKEN_RE.fullmatch(g) for g in groups):
        return None  # "2016 2018 2020" is a list of years
    pure_run = re.fullmatch(r"\+?\d+", candidate.strip()) is not None
    if pure_run:
        if len(digits) == 14 and digits[0] in "23":
            return "national_id"
        if not (candidate.strip().startswith(("+", "0"))):
            return None  # e.g. "120000000" inside a bullet is a number, not a phone
    return "phone"


# --------------------------------------------------------------------------- header heuristics


def _looks_like_name(part: str) -> bool:
    part = part.strip()
    if not part or len(part) > 50 or re.search(r"[\d@/\\_:;()\[\]{}]", part):
        return False
    if re.search(r"[^\W\d_]\.[^\W\d_]{2,}", part):
        return False
    words = part.replace(".", ". ").split()
    if not 2 <= len(words) <= 5:
        return False
    if any(w.lower().strip(".,") in _TITLE_WORDS for w in words):
        return False
    return all(re.fullmatch(r"[^\W\d_]+(?:['’\-.][^\W\d_]+)*\.?", w) for w in words)


def _looks_like_address(part: str) -> bool:
    part = part.strip()
    low = part.lower()
    words = re.findall(r"[^\W_]+", low)
    if not words or len(words) > 12:
        return False
    if re.search(r"\d", low) and _ADDRESS_KEYWORD_RE.search(low):
        return True
    if all(w in _LOCATION_VOCAB or w.isdigit() for w in words) and any(
        w in _LOCATION_VOCAB for w in words
    ):
        return True
    if "," in part and len(words) <= 8:
        last = [w for w in re.findall(r"[^\W_]+", part.split(",")[-1].lower())]
        if last and all(w in _LOCATION_VOCAB for w in last):
            return True
    return False


# --------------------------------------------------------------------------- core


def _strip_tokens(line: str, in_header: bool, contact: ContactBlock) -> tuple[str, bool]:
    """Remove emails, URLs and phones from one line. Returns (line, removed_any)."""
    removed = False

    def email(match: re.Match[str]) -> str:
        nonlocal removed
        contact._add(contact.emails, match.group(0))
        removed = True
        return " "

    def url(match: re.Match[str]) -> str:
        nonlocal removed
        raw = match.group(0)
        clean = raw.rstrip(".,;:)")
        if in_header or _PROFILE_URL_RE.search(re.sub(r"^https?://(www\.)?", "", clean.lower())):
            contact._add(contact.links, clean)
            removed = True
            return " " + raw[len(clean):]
        return raw

    def phone(match: re.Match[str]) -> str:
        nonlocal removed
        kind = _phone_kind(match.group(0))
        if kind is None:
            return match.group(0)
        if kind == "phone":
            contact._add(contact.phones, match.group(0))
        removed = True
        return " "

    line = EMAIL_RE.sub(email, line)
    line = URL_RE.sub(url, line)
    if in_header:
        def site(match:re.Match[str]) ->str:
            nonlocal removed
            contact._add(contact.links,match.group(0).rstrip(".,;:)"))
            removed=True
            return " "

        line=BARE_SITE_RE.sub(site,line)
    line = PHONE_RE.sub(phone, line)
    return line, removed


def _drop_sensitive_parts(line: str, contact: ContactBlock) -> str:
    """Remove 'Nationality: X' style parts (a line may hold several, split by '|')."""
    parts = re.split(r"\s*\|\s*", line) if "|" in line else [line]
    kept: list[str] = []
    for part in parts:
        match = _SENSITIVE_LABEL_RE.match(part)
        if match:
            label = re.sub(r"[\s.]+", " ", match.group(1).lower()).strip()
            if label not in contact.removed_sensitive:
                contact.removed_sensitive.append(label)
        else:
            kept.append(part)
    return " | ".join(kept)


def _process_header_line(line: str, contact: ContactBlock, budget: list[int]) -> str:
    kept: list[str] = []
    for raw_part in _HEADER_SEP_RE.split(line):
        part = raw_part.strip(" \t-–—,;:")
        if not part or part.lower().strip(" :.") in _LABEL_WORDS:
            continue
        address = _ADDRESS_LABEL_RE.match(part)
        part = _LABEL_PREFIX_RE.sub("", part).strip() if not address else part
        if address:
            contact.address = _join(contact.address, address.group(1).strip())
        elif budget[0] > 0 and contact.name is None and _looks_like_name(part):
            contact.name = part
        elif _looks_like_address(part):
            contact.address = _join(contact.address, part)
        elif budget[0] > 0 and contact.name is None and (split := _leading_name(part)):
            contact.name, title = split
            kept.append(title)   # the job title stays: it is not contact data
        elif part:
            kept.append(part)
        budget[0] -= 1
    return " | ".join(kept)


def _leading_name(part: str) -> tuple[str, str] | None:
    """Split "Name, Title" or "Name Title" (name and job title on one line) into (name, title)."""
    head, comma, tail = part.partition(",")
    if comma and tail.strip() and _looks_like_name(head):
        return head.strip(), tail.strip()
    words = part.split()
    for index, word in enumerate(words):
        if word.lower().strip(".,") in _TITLE_WORDS:
            name = " ".join(words[:index])
            return (name, " ".join(words[index:])) if _looks_like_name(name) else None
    return None


def _join(current: str | None, new: str) -> str:
    return new if not current else (current if new in current else f"{current}, {new}")


def split_contact_block(text: str) -> tuple[str, ContactBlock]:
    """Return ``(clean_text, contact)``. ``clean_text`` is safe to send to an LLM."""
    lines = text.splitlines()
    heading_at = first_heading_line(lines)
    header_end = min(heading_at if heading_at is not None else 12, 15)
    contact = ContactBlock()
    name_budget = [4]  # only the first few header parts may be the candidate's name
    out: list[str] = []

    for index, original in enumerate(lines):
        in_header = index < header_end
        line = _drop_sensitive_parts(original, contact)
        if not line.strip():
            out.append("" if not original.strip() else "")
            continue
        if in_header and _DROP_HEADER_LINE_RE.match(line):
            continue
        line, removed = _strip_tokens(line, in_header, contact)
        if in_header:
            out.append(_process_header_line(line, contact, name_budget))
        elif removed:
            parts = [
                p.strip(" -–—,;:")
                for p in _BODY_SEP_RE.split(line)
                if p.strip(" -–—,;:").lower() not in _LABEL_WORDS
            ]
            parts = [_LABEL_PREFIX_RE.sub("", p).strip() for p in parts]
            out.append(" | ".join(p for p in parts if p))
        else:
            out.append(line)

    clean = "\n".join(out)
    if contact.name:  # page headers/footers repeat the name on every page
        contact.name = " ".join(contact.name.split())
        clean = remove_name(clean, contact.name)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    return clean, contact


def remove_name(text: str, name: str) -> str:
    """Remove every occurrence of ``name`` (any case) from ``text``, tidying the lines it was on."""
    name = " ".join(name.split())
    if not name:
        return text
    pattern = re.compile(re.escape(name), re.IGNORECASE)
    return "\n".join(
        pattern.sub("", line).strip(" |-–—") if pattern.search(line) else line
        for line in text.splitlines()
    )


def find_contact_tokens(text: str) -> list[str]:
    """Kinds of contact data still present in ``text`` (empty list = clean)."""
    found: list[str] = []
    if EMAIL_RE.search(text):
        found.append("email")
    if any(_phone_kind(m.group(0)) for m in PHONE_RE.finditer(text)):
        found.append("phone")
    return found


def redact_pii(text: str, *, names: tuple[str, ...] = ()) -> str:
    """Placeholder-redact PII for logs and traces (spec section 7.5)."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = URL_RE.sub(lambda m: "[URL]" + m.group(0)[len(m.group(0).rstrip(".,;:)")):], text)
    text = PHONE_RE.sub(lambda m: "[PHONE]" if _phone_kind(m.group(0)) else m.group(0), text)
    for name in names:
        if name.strip():
            text = re.sub(re.escape(name.strip()), "[NAME]", text, flags=re.IGNORECASE)
    return text
