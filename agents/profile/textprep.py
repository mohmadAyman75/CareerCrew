"""
textprep.py  —  clean the CV text before sections, PII and the LLM see it.

tools/document_parser.load_cv() adds "--- Page N ---" lines and the PDF may contain
hidden characters, odd bullet glyphs and words cut at the end of a line. We fix all of
that here, so the Profile agent works on the same clean text no matter who called it.
"""

import re
import unicodedata

_PAGE_MARKER_RE = re.compile(r"^[ \t]*-{2,}[ \t]*Page[ \t]+\d+[ \t]*-{2,}[ \t]*$", re.MULTILINE | re.IGNORECASE)
_INVISIBLE_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PRIVATE_USE_BULLET_RE = re.compile(r"^[ \t]*[\ue000-\uf8ff]+[ \t]*", re.MULTILINE)
_PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff]")
_BULLET_GLYPH_RE = re.compile(r"^[ \t]*[•●▪■◦○◆◇►➢➤✓✔▶‣⁃·*–—][ \t]+", re.MULTILINE)
_HYPHEN_WRAP_RE = re.compile(r"(?<=[a-z])-\n(?=[a-z])")


def clean_text(raw: str) -> str:
    """Normalize unicode, bullets, hidden characters, page markers and whitespace."""
    if not isinstance(raw, str):
        raise TypeError(f"clean_text() needs a string, got {type(raw).__name__}")

    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    text = _PAGE_MARKER_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    text = _PRIVATE_USE_BULLET_RE.sub("- ", text)   # Wingdings/Symbol bullets from PDFs
    text = _PRIVATE_USE_RE.sub("", text)
    text = _BULLET_GLYPH_RE.sub("- ", text)
    text = _HYPHEN_WRAP_RE.sub("", text)
    text = re.sub(r"[ \u00a0]{2,}", " ", text.replace("\u00a0", " "))
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
