"""
skill_normalizer.py  —  decide whether a CV skill list covers a job requirement.

Deterministic, no LLM. Used by graph/fit_check.py (gap report + fit score) and, through
tools/match_score.skill_coverage, by the Critic's Match Score.

The vocabulary (aliases, skill families, filler words) is data: configs/skills.yaml.

    normalize_text("Scikit-Learn!")              -> "scikit learn"
    canonical("Hands-on experience with sklearn") -> "scikit learn"
    skill_terms("Transformers (AraBERT)")        -> ["transformers", "arabert"]
    expand(["arabert"])                          -> ["arabert", "bert", "transformers", "natural language processing"]

A requirement is
    matched  when its label, or one of the alternatives the post lists ("such as Power BI or
             Plotly", "(PyTorch or TensorFlow)"), is a CV skill or is proved by a more specific
             CV skill (CV "PostgreSQL" covers "SQL", CV "AraBERT" covers "BERT");
    partial  when the CV only has the category the post's examples belong to ("deep learning" for
             "a deep learning framework such as PyTorch"), the direct parent of a wanted skill
             ("Deep Learning" for "PyTorch"), or a sibling under it (TensorFlow for PyTorch);
    missing  otherwise.

Not here: ESCO ids and the Profile agent's `normalize_skills` hook (still an open issue).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from config import load_yaml
from schemas.job import SkillRequirement
from schemas.profile import Skill

MatchStatus = Literal["matched", "partial", "missing"]

_TOKEN_RE = re.compile(r"[^a-z0-9+#./]+")
# Splits a skill entry into parts: "NLP: Transformers, BERT", "Python & SQL", "Excel (advanced)"
_ENTRY_SPLIT_RE = re.compile(r"[(),;:|\[\]{}&]|\bor\b|\band\b")
# Splits a requirement into alternatives. "and" is NOT a separator here: it means "both".
_ALTERNATIVE_SPLIT_RE = re.compile(r"[(),;|\[\]{}]|\bor\b")
# Words after which a requirement lists examples of what it wants
_EXAMPLE_MARKER_RE = re.compile(
    r"\(|\bsuch as\b|\be\.?g\.?(?=\s|$)|\bfor example\b|\bfor instance\b|\blike\b|\bincluding\b"
    r"|\bpreferably\b|\bespecially\b|\bideally\b"
)
_MAX_NGRAM = 4


def normalize_text(text: str) -> str:
    """Lower case; '&' -> 'and'; '-' and '_' -> space; keep + # . / inside tokens (c++, c#, node.js, a/b)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    text = text.lower().replace("&", " and ").replace("-", " ").replace("_", " ")
    tokens = []
    for token in _TOKEN_RE.sub(" ", text).split():
        token = token.strip("/")
        if token != ".net":
            token = token.strip(".")
        if token:
            tokens.append(token)
    return " ".join(tokens)


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


@dataclass(frozen=True)
class SkillMatch:
    """How one job requirement is covered by the CV."""
    requirement: str            # label or raw, as GapReport shows it
    importance: str             # must | nice | implied
    status: MatchStatus
    matched_by: str | None      # the CV skill (as the CV wrote it) behind a matched/partial status
    via: str | None             # the canonical term that linked the two


@dataclass(frozen=True)
class RequirementOptions:
    options: list[str]          # any one of these terms satisfies the requirement
    head: list[str]             # the category a list of examples belongs to (partial credit only)


class SkillVocabulary:
    """Aliases, families and filler words from configs/skills.yaml (or a dict, for tests)."""

    def __init__(self, config: dict) -> None:
        if not isinstance(config, dict):
            raise TypeError("the skill vocabulary must be a mapping")
        aliases = _mapping_of_lists(config, "aliases")
        families = _mapping_of_lists(config, "families")
        self.exact_only = frozenset(normalize_text(word) for word in _list_of_str(config, "exact_only"))
        self.filler = frozenset(normalize_text(word) for word in _list_of_str(config, "filler"))
        self.partial_credit = _partial_credit(config)

        self.index: dict[str, str] = {}   # any known spelling -> canonical term
        for name, variants in aliases.items():
            canonical_name = normalize_text(name)
            for spelling in [name, *variants]:
                self._add(normalize_text(spelling), canonical_name)
        self.parents: dict[str, list[str]] = {}
        for child, broader in families.items():
            child_term = self._known(child)
            self.parents[child_term] = _unique(self._known(parent) for parent in broader)

    def _add(self, spelling: str, canonical_name: str) -> None:
        old = self.index.get(spelling)
        if old is not None and old != canonical_name:
            raise ValueError(f"'{spelling}' is an alias of both '{old}' and '{canonical_name}'")
        self.index[spelling] = canonical_name

    def _known(self, name: str) -> str:
        """The canonical term of a family entry; adds it to the index so prose scans find it."""
        spelling = normalize_text(name)
        term = self.index.get(spelling, spelling)
        self.index.setdefault(spelling, term)
        return term

    # ---------------- single terms ----------------

    def _lookup(self, text: str) -> str | None:
        if text in self.index:
            return self.index[text]
        if text.endswith("s") and text[:-1] in self.index:       # "transformers models" -> "transformer"
            return self.index[text[:-1]]
        if f"{text}s" in self.index:
            return self.index[f"{text}s"]
        return None

    def _strip_filler(self, text: str) -> str:
        words = text.split()
        while words and words[0] in self.filler:
            words.pop(0)
        while words and words[-1] in self.filler:
            words.pop()
        return " ".join(words)

    def canonical(self, term: str) -> str:
        """The standard name of one skill; an unknown skill is returned cleaned ('' if only filler)."""
        text = normalize_text(term)
        known = self._lookup(text)
        if known is not None:
            return known
        stripped = self._strip_filler(text)
        known = self._lookup(stripped) if stripped else None
        return known if known is not None else stripped

    def scan(self, text: str) -> list[str]:
        """Known skills named inside a phrase, longest first ("experience with Power BI" -> power bi).
        exact_only names are skipped unless they are the whole phrase."""
        tokens = normalize_text(text).split()
        found: list[str] = []
        used = [False] * len(tokens)
        for size in range(min(_MAX_NGRAM, len(tokens)), 0, -1):
            for start in range(len(tokens) - size + 1):
                if any(used[start:start + size]):
                    continue
                window = " ".join(tokens[start:start + size])
                if window not in self.index or (window in self.exact_only and size < len(tokens)):
                    continue
                found.append(self.index[window])
                used[start:start + size] = [True] * size
        return _unique(found)

    def _split_slashes(self, fragment: str) -> list[str]:
        """'Excel/Power BI' -> two parts. A known term ('CI/CD') or one-letter pieces ('A/B tests') stay whole."""
        text = normalize_text(fragment)
        if "/" not in text or self._lookup(text) or self._lookup(self._strip_filler(text)):
            return [text]
        parts: list[list[str]] = [[]]
        for token in text.split():
            pieces = token.split("/")
            if len(pieces) > 1 and not self._lookup(token) and all(len(piece) > 1 for piece in pieces):
                parts[-1].append(pieces[0])
                parts.extend([piece] for piece in pieces[1:])
            else:
                parts[-1].append(token)
        return [" ".join(part) for part in parts if part]

    def _terms(self, fragments: Iterable[str]) -> list[str]:
        terms: list[str] = []
        for fragment in fragments:
            terms.extend(self.scan(fragment))
            for part in self._split_slashes(fragment):
                terms.append(self.canonical(part))
                terms.extend(self.scan(part))
        return _unique(terms)

    def skill_terms(self, text: str) -> list[str]:
        """Every canonical term in one CV skill entry: the whole entry plus each of its parts.
        "Transformers (AraBERT)" -> ["transformers", "arabert"]."""
        whole = self.canonical(text)
        return _unique([whole, *self._terms(_ENTRY_SPLIT_RE.split(text.lower()))])

    def ancestors(self, term: str) -> list[str]:
        """All broader skills of a term, nearest first ("arabert" -> bert, transformers, ...)."""
        result: list[str] = []
        queue = list(self.parents.get(term, []))
        while queue:
            parent = queue.pop(0)
            if parent != term and parent not in result:
                result.append(parent)
                queue.extend(self.parents.get(parent, []))
        return result

    def expand(self, terms: Iterable[str]) -> list[str]:
        """The terms plus every broader skill they prove."""
        result: list[str] = []
        for term in terms:
            result.extend([term, *self.ancestors(term)])
        return _unique(result)

    # ---------------- CV side ----------------

    def candidate_terms(self, skills: Sequence[Skill]) -> dict[str, str]:
        """{canonical term: the CV skill that proves it}, broader skills included. First skill wins."""
        result: dict[str, str] = {}
        for skill in skills:
            shown = skill.label or skill.raw
            texts = _unique([skill.label or "", skill.raw])
            terms = _unique(term for text in texts for term in self.skill_terms(text))
            for term in self.expand(terms):
                result.setdefault(term, shown)
        return result

    # ---------------- job side ----------------

    def _parse_requirement_text(self, text: str) -> RequirementOptions:
        lowered = text.lower()
        marker = _EXAMPLE_MARKER_RE.search(lowered)
        if marker is None:
            return RequirementOptions(self._terms(_ALTERNATIVE_SPLIT_RE.split(lowered)), [])
        head_text = lowered[:marker.start()]
        examples = lowered[marker.end():]
        head = self._terms(_ALTERNATIVE_SPLIT_RE.split(head_text))
        return RequirementOptions(self._terms(_ALTERNATIVE_SPLIT_RE.split(examples)), head)

    @staticmethod
    def _lists_alternatives(text: str) -> bool:
        return bool(_EXAMPLE_MARKER_RE.search(text.lower()) or _ALTERNATIVE_SPLIT_RE.search(text.lower())
                    or "/" in text)

    def requirement_options(self, requirement: SkillRequirement) -> RequirementOptions:
        """What satisfies a requirement. The label is the main skill. The raw text adds the
        alternatives the post lists; plain raw prose ("Strong skills in Python and SQL") is only
        used when there is no label, so one requirement cannot be met by another one's skill."""
        texts = [requirement.label] if requirement.label else []
        if not texts or self._lists_alternatives(requirement.raw):
            texts.append(requirement.raw)
        options: list[str] = []
        head: list[str] = []
        for text in texts:
            parsed = self._parse_requirement_text(text)
            options.extend(parsed.options)
            head.extend(parsed.head)
        options = _unique(options)
        return RequirementOptions(options, [term for term in _unique(head) if term not in options])

    def match_requirement(self, requirement: SkillRequirement, candidate: dict[str, str]) -> SkillMatch:
        """Compare one requirement with candidate_terms(profile.skills)."""
        name = requirement.label or requirement.raw
        parsed = self.requirement_options(requirement)

        def result(status: MatchStatus, via: str | None = None) -> SkillMatch:
            return SkillMatch(name, requirement.importance, status, candidate.get(via) if via else None, via)

        for term in parsed.options:
            if term in candidate:
                return result("matched", term)
        for term in parsed.head:
            if term in candidate:
                return result("partial", term)
        for term in parsed.options:        # direct parent only: "Machine Learning" is not half of "PyTorch"
            for broader in self.parents.get(term, []):
                if broader in candidate:
                    return result("partial", broader)
        return result("missing")

    def match_requirements(self, skills: Sequence[Skill], requirements: Sequence[SkillRequirement]) -> list[SkillMatch]:
        candidate = self.candidate_terms(skills)
        return [self.match_requirement(requirement, candidate) for requirement in requirements]


# ---------------- config checks ----------------

def _mapping_of_lists(config: dict, key: str) -> dict[str, list[str]]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"skills config: '{key}' must be a mapping")
    result: dict[str, list[str]] = {}
    for name, items in value.items():
        items = items or []
        if not isinstance(name, str) or not isinstance(items, list) or not all(isinstance(i, str) for i in items):
            raise ValueError(f"skills config: '{key}.{name}' must be a list of strings")
        result[name] = items
    return result


def _list_of_str(config: dict, key: str) -> list[str]:
    value = config.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"skills config: '{key}' must be a list of strings")
    return value


def _partial_credit(config: dict) -> float:
    value = config.get("partial_credit")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("skills config: 'partial_credit' must be a number from 0 to 1")
    return float(value)


# ---------------- module-level API (the default vocabulary) ----------------

VOCABULARY = SkillVocabulary(load_yaml("skills.yaml"))
PARTIAL_CREDIT: float = VOCABULARY.partial_credit

canonical = VOCABULARY.canonical
skill_terms = VOCABULARY.skill_terms
expand = VOCABULARY.expand
candidate_terms = VOCABULARY.candidate_terms
requirement_options = VOCABULARY.requirement_options
match_requirement = VOCABULARY.match_requirement
match_requirements = VOCABULARY.match_requirements
