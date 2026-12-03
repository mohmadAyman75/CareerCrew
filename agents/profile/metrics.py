"""Field-level F1 for the Profile agent (spec section 12.1: target >= 0.90 on 20 CVs).  Owner: Member 2.

A profile is flattened into a set of ``(field, entry_key, value)`` facts. A
predicted fact is correct only if the SAME fact is in the gold profile, so a
bullet filed under the wrong job counts as one miss and one false positive.
Values are compared after lowercasing and whitespace collapsing. Ids, esco ids,
evidence links and parse_confidence are not compared (they are code-generated).

Micro-averaged F1 over all CVs is the headline number; ``per_cv`` shows weak CVs.

Gold file format: see data/eval/profile/README.md.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Fact = tuple[str, str, str]


def _norm(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).lower()).strip(" .,;:-")


def flatten_profile(profile: dict[str, Any]) -> set[Fact]:
    facts: set[Fact] = set()

    def add(name: str, key: str, value: Any) -> None:
        if _norm(value):
            facts.add((name, _norm(key), _norm(value)))

    add("headline", "", profile.get("headline"))
    add("summary", "", profile.get("summary"))
    for group, prefix in (("experiences", "exp"), ("projects", "proj")):
        for entry in profile.get(group) or []:
            key = f"{entry.get('organization', '')}|{entry.get('title', '')}"
            for fname in ("title", "organization", "start", "end"):
                add(f"{prefix}.{fname}", key, entry.get(fname))
            for bullet in entry.get("bullets") or []:
                add(f"{prefix}.bullet", key, bullet.get("text") if isinstance(bullet, dict) else bullet)
    for entry in profile.get("education") or []:
        key = f"{entry.get('institution', '')}|{entry.get('degree', '')}"
        for fname in ("degree", "institution", "start", "end"):
            add(f"edu.{fname}", key, entry.get(fname))
        for detail in entry.get("details") or []:
            add("edu.detail", key, detail.get("text") if isinstance(detail, dict) else detail)
    for skill in profile.get("skills") or []:
        add("skill", "", skill.get("raw") if isinstance(skill, dict) else skill)
    for cert in profile.get("certifications") or []:
        add("cert", "", cert.get("name") if isinstance(cert, dict) else cert)
    return facts


@dataclass(frozen=True)
class Score:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def score_profile(pred: dict[str, Any], gold: dict[str, Any]) -> Score:
    p, g = flatten_profile(pred), flatten_profile(gold)
    return Score(tp=len(p & g), fp=len(p - g), fn=len(g - p))


@dataclass
class EvalReport:
    micro: Score
    per_cv: dict[str, Score] = field(default_factory=dict)

    def to_markdown(self, target: float = 0.90) -> str:
        status = "PASS" if self.micro.f1 >= target else "FAIL"
        lines = [
            "## Profile extraction (field-level F1)",
            f"Micro F1 **{self.micro.f1:.3f}** (target >= {target:.2f}) {status} | "
            f"precision {self.micro.precision:.3f} | recall {self.micro.recall:.3f} | "
            f"{len(self.per_cv)} CVs",
            "",
            "| CV | F1 | Precision | Recall |",
            "| --- | --- | --- | --- |",
        ]
        for name, s in sorted(self.per_cv.items(), key=lambda kv: kv[1].f1):
            lines.append(f"| {name} | {s.f1:.3f} | {s.precision:.3f} | {s.recall:.3f} |")
        return "\n".join(lines)


def evaluate(pairs: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> EvalReport:
    """``pairs``: name -> (predicted profile dict, gold profile dict)."""
    per_cv = {name: score_profile(pred, gold) for name, (pred, gold) in pairs.items()}
    micro = Score(
        tp=sum(s.tp for s in per_cv.values()),
        fp=sum(s.fp for s in per_cv.values()),
        fn=sum(s.fn for s in per_cv.values()),
    )
    return EvalReport(micro=micro, per_cv=per_cv)


def evaluate_dir(gold_dir: str | Path, extract: Callable[[str], dict[str, Any]]) -> EvalReport:
    """Run ``extract(cv_text) -> profile dict`` on every ``<name>.cv.txt`` next to ``<name>.gold.json``.

    Synthetic CVs only in CI; real CVs are evaluated on one laptop (spec 12.4).
    """
    pairs: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for cv_path in sorted(Path(gold_dir).glob("*.cv.txt")):
        name = cv_path.name.removesuffix(".cv.txt")
        gold = json.loads((cv_path.parent / f"{name}.gold.json").read_text(encoding="utf-8"))
        pairs[name] = (extract(cv_path.read_text(encoding="utf-8")), gold)
    return evaluate(pairs)
