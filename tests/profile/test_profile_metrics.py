"""Tests for evaluation/profile_metrics.py (field-level F1)."""
from __future__ import annotations

import json

from tests.profile.helpers import full_output

from agents.profile.builder import build_candidate_profile, skill_names
from agents.profile.metrics import evaluate, evaluate_dir, flatten_profile, score_profile


def profile_dict(**kw) -> dict:
    out = full_output(**kw)
    return build_candidate_profile(out, [(s, None, None) for s in skill_names(out)], 1.0).model_dump()


def test_identical_profiles_score_one():
    p = profile_dict()
    assert score_profile(p, p).f1 == 1.0


def test_ids_and_evidence_do_not_matter():
    a, b = profile_dict(), profile_dict()
    b["experiences"][0]["id"] = "zzz"
    b["parse_confidence"] = 0.1
    assert score_profile(a, b).f1 == 1.0


def test_missing_and_extra_facts_hit_recall_and_precision():
    gold, pred = profile_dict(), profile_dict()
    pred["experiences"][0]["bullets"].pop()           # one fact missed
    pred["skills"].append({"raw": "Rust", "esco_id": None, "label": None, "evidence_ids": []})  # one extra
    s = score_profile(pred, gold)
    assert s.fn == 1 and s.fp == 1 and 0.9 < s.f1 < 1.0


def test_bullet_under_the_wrong_job_is_an_error():
    gold, pred = profile_dict(), profile_dict()
    moved = pred["experiences"][0]["bullets"].pop()
    pred["experiences"][1]["bullets"].append(moved)
    s = score_profile(pred, gold)
    assert s.fn == 1 and s.fp == 1


def test_values_are_compared_case_and_whitespace_insensitively():
    gold, pred = profile_dict(), profile_dict()
    pred["headline"] = "  BACKEND   engineer. "
    assert score_profile(pred, gold).f1 == 1.0


def test_micro_average_and_report():
    good, bad = profile_dict(), profile_dict()
    bad["skills"] = []
    report = evaluate({"cv1": (good, good), "cv2": (bad, good)})
    assert report.per_cv["cv1"].f1 == 1.0 and report.per_cv["cv2"].f1 < 1.0
    assert report.micro.tp == report.per_cv["cv1"].tp + report.per_cv["cv2"].tp
    md = report.to_markdown()
    assert "Micro F1" in md and "cv2" in md


def test_evaluate_dir_runs_an_extractor_over_gold_files(tmp_path):
    gold = profile_dict()
    (tmp_path / "a.cv.txt").write_text("cv text", encoding="utf-8")
    (tmp_path / "a.gold.json").write_text(json.dumps(gold), encoding="utf-8")
    report = evaluate_dir(tmp_path, lambda text: gold)
    assert report.micro.f1 == 1.0 and list(report.per_cv) == ["a"]


def test_flatten_ignores_empty_values():
    assert flatten_profile({"headline": "", "summary": None, "skills": [{"raw": " "}]}) == set()
