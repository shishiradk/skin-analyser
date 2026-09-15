"""
eval/score_labelled.py against a scripted backend. No model weights: a stub returns exactly the
raw shape serve/analyzer.py produces, with per-file values chosen so every PROTOCOL §5 line has
a known right answer - including the one that must FAIL (a young face graded 'severe').
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np
import pytest
from PIL import Image

from eval import score_labelled as S


def _raw(age, wrinkle_class, acne_probs, skin, face=True):
    return {
        "status": "success", "face_detected": face,
        "image_quality": {"score": 0.9 if face else 0.2, "usable": face, "checks": []},
        "skin_type": {"class_index": 2, "label": skin, "confidence": 0.8, "low_confidence": False,
                      "probabilities": {"oily": 0.1, "dry": 0.1, "normal": 0.8}},
        "acne": {"grade": 0, "label": "mild", "confidence": 0.8, "low_confidence": False, "probabilities": acne_probs},
        "wrinkle": {"severity_class": wrinkle_class, "label": ["none", "mild", "moderate", "severe"][wrinkle_class],
                    "coverage_percent": [0.05, 0.4, 0.7, 1.2][wrinkle_class], "confidence": 0.9,
                    "confidence_basis": "stub", "low_confidence": False, "_thresholds": [0.32, 0.54, 0.82], "method": "stub"},
        "age": {"predicted_age": age, "mae_years": 4.15, "crop_regime": "serve",
                "mae_by_decade": {0: 1.8, 10: 3.1, 20: 2.8, 30: 4.6, 40: 6.2, 50: 5.6, 60: 6.1, 70: 7.0, 80: 7.0, 90: 8.7}},
        "oily_regions": {"t_zone_percent_of_face": 30.0, "face_area_percent_of_crop": 40.0,
                         "class_areas": {"background": 0.6, "t_zone": 0.12, "general_oily": 0.28},
                         "measures": "stub", "for_skin_type_see": "skin_type"},
        "_loaded": ["skin_type", "acne_severity", "oily_seg", "age", "wrinkle"], "_missing": [],
    }


CLEAR = {"mild": 0.9, "moderate": 0.05, "severe": 0.03, "very_severe": 0.02}     # category -> clear
ACNE = {"mild": 0.1, "moderate": 0.5, "severe": 0.3, "very_severe": 0.1}        # category -> not clear

# file -> (true birth_year, scripted model output). photo_year fixed at 2026 in the CSV.
SCRIPT = {
    "y1.jpg": (2005, _raw(22.0, 0, CLEAR, "normal")),        # 21, clean: correct everywhere
    "y2.jpg": (2003, _raw(25.0, 3, CLEAR, "oily")),          # 23, graded SEVERE wrinkles -> the known bug
    "y3.jpg": (2004, _raw(20.0, 1, ACNE, "dry")),            # 22, has acne, says acne
    "m1.jpg": (1990, _raw(38.0, 1, ACNE, "normal")),         # 36
    "m2.jpg": (1985, _raw(39.0, 1, CLEAR, "oily")),          # 41, clear, says clear
    "o1.jpg": (1965, _raw(55.0, 2, CLEAR, "dry")),           # 61
    "o2.jpg": (1960, _raw(70.0, 2, ACNE, "normal")),         # 66: has acne, says acne
    "nf.jpg": (1995, _raw(30.0, 0, CLEAR, "normal", face=False)),  # 31, no face detected
}
SELF = {"y1.jpg": "normal", "y2.jpg": "oily", "y3.jpg": "dry", "m1.jpg": "oily",   # m1 wrong on purpose
        "m2.jpg": "oily", "o1.jpg": "dry", "o2.jpg": "normal", "nf.jpg": "normal"}
ACNE_PRESENT = {"y1.jpg": 0, "y2.jpg": 0, "y3.jpg": 1, "m1.jpg": 1, "m2.jpg": 0, "o1.jpg": 0, "o2.jpg": 1, "nf.jpg": 0}


class StubBackend(S.Backend):
    name = "stub"
    def __init__(self):
        self.calls = []
    def analyze(self, arr):
        # the scorer opens files in CSV order; we map by call index to the same order
        f = self.calls_files[len(self.calls)]
        self.calls.append(f)
        return SCRIPT[f][1]


@pytest.fixture
def labelled_set(tmp_path):
    imgs = tmp_path / "imgs"; imgs.mkdir()
    files = list(SCRIPT)
    for f in files:
        Image.fromarray(np.full((64, 64, 3), 120, np.uint8)).save(imgs / f)
    with open(tmp_path / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "birth_year", "photo_year", "fitzpatrick", "lighting", "acne_present", "skin_type"])
        for f in files:
            w.writerow([f, SCRIPT[f][0], 2026, 3, "indoor", ACNE_PRESENT[f], SELF[f]])
    return imgs, tmp_path / "labels.csv", files


def _run(monkeypatch, labelled_set, out):
    imgs, labels, files = labelled_set
    stub = StubBackend(); stub.calls_files = files
    monkeypatch.setattr(S, "LocalBackend", lambda *a, **k: stub)
    monkeypatch.setattr(sys, "argv", ["x", "--images", str(imgs), "--labels", str(labels), "--local",
                                      "--out", str(out)])
    rc = S.main()
    return rc, json.loads(out.read_text(encoding="utf-8"))


def test_known_bug_line_fires_and_fails_the_run(monkeypatch, labelled_set, tmp_path):
    rc, d = _run(monkeypatch, labelled_set, tmp_path / "out.json")
    by = {c["check"]: c for c in d["checks"]}
    fp = by["wrinkle false positives on under-25s"]
    assert fp["status"] == "FAIL" and "y2.jpg" in fp["detail"]          # the planted bug is caught
    assert d["eval_validated_by_known_bug_line"] is True                 # PROTOCOL §0 satisfied
    assert rc >= 1                                                       # exit code = number of FAILs


def test_age_mae_and_ci_computed_on_detected_faces_only(monkeypatch, labelled_set, tmp_path):
    _, d = _run(monkeypatch, labelled_set, tmp_path / "out.json")
    age = d["sections"]["age"]
    assert age["n"] == 7                                                 # nf.jpg excluded (no face)
    # |22-21|,|25-23|,|20-22|,|38-36|,|39-41|,|55-61|,|70-66| = 1,2,2,2,2,6,4 -> mean 19/7
    assert abs(age["mae"] - 19 / 7) < 1e-6
    assert age["ci95"][0] <= age["mae"] <= age["ci95"][1]
    assert set(age["by_decade"]) == {"20", "30", "40", "60"}          # JSON keys are strings
    assert age["within_stated_uncertainty"] is not None


def test_face_detect_rate_and_threshold(monkeypatch, labelled_set, tmp_path):
    _, d = _run(monkeypatch, labelled_set, tmp_path / "out.json")
    assert abs(d["sections"]["face_detect_rate"] - 7 / 8) < 1e-9
    assert {c["check"]: c["status"] for c in d["checks"]}["face detected"] == "FAIL"   # 87.5% < 95%


def test_acne_balanced_accuracy_uses_category_not_grade_label(monkeypatch, labelled_set, tmp_path):
    _, d = _run(monkeypatch, labelled_set, tmp_path / "out.json")
    ac = d["sections"]["acne"]
    # detected faces: y1 0->clear, y2 0->clear, y3 1->acne, m1 1->acne, m2 0->clear, o1 0->clear, o2 1->acne
    assert ac["n"] == 7 and ac["balanced_acc"] == 1.0
    assert ac["confusion"]["0->0"] == 4 and ac["confusion"]["1->1"] == 3


def test_skin_type_accuracy_vs_self_report(monkeypatch, labelled_set, tmp_path):
    _, d = _run(monkeypatch, labelled_set, tmp_path / "out.json")
    st = d["sections"]["skin_type"]
    assert st["n"] == 7 and abs(st["acc"] - 6 / 7) < 1e-9                # m1 self-reports oily, model says normal
    assert {c["check"]: c["status"] for c in d["checks"]}["skin type vs self-report"] == "PASS"


def test_not_run_when_no_young_faces_detected(monkeypatch, tmp_path):
    imgs = tmp_path / "i"; imgs.mkdir()
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(imgs / "a.jpg")
    with open(tmp_path / "l.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["file", "birth_year", "photo_year"], ["a.jpg", 2005, 2026]])
    stub = StubBackend(); stub.calls_files = ["a.jpg"]
    SCRIPT["a.jpg"] = (2005, _raw(21.0, 0, CLEAR, "normal", face=False))
    monkeypatch.setattr(S, "LocalBackend", lambda *a, **k: stub)
    monkeypatch.setattr(sys, "argv", ["x", "--images", str(imgs), "--labels", str(tmp_path / "l.csv"),
                                      "--local", "--out", str(tmp_path / "o.json")])
    S.main()
    d = json.loads((tmp_path / "o.json").read_text())
    fp = {c["check"]: c for c in d["checks"]}["wrinkle false positives on under-25s"]
    assert fp["status"] == "NOT RUN" and "none had a detected face" in fp["detail"]
    assert d["eval_validated_by_known_bug_line"] is False
    SCRIPT.pop("a.jpg")
