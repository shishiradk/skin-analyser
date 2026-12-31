"""Tests for the competitor-parity features: live guidance, landmark pose, colour cast,
calibration, wrinkle band margin, routine rules, ingredient check, progress and repeatability."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from serve import progress, quality, recommend, schema
from serve.analyzer import classify_logits, wrinkle_band_margin
from tests.conftest import FakeAnalyzer, png_bytes


def _lm(roll_deg=0.0, nose_dx=0.0, cx=400.0, cy=300.0, iod=120.0):
    r = math.radians(roll_deg)
    ex, ey = math.cos(r) * iod / 2, math.sin(r) * iod / 2
    return np.array([[cx - ex, cy - ey], [cx + ex, cy + ey], [cx + nose_dx, cy + 60],
                     [cx - 40, cy + 110], [cx + 40, cy + 110]], dtype=np.float32)


# ---------------------------------------------------------------- pose / quality
def test_landmark_pose_level_and_frontal():
    p = quality.landmark_pose(_lm())
    assert abs(p["roll_deg"]) < 0.5 and abs(p["yaw_deg"]) < 0.5


def test_landmark_pose_measures_roll_and_estimates_yaw():
    assert abs(quality.landmark_pose(_lm(roll_deg=20))["roll_deg"] - 20) < 0.5
    # nose 0.3 eye-widths off centre -> asin(0.3/0.6) = 30 deg
    assert abs(abs(quality.landmark_pose(_lm(nose_dx=36))["yaw_deg"]) - 30) < 1.0


def test_landmark_pose_is_not_fooled_by_tilt():
    """A tilted but frontal head (nose on the eye-line normal) must not read as turned."""
    r = math.radians(25)
    lm = _lm(roll_deg=25)
    lm[2] = [400 - math.sin(r) * 60, 300 + math.cos(r) * 60]
    assert abs(quality.landmark_pose(lm)["yaw_deg"]) < 1.0


def test_assess_uses_landmarks_when_given():
    img = np.full((600, 800, 3), 150, np.uint8)
    box = (280.0, 150.0, 240.0, 300.0)
    q = quality.assess(img, box, True, _lm(roll_deg=25))
    fr = next(c for c in q["checks"] if c["id"] == "frontality")
    assert fr["pass"] is False and "level" in fr["hint"] and fr["value"] == "25 deg tilt"
    assert q["pose"]["method"].startswith("landmarks")
    assert [c["id"] for c in q["checks"]] == list(quality.CHECK_IDS)       # contract kept
    q2 = quality.assess(img, box, True, None)
    assert q2["pose"]["method"].startswith("detector box")


def test_color_cast_flags_blue_light_only():
    skinish = np.zeros((50, 50, 3), np.uint8); skinish[:] = (205, 160, 135)
    blue = np.zeros((50, 50, 3), np.uint8); blue[:] = (120, 150, 220)
    assert quality.color_cast(skinish)["tinted"] is False
    c = quality.color_cast(blue)
    assert c["tinted"] is True and "blue" in c["tint"] and c["affects_usable"] is False


def test_guidance_no_face_small_face_and_ready():
    img = np.full((360, 480, 3), 140, np.uint8)
    assert quality.guidance(img, None)["ids"][-1] == "face"
    small = quality.guidance(img, (220.0, 160.0, 40.0, 50.0), None, 1280)
    assert small["ready"] is False and "closer" in small["ids"]
    good = quality.guidance(img, (165.0, 75.0, 150.0, 200.0), _lm(cx=240, cy=150, iod=60), 1280)
    assert good["ready"] is True, good


def test_guidance_never_raises():
    assert quality.guidance(None, None)["ready"] is False


# ---------------------------------------------------------------- calibration
def test_temperature_keeps_argmax_and_softens():
    logits = torch.tensor([3.0, 1.0, 0.5])
    raw = classify_logits(logits, ["a", "b", "c"])
    cal = classify_logits(logits, ["a", "b", "c"], 2.0, "fit on val")
    assert raw["label"] == cal["label"] == "a"
    assert cal["confidence"] < raw["confidence"]
    assert raw["calibration"]["calibrated"] is False and cal["calibration"]["temperature"] == 2.0
    assert 0 <= raw["margin"] <= 1


def test_fit_temperature_recovers_overconfidence():
    from eval.calibrate import ece, fit_temperature, _softmax
    rng = np.random.default_rng(0)
    n, c = 4000, 3
    labels = rng.integers(0, c, n)
    true_logits = rng.normal(0, 1, (n, c)); true_logits[np.arange(n), labels] += 1.5
    # sample labels from the true distribution, then make the model 3x over-confident
    p = _softmax(true_logits)
    labels = np.array([rng.choice(c, p=pi) for pi in p])
    t = fit_temperature(true_logits * 3.0, labels)
    assert 2.4 < t < 3.6
    assert ece(_softmax(true_logits * 3.0 / t), labels) < ece(_softmax(true_logits * 3.0), labels)


def test_wrinkle_band_margin_flags_edges():
    thr = [0.0032, 0.0054, 0.0082]
    assert wrinkle_band_margin(0.0054, thr)["log_ratio"] < math.log(1.2)
    assert wrinkle_band_margin(0.0200, thr)["log_ratio"] > math.log(1.2)
    assert wrinkle_band_margin(0.01, [])["log_ratio"] is None


# ---------------------------------------------------------------- routine
def _env(**over):
    raw = FakeAnalyzer().analyze(np.zeros((64, 64, 3), np.uint8))
    for k, v in over.items():
        if v is None:
            raw.pop(k, None)
        elif isinstance(v, dict) and isinstance(raw.get(k), dict):
            raw[k] = {**raw[k], **v}
        else:
            raw[k] = v
    return schema.normalise(raw)


def test_routine_in_envelope_and_brand_free():
    env = _env(skin_type={"label": "oily"})
    r = env["recommendations"]
    assert r["status"] == "ok" and r["products"] == [] and r["product_source"] is None
    ids = {i["id"] for i in r["ingredients"]}
    assert {"spf", "niacinamide", "salicylic_acid", "adapalene"} <= ids
    pm = [s["id"] for s in r["routine"]["pm"]]
    assert "adapalene" in pm and "salicylic_acid" in pm
    when = {s["id"]: s.get("when", "") for s in r["routine"]["pm"]}
    assert "never the same night" in when["salicylic_acid"]
    assert all(i["because"] for i in r["ingredients"])


def test_routine_refuses_bad_photo():
    env = _env(image_quality={"usable": False})
    assert env["recommendations"]["status"] == "retake"
    assert env["recommendations"]["ingredients"] == []


def test_a_low_acne_score_does_not_promise_clear_skin():
    # the model misses most mild acne on ordinary photos (docs/01-acne-severity.md, section 5)
    env = _env(acne={"probabilities": {"mild": 0.95, "moderate": 0.05, "severe": 0.0, "very_severe": 0.0}})
    m = next(x for x in env["metrics"] if x["id"] == "acne")
    assert m["category"] == "clear" and m["display"] == "clear to mild"
    report = (Path(__file__).resolve().parents[1] / "serve" / "ui_features.js").read_text(encoding="utf-8")
    assert 'cat = ["clear to mild", "mild", "moderate", "marked"]' in report


def test_severe_acne_refers_instead_of_escalating():
    env = _env(acne={"probabilities": {"mild": 0.0, "moderate": 0.1, "severe": 0.4, "very_severe": 0.5}})
    r = env["recommendations"]
    assert r["refer"] and "adapalene" not in {i["id"] for i in r["ingredients"]}


def test_low_confidence_metric_is_not_used():
    env = _env(skin_type={"low_confidence": True, "label": "dry"})
    r = env["recommendations"]
    assert any(n["metric"] == "skin_type" for n in r["not_used"])
    assert "moisturizer_rich" not in {i["id"] for i in r["ingredients"]}


def test_catalog_matches_by_ingredient(tmp_path, monkeypatch):
    p = tmp_path / "cat.json"
    p.write_text('{"label": "Example catalogue", "products": ['
                 '{"name": "Placeholder BHA toner", "ingredients": ["salicylic_acid"], "placeholder": true},'
                 '{"name": "Placeholder rich cream", "ingredients": ["moisturizer_rich"], "skin_types": ["dry"]}]}')
    monkeypatch.setenv("PRODUCT_CATALOG_PATH", str(p))
    r = _env(skin_type={"label": "oily"})["recommendations"]
    assert [x["name"] for x in r["products"]] == ["Placeholder BHA toner"]
    assert r["product_source"] == "Example catalogue"


def test_ingredient_check_conflicts_and_fit():
    env = _env(skin_type={"label": "dry"})
    d = recommend.check_ingredients("Aqua, Alcohol Denat., Retinol, Glycolic Acid, Parfum", env)
    msgs = " ".join(f["message"] for f in d["flags"])
    assert "retinoid AND an exfoliating acid" in msgs and "Drying alcohol" in msgs
    d2 = recommend.check_ingredients("Aqua, Salicylic Acid", env, "Retinol serum: retinol")
    assert any("different nights" in f["message"] for f in d2["flags"])
    d3 = recommend.check_ingredients("Aqua, Citric Acid", None)
    assert d3["flags"] == []                         # pH adjuster is not an exfoliant


# ---------------------------------------------------------------- progress
def _h(t, acne, usable=True, tags=None, age=30):
    return {"scan_id": str(t), "created_at": t, "face_detected": True, "quality_usable": usable,
            "tags": tags or [], "metrics": {"acne": {"score": acne}, "wrinkle": {"score": 40.0},
                                            "age": {"value": age}}}


def test_progress_excludes_bad_photos_and_compares_with_noise():
    hist = [_h(4, 20.0), _h(3, 90.0, usable=False), _h(2, 25.0), _h(1, 45.0)]
    p = progress.summarise(hist)
    a = p["metrics"]["acne"]
    assert p["usable_scans"] == 3 and p["excluded_scans"] == 1
    assert a["first"] == 45.0 and a["latest"] == 20.0
    assert a["change_since_first"]["verdict"] == "better"
    assert a["change_since_previous"]["verdict"] == "within_noise"     # -5 < 8 band
    assert p["metrics"]["age"]["change_since_first"]["verdict"] == "within_noise"


def test_progress_age_is_never_better_or_worse():
    p = progress.summarise([_h(2, 20.0, age=40), _h(1, 20.0, age=30)])
    assert p["metrics"]["age"]["change_since_first"]["verdict"] == "higher"


def test_diary_counts_and_tag_cleaning():
    assert progress.clean_tags("stress, made_up ,POOR_SLEEP") == ["poor_sleep", "stress"]
    p = progress.summarise([_h(3, 40.0, tags=["stress"]), _h(2, 20.0), _h(1, 22.0)])
    d = p["metrics"]["acne"]["diary"]["stress"]
    assert d == {"with_tag_mean": 40.0, "with_tag_n": 1, "without_tag_mean": 21.0, "without_tag_n": 2}


def test_measured_noise_band_overrides_placeholder(tmp_path, monkeypatch):
    f = tmp_path / "rep.json"
    f.write_text('{"n_subjects": 6, "metrics": {"acne": {"noise_band": 2.0}}}')
    monkeypatch.setenv("REPEATABILITY_PATH", str(f))
    p = progress.summarise([_h(2, 20.0), _h(1, 25.0)])
    assert p["metrics"]["acne"]["change_since_first"]["verdict"] == "better"
    assert "measured" in p["noise_source"]


def test_repeatability_stats():
    from eval.repeatability import stats
    s = stats({"a": [10, 11, 9, 10], "b": [50, 51, 49, 50], "c": [80, 79, 81, 80]})
    assert s["people"] == 3 and s["icc"] > 0.99 and 0.5 < s["within_sd"] < 1.2
    assert stats({"a": [1]}) == {"people": 0}


def test_repeatability_reads_dark_circles_only_when_a_model_graded_them():
    from eval.repeatability import readings
    acne = {"id": "acne", "type": "severity", "score": 12, "reader": "acne-v1"}
    eyes = {"id": "under_eye_darkness", "type": "beta", "value": 3.1}                # a colour measurement, not a score
    assert readings({"metrics": [acne, eyes]}) == {"acne": (12.0, "acne-v1")}
    graded = {**eyes, "value": 40.0, "reader": "under-eye-v2"}
    assert readings({"metrics": [graded]}) == {"under_eye_darkness": (40.0, "under-eye-v2")}


# ---------------------------------------------------------------- API
def test_precheck_endpoint_and_own_rate_limit(make_client):
    c = make_client({"RATE_LIMIT_PER_MINUTE": "1", "PRECHECK_RATE_PER_MINUTE": "3"})
    for _ in range(3):
        r = c.post("/v2/precheck", files={"file": ("p.png", png_bytes(480, 360), "image/png")},
                   data={"source_long_side": "1280"})
        assert r.status_code == 200 and "hint" in r.json()
    r = c.post("/v2/precheck", files={"file": ("p.png", png_bytes(480, 360), "image/png")})
    assert r.status_code == 429
    # the scan budget is untouched by preview frames
    assert c.post("/v2/scans", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 202


def test_precheck_rejects_full_size_frames(make_client):
    c = make_client()
    r = c.post("/v2/precheck", files={"file": ("p.png", png_bytes(1600, 1200), "image/png")})
    assert r.status_code == 413


def _wait(c, sid):
    import time
    for _ in range(500):                      # up to ~10 s on a slow runner
        j = c.get(f"/v2/scans/{sid}?format=raw").json()
        if j["status"] == "ready":
            return j
        time.sleep(0.02)
    raise AssertionError("scan never finished")


def test_raw_poll_carries_recommendations_and_tags_reach_progress(make_client):
    c = make_client()
    r = c.post("/v2/scans", files={"file": ("a.png", png_bytes(), "image/png")},
               data={"subject_id": "s1", "tags": "stress,unknown"})
    j = _wait(c, r.json()["scan_id"])
    assert j["recommendations"]["status"] == "ok"
    p = c.get("/v2/subjects/s1/progress").json()
    assert p["usable_scans"] == 1 and p["timeline"][0]["tags"] == ["stress"]


def test_ingredient_check_endpoint(make_client):
    c = make_client()
    sid = c.post("/v2/scans", files={"file": ("a.png", png_bytes(), "image/png")}).json()["scan_id"]
    _wait(c, sid)
    r = c.post("/v2/ingredients/check", json={"ingredients": "Aqua, Niacinamide", "scan_id": sid})
    assert r.status_code == 200 and "niacinamide" in r.json()["found"]
    assert c.post("/v2/ingredients/check", json={"ingredients": ""}).status_code == 400


def test_features_script_is_served(make_client):
    c = make_client()
    r = c.get("/ui/features.js")
    assert r.status_code == 200 and "skin:result" in r.text
    assert '/ui/features.js' in c.get("/scan").text        # "/" is the public homepage
    assert r.text.startswith('window.SKIN_FEATURES={"history": true};')
    off = make_client({"SUBJECT_HISTORY_ENABLED": "0"}).get("/ui/features.js")
    assert off.text.startswith('window.SKIN_FEATURES={"history": false};')


def test_timing_is_reported_per_model(tmp_path, monkeypatch):
    from serve.analyzer import SkinAnalyzer
    from tests.test_overlay import BOX, SYNTH, StubRegions, StubWrinkle
    a = SkinAnalyzer(checkpoint_dir=str(tmp_path))
    a.models = {"wrinkle": StubWrinkle().eval(), "oily_seg": StubRegions().eval()}
    a.sizes = {"wrinkle": 256, "oily_seg": 128}
    a.loaded, a.missing = ["wrinkle", "oily_seg"], []
    monkeypatch.setattr(a, "_detect_face", lambda img: (BOX, None))
    t = a.analyze(SYNTH)["_timing_ms"]
    assert {"detect_and_quality", "wrinkle", "oily_seg", "overlays", "total"} <= set(t)
    assert t["total"] >= t["wrinkle"] >= 0


def test_torch_threads_env_pins_cpu_threads(tmp_path, monkeypatch):
    from serve.analyzer import SkinAnalyzer
    before = torch.get_num_threads()
    try:
        monkeypatch.setenv("TORCH_THREADS", "2")
        SkinAnalyzer(checkpoint_dir=str(tmp_path), device="cpu")
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)
