"""Rule-based measurements (serve/concerns.py): skin tone (ITA) and the beta checks.

These test that each measurement recovers a KNOWN change injected into a synthetic face, holds
up under global lighting changes where it claims to, and abstains where it says it will. They do
not (and cannot) test agreement with human grades - eval/probe_new_concerns.py does that.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from serve import concerns as C
from serve import schema, store
from eval import synthetic_face as S


@pytest.fixture(scope="module")
def face():
    img, lm = S.synthetic_face((60.0, 11.0, 18.0), scale=1.25)
    return S.phone_pipeline(img), lm


def _beta(img, lm, key):
    return C.measure(img, lm, None)["beta"][key]


def test_lab_matches_textbook():
    red = C.srgb_to_lab(np.array([255.0, 0.0, 0.0]))
    assert np.allclose(red, [53.24, 80.09, 67.20], atol=0.05)
    assert np.allclose(C.srgb_to_lab(np.array([255.0, 255.0, 255.0])), [100, 0, 0], atol=0.01)


def test_lab_round_trip():
    rgb = np.random.default_rng(0).integers(0, 256, (50, 3)).astype(np.uint8)
    back = C.lab_to_srgb(C.srgb_to_lab(rgb))
    assert np.abs(back.astype(int) - rgb.astype(int)).max() <= 1


def test_ita_formula_and_bands():
    assert C.ita_degrees(50.0, 20.0) == pytest.approx(0.0)
    assert C.ita_degrees(70.0, 20.0) == pytest.approx(45.0)
    assert C.ita_degrees(60.0, 0.5) is None
    assert [C.ita_band(x) for x in (60, 50, 30, 20, 0, -40)] == [
        "very light", "light", "intermediate", "tan", "brown", "dark"]


def test_tone_recovers_true_ita(face):
    img, lm = face
    t = C.measure(img, lm, None)["skin_tone"]
    assert t["status"] == "ok"
    truth = math.degrees(math.atan2(60 - 50, 18))
    assert abs(t["ita_degrees"] - truth) < 2.5
    assert t["reliability"] == "ok"


def test_tone_flags_tinted_light(face):
    img, lm = face
    q = {"color_cast": {"tinted": True, "tint": "yellow / orange (warm indoor light)"}, "checks": []}
    t = C.measure(img, lm, q)["skin_tone"]
    assert t["reliability"] == "low" and any("tinted" in r for r in t["reliability_reasons"])


def test_tone_moves_with_exposure_and_says_so(face):
    """Documents the real limitation: ITA is NOT exposure-invariant."""
    img, lm = face
    a = C.measure(img, lm, None)["skin_tone"]["ita_degrees"]
    b = C.measure(S.exposure(img, 0.7), lm, None)["skin_tone"]["ita_degrees"]
    assert b < a - 5


def test_clean_face_reads_clean(face):
    img, lm = face
    r = C.measure(img, lm, None)["beta"]
    assert r["under_eye_darkness"]["darker_by_L"] < C.JND
    assert r["dark_spots"]["count"] <= 2
    assert r["redness"]["redder_area_percent"] < 1.0
    assert all(v["validated"] is False for v in r.values())


@pytest.mark.parametrize("k", [3, 6, 10])
def test_under_eye_recovers_injected_darkening(face, k):
    img, lm = face
    M, _ = C.align(lm)
    w = S.under_eye_weight(M, img.shape)
    r = _beta(S.shift_lab(img, w, dL=-k), lm, "under_eye_darkness")
    assert r["status"] == "ok"
    assert abs(r["darker_by_L"] - k) < 0.8


def test_under_eye_ignores_global_exposure(face):
    img, lm = face
    M, _ = C.align(lm)
    w = S.under_eye_weight(M, img.shape)
    a = _beta(S.shift_lab(img, w, dL=-6), lm, "under_eye_darkness")["darker_by_L"]
    b = _beta(S.exposure(S.shift_lab(img, w, dL=-6), 0.75), lm, "under_eye_darkness")["darker_by_L"]
    assert abs(a - b) < 0.8


def test_under_eye_abstains_on_uneven_light(face):
    img, lm = face
    M, _ = C.align(lm)
    R = C.region_masks()
    one_side = S._canon_to_image((R["under_eye_l"] > 0).astype(np.float32), M, img.shape)
    r = _beta(S.shift_lab(img, one_side, dL=-12), lm, "under_eye_darkness")
    assert r["status"] == "abstained" and "uneven" in r["reason"]


def test_under_eye_abstains_on_turned_head(face):
    img, lm = face
    r = C.measure(img, lm, {"pose": {"yaw_deg": 20.0}, "checks": []})["beta"]["under_eye_darkness"]
    assert r["status"] == "abstained"


def test_spots_found(face):
    img, lm = face
    M, _ = C.align(lm)
    centres = S.spot_centres(10, seed=3)
    w, _ = S.spots_weight(M, img.shape, centres, [4.0] * len(centres))
    r = _beta(S.shift_lab(img, w, dL=-10, db=3), lm, "dark_spots")
    assert 8 <= r["count"] <= 11


def test_red_patch_is_not_a_spot(face):
    img, lm = face
    M, _ = C.align(lm)
    centres = S.spot_centres(8, seed=4)
    w, _ = S.spots_weight(M, img.shape, centres, [4.0] * len(centres))
    r = _beta(S.shift_lab(img, w, dL=-6, da=14), lm, "dark_spots")
    assert r["count"] <= 2


def test_redness_rises_with_injected_patch_and_ignores_white_balance(face):
    img, lm = face
    M, _ = C.align(lm)
    w, _ = S.region_weight(M, img.shape, ["cheek_l"], frac=0.8)
    red = S.shift_lab(img, w, da=10)
    a = _beta(red, lm, "redness")["redder_area_percent"]
    assert a > 8.0
    b = _beta(S.white_balance(red, 1.12, 0.85), lm, "redness")["redder_area_percent"]
    assert abs(a - b) < 2.0


def test_pores_need_resolution(face):
    img, lm = face
    r = _beta(img, lm, "pores")
    assert r["status"] == "abstained" and "needs 260" in r["reason"]


def test_pores_count_rises_with_density():
    img, lm = S.synthetic_face((60.0, 11.0, 18.0), scale=2.0)
    img = S.phone_pipeline(img)
    M, _ = C.align(lm)
    vals = []
    for d in (0, 40, 100):
        im = S.shift_lab(img, S.pores_weight(M * 2.0, img.shape, d), dL=-8) if d else img
        vals.append(_beta(im, lm, "pores")["visible_per_cm2"])
    assert vals[0] < vals[1] < vals[2]


def test_no_landmarks_abstains_everything():
    img = np.full((300, 300, 3), 150, np.uint8)
    r = C.measure(img, None, None)
    assert r["skin_tone"]["status"] == "abstained"
    assert all(v["status"] == "abstained" for v in r["beta"].values())


def test_small_face_abstains(face):
    img, lm = face
    small = img[::4, ::4].copy()
    r = C.measure(small, lm / 4.0, None)
    assert r["beta"]["dark_spots"]["status"] == "abstained"


def test_layers_land_on_the_photo(face):
    img, lm = face
    M, _ = C.align(lm)
    w = S.under_eye_weight(M, img.shape)
    r = C.measure(S.shift_lab(img, w, dL=-8), lm, None)
    ids = {l["id"]: l for l in r["layers"]}
    assert "under_eye" in ids
    l = ids["under_eye"]
    x1, y1, x2, y2 = l["bbox"]
    assert 0 <= x1 < x2 <= img.shape[1] and 0 <= y1 < y2 <= img.shape[0]
    assert l["png"].startswith("data:image/png;base64,") and l["beta"] and l["default_on"] is False


def test_never_raises_on_garbage():
    img = np.zeros((40, 40, 3), np.uint8)
    lm = np.array([[1, 1], [1, 1], [1, 1], [1, 1], [1, 1]], np.float32)
    r = C.measure(img, lm, None)
    assert r["skin_tone"]["status"] == "abstained"


def test_schema_adds_tone_and_beta_metrics(face):
    img, lm = face
    raw = {"face_detected": True, "image_quality": {"usable": True, "checks": []}}
    c = C.measure(img, lm, None)
    raw.update(skin_tone=c["skin_tone"], beta=c["beta"])
    env = schema.normalise(raw)
    by = {m["id"]: m for m in env["metrics"]}
    assert by["skin_tone"]["type"] == "scalar" and by["skin_tone"]["validated"] is False
    assert by["under_eye_darkness"]["type"] == "beta" and by["under_eye_darkness"]["validated"] is False
    assert "pores" in env["abstained"]                       # this face is too small for pores
    assert "under_eye_darkness" in env["models"]
    summ = store._summary(env)
    assert summ["metrics"]["under_eye_darkness"]["beta"] is True


def test_catalogue_lists_rule_based_and_not_measured():
    cat = schema.catalogue()
    ids = {m["id"] for m in cat["rule_based"]}
    assert {"skin_tone", "under_eye_darkness", "dark_spots", "redness", "pores"} <= ids
    assert any("puffiness" in x for x in cat["not_measured"])


def test_dark_spots_have_their_own_lower_sharpness_limit():
    assert C._at_least("39", C.SPOT_SHARP_MIN)            # soft phone selfie: still counted
    for blurry in ("17", "unknown", None):
        assert not C._at_least(blurry, C.SPOT_SHARP_MIN)
