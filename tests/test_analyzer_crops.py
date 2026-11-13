"""
Tests for the crop-regime path — the single biggest accuracy fix in the project (nb-09).

No model weights required: we test pure functions and a refactored metadata reader.
Every entry in _CROP_REGIMES must produce a valid crop on a synthetic image and degrade
gracefully when landmarks are missing.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np
import pytest

from serve.analyzer import (
    DEFAULT_CROP_REGIME,
    SkinAnalyzer,
    _CROP_REGIMES,
    _clip_crop,
    _crop_aligned,
    _crop_box,
    _crop_serve,
    _crop_sq,
    _read_age_meta,
)
from serve.schema import _age_uncertainty

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SYNTH = np.full((600, 800, 3), 128, dtype=np.uint8)
BOX = (240.0, 150.0, 320.0, 300.0)  # x, y, w, h
LM = np.array([
    [280.0, 260.0],   # right eye
    [480.0, 260.0],   # left eye
    [380.0, 320.0],   # nose
    [310.0, 380.0],   # right mouth corner
    [450.0, 380.0],   # left mouth corner
], dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Every regime on a synthetic image — never raises, returns ndarray or None
# ---------------------------------------------------------------------------

class TestRegimesOnSyntheticImage:
    """Every entry in _CROP_REGIMES must produce a crop (or None) without raising."""

    @pytest.mark.parametrize("regime_name", sorted(_CROP_REGIMES.keys()))
    def test_no_crash_with_landmarks(self, regime_name):
        fn = _CROP_REGIMES[regime_name]
        result = fn(SYNTH, BOX, LM)
        assert result is None or isinstance(result, np.ndarray)

    @pytest.mark.parametrize("regime_name", sorted(_CROP_REGIMES.keys()))
    def test_no_crash_without_landmarks(self, regime_name):
        fn = _CROP_REGIMES[regime_name]
        result = fn(SYNTH, BOX, None)
        assert result is None or isinstance(result, np.ndarray)

    @pytest.mark.parametrize("regime_name", sorted(_CROP_REGIMES.keys()))
    def test_returns_same_regardless_of_landmarks(self, regime_name):
        """Aligned regimes degrade to the unrotated square, not crash."""
        fn = _CROP_REGIMES[regime_name]
        r_with = fn(SYNTH, BOX, LM)
        r_without = fn(SYNTH, BOX, None)
        if r_with is None:
            assert r_without is None
        else:
            assert r_without is not None
            assert r_with.shape == r_without.shape


# ---------------------------------------------------------------------------
# 2. Geometry of specific regimes
# ---------------------------------------------------------------------------

class TestCropGeometry:
    def test_sq10_is_square_with_side_max_wh(self):
        crop = _crop_sq(1.0)(SYNTH, BOX, None)
        assert crop is not None
        h, w = crop.shape[:2]
        assert h == w
        expected_side = int(max(BOX[2], BOX[3]))
        assert h == expected_side

    def test_box_crop_equals_raw_box(self):
        crop = _crop_box(SYNTH, BOX, None)
        assert crop is not None
        h, w = crop.shape[:2]
        assert w == int(BOX[2]) and h == int(BOX[3])

    def test_serve_crop_expansion(self):
        bx, by, bw, bh = BOX
        crop = _crop_serve(SYNTH, BOX, None)
        assert crop is not None
        h, w = crop.shape[:2]
        expected_w = int(min(800, bx + 1.25 * bw) - max(0, bx - 0.25 * bw))
        expected_h = int(min(600, by + 1.20 * bh) - max(0, by - 0.45 * bh))
        assert w == expected_w
        assert h == expected_h

    def test_aligned_without_lm_degrades_to_square(self):
        crop_aligned = _crop_aligned(1.0)(SYNTH, BOX, None)
        crop_sq = _crop_sq(1.0)(SYNTH, BOX, None)
        assert crop_aligned is not None and crop_sq is not None
        np.testing.assert_array_equal(crop_aligned, crop_sq)

    def test_sq_crop_scales_with_k(self):
        small = _crop_sq(1.0)(SYNTH, BOX, None)
        large = _crop_sq(1.4)(SYNTH, BOX, None)
        assert small is not None and large is not None
        assert large.shape[0] > small.shape[0]


# ---------------------------------------------------------------------------
# 3. _clip_crop returns None below 24 px
# ---------------------------------------------------------------------------

class TestClipCrop:
    def test_returns_none_when_width_below_24(self):
        tiny = SYNTH[100:200, 10:18]  # 8 px wide
        assert _clip_crop(tiny, 0, 0, 8, 100) is None

    def test_returns_none_when_height_below_24(self):
        tiny = SYNTH[10:18, 100:200]  # 8 px tall
        assert _clip_crop(tiny, 0, 0, 100, 8) is None

    def test_returns_crop_when_both_above_24(self):
        result = _clip_crop(SYNTH, 0, 0, 100, 100)
        assert result is not None
        assert result.shape == (100, 100, 3)

    def test_clips_to_frame_boundaries(self):
        result = _clip_crop(SYNTH, -50, -50, 50, 50)
        assert result is not None
        h, w = result.shape[:2]
        assert h == 50 and w == 50

    def test_exactly_24_returns_crop(self):
        result = _clip_crop(SYNTH, 0, 0, 24, 24)
        assert result is not None
        assert result.shape[:2] == (24, 24)

    def test_23_returns_none(self):
        result = _clip_crop(SYNTH, 0, 0, 23, 24)
        assert result is None


# ---------------------------------------------------------------------------
# 4. _crop_for dispatches correctly
# ---------------------------------------------------------------------------

class TestCropFor:
    def test_uses_checkpoint_regime_when_set(self):
        a = SkinAnalyzer.__new__(SkinAnalyzer)
        a.crop_regime = {"age": "sq1.0"}
        crop = a._crop_for("age", SYNTH, BOX, LM)
        assert crop is not None
        expected = _crop_sq(1.0)(SYNTH, BOX, LM)
        np.testing.assert_array_equal(crop, expected)

    def test_uses_default_regime_when_not_set(self):
        a = SkinAnalyzer.__new__(SkinAnalyzer)
        a.crop_regime = {}
        crop = a._crop_for("age", SYNTH, BOX, LM)
        assert crop is not None
        expected = _crop_serve(SYNTH, BOX, LM)
        np.testing.assert_array_equal(crop, expected)

    def test_returns_whole_image_when_box_is_none(self):
        a = SkinAnalyzer.__new__(SkinAnalyzer)
        a.crop_regime = {}
        crop = a._crop_for("age", SYNTH, None, None)
        np.testing.assert_array_equal(crop, SYNTH)

    def test_returns_whole_image_when_crop_degenerates(self):
        a = SkinAnalyzer.__new__(SkinAnalyzer)
        a.crop_regime = {}
        small_box = (0.0, 0.0, 5.0, 5.0)  # too small -> _clip_crop returns None
        crop = a._crop_for("age", SYNTH, small_box, None)
        np.testing.assert_array_equal(crop, SYNTH)

    def test_key_not_in_dict_gets_default(self):
        a = SkinAnalyzer.__new__(SkinAnalyzer)
        a.crop_regime = {"wrinkle": "box"}
        crop = a._crop_for("age", SYNTH, BOX, None)
        assert crop is not None
        expected = _crop_serve(SYNTH, BOX, None)
        np.testing.assert_array_equal(crop, expected)


# ---------------------------------------------------------------------------
# 5. _read_age_meta — factored from _load_all
# ---------------------------------------------------------------------------

class TestReadAgeMeta:
    def test_known_regime_stored(self):
        ckpt = {"crop_regime": "sq1.0", "mae": 4.15,
                "mae_by_decade": {20: 2.81, 30: 3.94}}
        mae, by_decade, regime = _read_age_meta(ckpt)
        assert mae == 4.15
        assert by_decade == {20: 2.81, 30: 3.94}
        assert regime == "sq1.0"

    def test_unknown_regime_returns_none(self):
        ckpt = {"crop_regime": "totally_fake"}
        mae, by_decade, regime = _read_age_meta(ckpt)
        assert regime is None

    def test_missing_regime_returns_none(self):
        ckpt = {}
        mae, by_decade, regime = _read_age_meta(ckpt)
        assert regime is None

    def test_mae_int_coercion(self):
        ckpt = {"mae": 4}
        mae, _, _ = _read_age_meta(ckpt)
        assert isinstance(mae, float)
        assert mae == 4.0

    def test_int_keys_coerced_in_by_decade(self):
        ckpt = {"mae_by_decade": {20: 2.81, "30": 3.94}}
        _, by_decade, _ = _read_age_meta(ckpt)
        assert by_decade == {20: 2.81, 30: 3.94}

    def test_no_mae_key(self):
        ckpt = {"crop_regime": "box"}
        mae, by_decade, regime = _read_age_meta(ckpt)
        assert mae is None
        assert by_decade is None
        assert regime == "box"

    def test_non_dict_ckpt(self):
        mae, by_decade, regime = _read_age_meta(None)
        assert mae is None and by_decade is None and regime is None

    def test_unknown_regime_emits_warning(self):
        ckpt = {"crop_regime": "bad_regime"}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _read_age_meta(ckpt)
            assert any("bad_regime" in str(x.message) for x in w)


# ---------------------------------------------------------------------------
# 6. schema._age_uncertainty
# ---------------------------------------------------------------------------

class TestAgeUncertainty:
    def test_known_decade_lookup(self):
        result = _age_uncertainty(25, {20: 2.81}, 4.15)
        assert result["uncertainty"] == 3  # round(2.81) = 3
        assert "2.81" in result["uncertainty_basis"]
        assert "4.15" in result["uncertainty_basis"]

    def test_fallback_to_module_table(self):
        result = _age_uncertainty(25, None, 4.15)
        assert result["uncertainty"] >= 1
        assert isinstance(result["uncertainty_basis"], str)

    def test_clamps_to_0_90(self):
        result = _age_uncertainty(100, {20: 2.0}, 4.0)
        assert "uncertainty" in result

    def test_zero_age(self):
        result = _age_uncertainty(0, {0: 1.82}, 4.0)
        assert result["uncertainty"] == 2


# --------------------------------------------------------------------------- age ensemble
from serve.analyzer import _read_ensemble_meta, SkinAnalyzer  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def _ens_ckpt(**over):
    ck = {"model_state": {}, "crop_regime": "sq1.0", "mae": 4.188,
          "ensemble_with": "age_volo_v3_final.pt", "ensemble_mae": 4.0713,
          "ensemble_mae_by_decade": {"20": 2.89, "30": 4.47}, "ensemble_gain_vs_v3": 0.0749,
          "ensemble_gain_ci95": [0.0336, 0.116], "ensemble_method": "mean of the two expected ages"}
    ck.update(over)
    return ck


class TestReadEnsembleMeta:
    def test_reads_when_partner_matches(self):
        m = _read_ensemble_meta(_ens_ckpt(), "age_volo_v3_final.pt")
        assert m["mae"] == 4.07 and m["with"] == "age_volo_v3_final.pt"
        assert m["mae_by_decade"] == {20: 2.89, 30: 4.47}          # keys coerced to int
        assert m["gain_ci95"] == [0.0336, 0.116]

    def test_none_when_partner_differs(self):
        # the pair's MAE is a property of the PAIR; a different primary has no honest number
        assert _read_ensemble_meta(_ens_ckpt(), "age_volo_mivolo_final.pt") is None

    def test_none_when_no_primary_or_no_mae(self):
        assert _read_ensemble_meta(_ens_ckpt(), None) is None
        assert _read_ensemble_meta(_ens_ckpt(ensemble_mae=None), "age_volo_v3_final.pt") is None
        assert _read_ensemble_meta({"model_state": {}}, "age_volo_v3_final.pt") is None
        assert _read_ensemble_meta("not a dict", "age_volo_v3_final.pt") is None


class _FixedLogits(nn.Module):
    """Puts all probability mass on one age bin, so the expected age is exactly that bin."""
    def __init__(self, age: int, bins: int = 101):
        super().__init__()
        self.age, self.bins = age, bins
    def forward(self, x):
        out = torch.full((x.shape[0], self.bins), -30.0)
        out[:, self.age] = 30.0
        return out


def _bare_analyzer(**attrs) -> SkinAnalyzer:
    a = SkinAnalyzer.__new__(SkinAnalyzer)
    a.device = torch.device("cpu"); a.models = {}; a.sizes = {}; a.crop_regime = {}
    a.age_mae_years = 4.15; a.age_mae_by_decade = {20: 2.81}; a.age_ensemble = None
    for k, v in attrs.items():
        setattr(a, k, v)
    return a


IMG = np.full((64, 64, 3), 128, np.uint8)


class TestEstimateAge:
    def test_single_member_reports_its_own_mae(self):
        a = _bare_analyzer(models={"age": _FixedLogits(30)}, sizes={"age": 224}, crop_regime={"age": "serve"})
        r = a._estimate_age({"age": IMG})
        assert r["predicted_age"] == 30.0 and r["mae_years"] == 4.15 and r["crop_regime"] == "serve"
        assert "ensemble" not in r and r["mae_by_decade"] == {20: 2.81}

    def test_two_members_average_and_use_pair_mae(self):
        a = _bare_analyzer(models={"age": _FixedLogits(30), "age_alt": _FixedLogits(36)},
                           sizes={"age": 224, "age_alt": 224},
                           crop_regime={"age": "serve", "age_alt": "sq1.0"},
                           age_ensemble={"mae": 4.07, "mae_by_decade": {30: 4.47}, "method": "mean",
                                         "gain_vs_primary": 0.0749, "gain_ci95": [0.03, 0.12], "measured_on": "x"})
        r = a._estimate_age({"age": IMG, "age_alt": IMG})
        assert r["predicted_age"] == 33.0                            # mean of 30 and 36
        assert r["mae_years"] == 4.07 and r["mae_by_decade"] == {30: 4.47}
        assert r["ensemble"]["members"]["age"]["predicted_age"] == 30.0
        assert r["ensemble"]["members"]["age_alt"] == {"predicted_age": 36.0, "crop_regime": "sq1.0"}
        assert r["ensemble"]["gain_ci95"] == [0.03, 0.12]

    def test_alt_loaded_but_no_ensemble_meta_falls_back_to_single(self):
        # the loader never lets this state happen, but the estimator must still be safe
        a = _bare_analyzer(models={"age": _FixedLogits(30), "age_alt": _FixedLogits(36)},
                           sizes={"age": 224, "age_alt": 224}, age_ensemble=None)
        r = a._estimate_age({"age": IMG, "age_alt": IMG})
        # an unmeasured combination is never averaged: the primary is served with ITS mae
        assert r["predicted_age"] == 30.0 and r["mae_years"] == 4.15 and "ensemble" not in r

    def test_three_members_average_when_trio_was_measured(self):
        a = _bare_analyzer(models={"age": _FixedLogits(30), "age_alt": _FixedLogits(36),
                                   "age_v2": _FixedLogits(24)},
                           sizes={"age": 224, "age_alt": 224, "age_v2": 224},
                           crop_regime={"age": "serve", "age_alt": "sq1.0", "age_v2": "serve"},
                           age_ensemble={"mae": 4.18, "mae_by_decade": {20: 2.71}, "method": "mean of three",
                                         "n_members": 3})
        r = a._estimate_age({"age": IMG, "age_alt": IMG, "age_v2": IMG})
        assert r["predicted_age"] == 30.0                            # mean of 30, 36, 24
        assert r["mae_years"] == 4.18 and r["mae_by_decade"] == {20: 2.71}
        assert set(r["ensemble"]["members"]) == {"age", "age_alt", "age_v2"}

    def test_trio_meta_with_a_member_missing_serves_primary_only(self):
        a = _bare_analyzer(models={"age": _FixedLogits(30), "age_alt": _FixedLogits(36),
                                   "age_v2": _FixedLogits(24)},
                           sizes={"age": 224, "age_alt": 224, "age_v2": 224},
                           age_ensemble={"mae": 4.18, "mae_by_decade": None, "method": "m", "n_members": 3})
        r = a._estimate_age({"age": IMG, "age_alt": IMG})          # v2 crop absent
        assert r["predicted_age"] == 30.0 and r["mae_years"] == 4.15 and "ensemble" not in r


class TestMatchCrop:
    """`match0.21`: the face box fills ~21% of the crop, whatever the upload's framing."""
    f = staticmethod(lambda img, box: __import__("serve.analyzer", fromlist=["_CROP_REGIMES"])
                     ._CROP_REGIMES["match0.21"](img, box, None))

    def test_wide_webcam_frame_is_cropped_to_training_framing(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        box = (600.0, 300.0, 100.0, 100.0)                  # face = 1% of the frame
        c = self.f(img, box)
        assert c.shape[0] == c.shape[1]
        assert abs(100 * 100 / (c.shape[0] * c.shape[1]) - 0.21) < 0.01

    def test_tightly_framed_photo_is_returned_whole(self):
        img = np.zeros((640, 640, 3), np.uint8)
        c = self.f(img, (170.0, 170.0, 300.0, 300.0))       # face = 22% already
        assert c is img

    def test_face_near_edge_stays_inside_the_image(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        c = self.f(img, (0.0, 0.0, 120.0, 120.0))
        assert c is not None and c.shape[0] == c.shape[1] and c.shape[0] < 720


class TestTrioMeta:
    PAIR = ["age_volo_v3_final.pt", "age_volo_v3_sq1.0_final.pt"]

    def test_accepts_exact_partner_list(self):
        m = _read_ensemble_meta({"ensemble_with": self.PAIR, "ensemble_mae": 4.18}, self.PAIR)
        assert m is not None and m["n_members"] == 3 and m["mae"] == 4.18

    def test_rejects_when_alt_did_not_load(self):
        assert _read_ensemble_meta({"ensemble_with": self.PAIR, "ensemble_mae": 4.18},
                                   [self.PAIR[0], None]) is None

    def test_rejects_other_partners(self):
        assert _read_ensemble_meta({"ensemble_with": self.PAIR, "ensemble_mae": 4.18},
                                   ["age_volo_mivolo_final.pt", self.PAIR[1]]) is None

    def test_pair_meta_still_reports_two_members(self):
        m = _read_ensemble_meta({"ensemble_with": self.PAIR[0], "ensemble_mae": 4.07}, self.PAIR[0])
        assert m["n_members"] == 2

    def test_missing_alt_crop_uses_primary_only(self):
        a = _bare_analyzer(models={"age": _FixedLogits(30), "age_alt": _FixedLogits(36)},
                           sizes={"age": 224, "age_alt": 224}, age_ensemble={"mae": 4.07, "mae_by_decade": None, "method": "mean"})
        r = a._estimate_age({"age": IMG})
        assert r["predicted_age"] == 30.0 and r["mae_years"] == 4.15 and "ensemble" not in r
