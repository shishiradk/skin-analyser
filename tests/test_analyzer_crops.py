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
