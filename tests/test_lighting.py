"""Contract tests for serve.lighting. These pin SAFETY properties (daylight untouched, bounded
correction, never raises). They do NOT prove the correction lowers age error on real night
photos - that needs a labelled low-light set."""
import numpy as np

from serve import lighting


def _flat(rgb, size=96):
    return np.full((size, size, 3), rgb, dtype=np.uint8)


def test_daylight_crop_is_returned_unchanged():
    img = _flat((190, 150, 125))              # R/B 1.52, luma ~155
    out, info = lighting.normalise_for_age(img)
    assert out is img and info["adjusted"] is False


def test_warm_lamp_cast_is_reduced():
    img = _flat((200, 140, 80))               # R/B 2.5, tungsten-like, bright enough
    out, info = lighting.normalise_for_age(img)
    assert info["warm_cast"] and info["adjusted"]
    before = img[..., 0].mean() / img[..., 2].mean()
    after = out[..., 0].astype(float).mean() / out[..., 2].astype(float).mean()
    assert after < before


def test_dark_crop_is_brightened_but_bounded():
    img = _flat((60, 45, 40))
    out, info = lighting.normalise_for_age(img)
    assert info["brightened"]
    assert out.mean() > img.mean()
    assert info["gamma"] >= lighting.GAMMA_FLOOR


def test_bad_input_never_raises():
    for bad in (None, np.zeros((4, 4), np.uint8), np.zeros((0, 0, 3), np.uint8),
                np.zeros((8, 8, 3), np.float32)):
        out, info = lighting.normalise_for_age(bad)
        assert info["adjusted"] is False
