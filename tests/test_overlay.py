"""
Face-map overlay: the segmentation masks drawn back on the user's photo.

What has to be true for the overlay to be honest:
  1. every axis-aligned crop regime has a rectangle, and slicing the photo with it gives
     exactly the crop the model was fed (so a mask lands where the model looked);
  2. the analyzer's per-model rectangle mirrors its per-model crop, fallbacks included;
  3. a mask feature at a known place in crop space comes back at the matching place on the
     photo after the PNG round trip;
  4. turning overlays off changes no score, and the layers never reach stored history.

No real weights: the two segmenters are replaced by tiny modules with a known output.
"""
from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from serve.analyzer import _CROP_RECTS, _CROP_REGIMES, SkinAnalyzer, _slice

SYNTH = (np.random.RandomState(0).rand(600, 800, 3) * 255).astype(np.uint8)
BOX = (240.0, 150.0, 320.0, 300.0)  # x, y, w, h


def _alpha(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert im is not None and im.ndim == 3 and im.shape[2] == 4
    return im[:, :, 3]


# ---------------------------------------------------------------------------
# 1. rectangles match crops
# ---------------------------------------------------------------------------
def test_every_axis_aligned_regime_has_a_rect():
    assert set(_CROP_RECTS) == {k for k in _CROP_REGIMES if not k.startswith("aligned")}


@pytest.mark.parametrize("regime", sorted(_CROP_RECTS))
@pytest.mark.parametrize("box", [BOX, (0.0, 0.0, 700.0, 590.0), (790.0, 590.0, 30.0, 30.0)])
def test_rect_slices_exactly_the_crop(regime, box):
    crop = _CROP_REGIMES[regime](SYNTH, box, None)
    rect = _CROP_RECTS[regime](SYNTH, box, None)
    if crop is None:
        assert rect is None
    else:
        assert np.array_equal(_slice(SYNTH, rect), crop)


# ---------------------------------------------------------------------------
# 2-4. through the analyzer, with stub segmenters
# ---------------------------------------------------------------------------
class StubWrinkle(nn.Module):
    """A 6-px horizontal 'wrinkle' across the middle row band of the crop."""

    def forward(self, x):
        s = x.shape[-1]
        out = torch.full((1, 1, s, s), -10.0)
        out[..., s // 2 - 3: s // 2 + 3, :] = 10.0
        return out


class StubRegions(nn.Module):
    """Top 30% of the crop = t_zone (1), next 40% = rest of face (2), bottom = background."""

    def forward(self, x):
        s = x.shape[-1]
        out = torch.zeros((1, 3, s, s))
        out[:, 0] = 1.0
        out[:, 1, : int(0.3 * s)] = 5.0
        out[:, 2, int(0.3 * s): int(0.7 * s)] = 5.0
        return out


@pytest.fixture
def analyzer(tmp_path, monkeypatch):
    a = SkinAnalyzer(checkpoint_dir=str(tmp_path))        # empty dir: nothing loads, no network
    a.models = {"wrinkle": StubWrinkle().eval(), "oily_seg": StubRegions().eval()}
    a.sizes = {"wrinkle": 256, "oily_seg": 128}
    a.loaded = ["wrinkle", "oily_seg"]
    a.missing = []
    monkeypatch.setattr(a, "_detect_face", lambda img: (BOX, None))
    return a


def test_rect_for_mirrors_crop_for(analyzer):
    for key in ("wrinkle", "oily_seg"):
        for box in (BOX, None, (0.0, 0.0, 5.0, 5.0)):
            rect = analyzer._rect_for(key, SYNTH, box, None)
            assert np.array_equal(_slice(SYNTH, rect), analyzer._crop_for(key, SYNTH, box, None))


def test_rotating_regime_gets_no_layer(analyzer):
    analyzer.crop_regime["wrinkle"] = "aligned1.0"
    out = analyzer.analyze(SYNTH)
    ids = [l["id"] for l in out["overlays"]["layers"]]
    assert "wrinkle" not in ids and "wrinkle" in out["overlays"]["skipped"]
    assert "t_zone" in ids                                  # the other model is unaffected


def test_layers_land_where_the_model_looked(analyzer):
    out = analyzer.analyze(SYNTH)
    ov = out["overlays"]
    assert ov["image_size"] == [800, 600]
    layers = {l["id"]: l for l in ov["layers"]}
    assert set(layers) == {"wrinkle", "t_zone", "face_rest"}

    serve = list(_CROP_RECTS["serve"](SYNTH, BOX, None))
    for l in layers.values():
        assert l["bbox"] == serve                           # the crop the segmenters were fed
        a = _alpha(l["png"])
        assert [a.shape[1], a.shape[0]] == l["size"]
        cw, ch = serve[2] - serve[0], serve[3] - serve[1]
        assert abs(a.shape[1] / a.shape[0] - cw / ch) < 0.02  # aspect preserved

    # wrinkle band is the middle rows of the crop, and only those
    a = _alpha(layers["wrinkle"]["png"]).astype(float) / 255
    rows = a.mean(axis=1)
    lit = np.where(rows > 0.5)[0] / len(rows)
    assert lit.size and 0.45 < lit.min() and lit.max() < 0.55

    # t_zone is the top 30%, rest-of-face the 30-70% band
    t = _alpha(layers["t_zone"]["png"]).mean(axis=1) / 255
    r = _alpha(layers["face_rest"]["png"]).mean(axis=1) / 255
    n = len(t)
    assert t[: int(0.25 * n)].min() > 0.9 and t[int(0.35 * n):].max() < 0.1
    assert r[int(0.35 * n): int(0.65 * n)].min() > 0.9 and r[: int(0.25 * n)].max() < 0.1

    assert layers["wrinkle"]["default_on"] and layers["t_zone"]["default_on"]
    assert layers["face_rest"]["default_on"] is False
    assert layers["t_zone"]["percent"] == out["oily_regions"]["t_zone_percent_of_face"]
    assert layers["wrinkle"]["percent"] == out["wrinkle"]["coverage_percent"]


def test_overlays_off_changes_no_score(analyzer):
    on, off = analyzer.analyze(SYNTH), analyzer.analyze(SYNTH, overlays=False)
    assert "overlays" in on and "overlays" not in off
    on.pop("overlays")
    for d in (on, off):                      # wall-clock timings always differ run to run
        d.pop("_timing_ms", None)
    assert on == off
    assert "_mask" not in off["wrinkle"] and "_mask" not in off["oily_regions"]


def test_no_face_overlay_covers_whole_photo(analyzer, monkeypatch):
    monkeypatch.setattr(analyzer, "_detect_face", lambda img: (None, None))
    out = analyzer.analyze(SYNTH)
    assert all(l["bbox"] == [0, 0, 800, 600] for l in out["overlays"]["layers"])


def test_overlay_payload_is_small(analyzer):
    big = np.zeros((3000, 4000, 3), np.uint8)
    analyzer._detect_face = lambda img: ((1200.0, 600.0, 1600.0, 1800.0), None)
    out = analyzer.analyze(big)
    for l in out["overlays"]["layers"]:
        assert max(l["size"]) <= 768
        assert len(l["png"]) < 60_000
