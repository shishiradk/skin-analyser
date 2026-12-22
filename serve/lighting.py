"""
Skin Analyser - conditional lighting normalisation for the AGE model (numpy + cv2 only).

WHY THIS EXISTS
---------------
The age checkpoints were trained on evenly lit, daylight-balanced portraits (UTKFace). Night
and indoor-lamp selfies are off-distribution in two ways the model reads as "older":

  * warm colour cast - tungsten/LED-warm light turns skin sallow and uneven;
  * under-exposure   - a dim face loses mid-tone detail and the model falls back on shape
                       cues (hollow cheeks, deep-set eyes) that skew old.

This module corrects ONLY those two, and ONLY when the crop is clearly outside the daylight
envelope. A well-lit daylight crop is returned UNCHANGED (same array object), so the validated
daylight accuracy cannot regress. The thresholds below are heuristics chosen from typical
skin chromaticity, NOT fitted on labelled night photos - measure before trusting the gain
(see tests/test_lighting.py for what is and is not guaranteed).

What it deliberately does not do: remove directional shadows (eye-bag / nasolabial shadows
from an overhead lamp) or sensor noise. Those need training-time augmentation, not a
test-time patch.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

# Daylight skin sits at roughly R/B 1.3-1.7; tungsten / warm LED pushes it past 2.0.
RB_DAYLIGHT_MAX = 1.7
RB_TRIGGER = 1.9          # act only when clearly warmer than daylight
RB_CORRECT_LIMIT = 1.35   # never rescale a channel by more than this (avoid wild casts)

LUMA_TRIGGER = 85.0       # mean face luminance below this counts as under-exposed
LUMA_TARGET = 105.0       # lower edge of the exposure band the age model saw in training
GAMMA_FLOOR = 0.6         # strongest brightening; lower amplifies noise more than it helps


def _luma(img: np.ndarray) -> float:
    return float(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).mean())


def normalise_for_age(crop_rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return (crop, info). `info["adjusted"]` is False and `crop` is the input object when
    nothing was out of range. Never raises: any failure returns the input untouched."""
    info: Dict[str, Any] = {"adjusted": False, "warm_cast": False, "brightened": False}
    try:
        if (crop_rgb is None or crop_rgb.ndim != 3 or crop_rgb.shape[2] != 3
                or crop_rgb.dtype != np.uint8 or crop_rgb.size == 0):
            return crop_rgb, info

        # centre region = skin; hair, background and collar would skew the cast estimate
        h, w = crop_rgb.shape[:2]
        centre = crop_rgb[h // 5: h - h // 5, w // 5: w - w // 5]
        if centre.size == 0:
            centre = crop_rgb
        mean_rgb = centre.reshape(-1, 3).mean(axis=0)
        r, b = float(mean_rgb[0]), float(max(mean_rgb[2], 1.0))
        rb = r / b
        luma = _luma(centre)
        info.update(rb_ratio=round(rb, 3), mean_luma=round(luma, 1))

        warm = rb > RB_TRIGGER
        dark = luma < LUMA_TRIGGER
        if not (warm or dark):
            return crop_rgb, info

        out = crop_rgb.astype(np.float32)
        if warm:
            # pull R/B back to the daylight ceiling, split between the two channels
            scale = min(RB_CORRECT_LIMIT, rb / RB_DAYLIGHT_MAX)
            half = float(np.sqrt(scale))
            out[..., 0] /= half
            out[..., 2] *= half
            info["warm_cast"] = True
        out = np.clip(out, 0, 255)

        if dark:
            cur = max(float(_luma(out.astype(np.uint8)[h // 5: h - h // 5, w // 5: w - w // 5])),
                      1.0)
            # gamma g solves (cur/255)^g * 255 = LUMA_TARGET
            g = float(np.log(LUMA_TARGET / 255.0) / np.log(cur / 255.0))
            g = float(np.clip(g, GAMMA_FLOOR, 1.0))
            if g < 0.999:
                out = 255.0 * np.power(out / 255.0, g)
                info["brightened"] = True
                info["gamma"] = round(g, 3)

        info["adjusted"] = info["warm_cast"] or info["brightened"]
        return np.clip(out, 0, 255).astype(np.uint8), info
    except Exception:  # a pre-processing helper must never take /analyze down
        return crop_rgb, {"adjusted": False, "warm_cast": False, "brightened": False}
