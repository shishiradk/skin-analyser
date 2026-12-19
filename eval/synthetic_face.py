"""
Synthetic test faces and controlled "injections" for the rule-based measurements in
serve/concerns.py.

What this can and cannot show. Injecting a known change (a 6 L* darker under-eye band, twelve
4 mm spots) and checking the measurement recovers it tests that the CODE measures what it says
it measures, and how far global lighting changes move it. It says nothing about whether the
measurement agrees with how a person or a dermatologist would grade the same face - that needs
real graded photos (eval/probe_new_concerns.py).

The synthetic face is drawn directly in the canonical frame (landmarks = concerns.TEMPLATE x
scale), so no face detector is needed and the tests run anywhere.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from serve import concerns as C


def synthetic_face(skin_lab: Sequence[float] = (66.0, 11.0, 17.0), scale: float = 1.0,
                   noise: float = 1.2, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """(RGB uint8 image, 5x2 landmarks). Even skin with fine noise, dark eyes/brows/hair,
    red lips. `scale` multiplies the canonical size (scale 2 -> 320 px between the eyes)."""
    rng = np.random.default_rng(seed)
    n = int(round(C.CANON * scale))
    u, ey, cx = C.U * scale, C.EYE_Y * scale, 256.0 * scale
    lab = np.empty((n, n, 3), np.float64)
    lab[...] = skin_lab
    tex = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 0.8 * scale)
    tex /= tex.std() + 1e-9
    lab[..., 0] += noise * tex
    def ell(cxx, cyy, rx, ry, val):
        m = np.zeros((n, n), np.uint8)
        cv2.ellipse(m, (int(cxx), int(cyy)), (int(rx), int(ry)), 0, 0, 360, 1, -1)
        lab[m > 0] = val
    for e in C.EYE_X:
        e *= scale
        ell(e, ey, 0.26 * u, 0.09 * u, (35.0, 2.0, 4.0))            # eye
        ell(e, ey - 0.30 * u, 0.30 * u, 0.05 * u, (28.0, 4.0, 10.0))  # brow
    ell(cx, ey + 1.16 * u, 0.42 * u, 0.12 * u, (48.0, 32.0, 14.0))   # lips
    for dx in (-0.12, 0.12):
        ell(cx + dx * u, ey + 0.66 * u, 0.05 * u, 0.03 * u, (30.0, 10.0, 8.0))  # nostrils
    lab[: int(ey - 0.95 * u)] = (25.0, 5.0, 12.0)                    # hair above the forehead
    lm = C.TEMPLATE * scale
    return C.lab_to_srgb(lab), lm.astype(np.float32)


def _canon_to_image(mask_canon: np.ndarray, M: np.ndarray, shape) -> np.ndarray:
    Mi = cv2.invertAffineTransform(M)
    return cv2.warpAffine(mask_canon.astype(np.float32), Mi, (shape[1], shape[0]),
                          flags=cv2.INTER_LINEAR, borderValue=0)


def shift_lab(img: np.ndarray, weight: np.ndarray, dL=0.0, da=0.0, db=0.0) -> np.ndarray:
    """Add (dL, da, db) scaled by `weight` (HxW, 0..1) to the image in CIELAB."""
    lab = C.srgb_to_lab(img)
    lab[..., 0] += dL * weight
    lab[..., 1] += da * weight
    lab[..., 2] += db * weight
    out = C.lab_to_srgb(lab)
    keep = weight <= 0
    out[keep] = img[keep]
    return out


def under_eye_weight(M: np.ndarray, shape) -> np.ndarray:
    R = C.region_masks()
    m = ((R["under_eye_l"] > 0) | (R["under_eye_r"] > 0)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 3.0)
    m = np.clip(m * 1.3, 0, 1)
    return _canon_to_image(m, M, shape)


def spot_centres(n_spots: int, seed: int = 1, scale: float = 1.0) -> List[Tuple[float, float]]:
    """Random spot centres (canonical px at scale 1) on cheeks/forehead/chin, kept apart."""
    rng = np.random.default_rng(seed)
    R = C.region_masks()
    ok = ((R["cheek_l"] > 0) | (R["cheek_r"] > 0) | (R["forehead"] > 0) | (R["chin"] > 0)) & ~(R["exclude"] > 0)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    ys, xs = np.nonzero(ok)
    pts: List[Tuple[float, float]] = []
    tries = 0
    while len(pts) < n_spots and tries < 10000:
        tries += 1
        i = rng.integers(len(xs))
        p = (float(xs[i]), float(ys[i]))
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 30 for q in pts):
            pts.append(p)
    return pts


def spots_weight(M: np.ndarray, shape, centres, diam_mm: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Soft discs (diameter in mm, via the 63 mm inter-ocular assumption). Returns (weight in
    image px, binary truth mask in canonical px)."""
    m = np.zeros((C.CANON, C.CANON), np.float32)
    px_per_mm = C.U / C.MM_PER_IOD
    for (x, y), d in zip(centres, diam_mm):
        r = max(0.6, d * px_per_mm / 2.0)
        cv2.circle(m, (int(round(x)), int(round(y))), int(round(r)), 1.0, -1, lineType=cv2.LINE_AA)
    truth = m > 0.5
    m = cv2.GaussianBlur(m, (0, 0), 0.6)
    return np.clip(_canon_to_image(m, M, shape) * 1.15, 0, 1), truth


def region_weight(M: np.ndarray, shape, names: Sequence[str], frac: float = 1.0, seed: int = 2):
    """Soft blob covering about `frac` of the named regions, plus its canonical truth mask."""
    R = C.region_masks()
    m = np.zeros((C.CANON, C.CANON), bool)
    for nme in names:
        m |= R[nme] > 0
    m &= ~(R["exclude"] > 0)
    if frac < 1.0:
        ys, xs = np.nonzero(m)
        cy, cxx = float(ys.mean()), float(xs.mean())
        keep = np.zeros_like(m)
        rr = 5.0
        while keep.sum() < frac * m.sum() and rr < 300:
            keep = m & (((np.arange(C.CANON)[:, None] - cy) ** 2 + (np.arange(C.CANON)[None, :] - cxx) ** 2) < rr ** 2)
            rr += 2.0
        m = keep
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3.0)
    return _canon_to_image(w, M, shape), m


def pores_weight(M2: np.ndarray, shape, per_cm2: float, scale: float = 2.0, seed: int = 3,
                 diam_mm: float = 0.35) -> np.ndarray:
    """Random dark pits at a given density on the nose and cheeks (canonical scale `scale`)."""
    rng = np.random.default_rng(seed)
    R = C.region_masks(scale)
    m = ((R["nose"] > 0) | (R["cheek_l"] > 0) | (R["cheek_r"] > 0)) & ~(R["exclude"] > 0)
    mm_px = C.MM_PER_IOD / (C.U * scale)
    area_cm2 = m.sum() * mm_px ** 2 / 100.0
    k = int(round(per_cm2 * area_cm2))
    ys, xs = np.nonzero(m)
    w = np.zeros(m.shape, np.float32)
    r = max(0.5, diam_mm / mm_px / 2.0)
    for i in rng.integers(len(xs), size=k):
        cv2.circle(w, (int(xs[i]), int(ys[i])), int(round(r)), 1.0, -1)
    w = cv2.GaussianBlur(w, (0, 0), 0.5)
    Mi = cv2.invertAffineTransform(M2)
    return np.clip(cv2.warpAffine(w, Mi, (shape[1], shape[0]), flags=cv2.INTER_LINEAR) * 1.2, 0, 1)


def exposure(img: np.ndarray, gain: float) -> np.ndarray:
    """Scale linear light by `gain` (an exposure change), back to sRGB."""
    c = img.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) * gain
    lin = np.clip(lin, 0, 1)
    out = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def white_balance(img: np.ndarray, r: float, b: float) -> np.ndarray:
    """Multiply the red and blue channels in linear light (r>1, b<1 = warmer light)."""
    c = img.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lin[..., 0] *= r
    lin[..., 2] *= b
    lin = np.clip(lin, 0, 1)
    out = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def phone_pipeline(img: np.ndarray, noise: float = 2.0, jpeg: int = 85, seed: int = 0) -> np.ndarray:
    """Sensor-ish noise plus JPEG, so a clean image is not unrealistically easy."""
    rng = np.random.default_rng(seed)
    x = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
