"""
Rule-based skin measurements that need no trained model: skin tone (ITA) plus four BETA
measurements (under-eye darkness, dark spots, uneven redness, visible pores).

WHY THIS FILE IS SEPARATE FROM THE MODELS
Every other number in this API comes from a network trained on real human labels. These do not:
no public dataset with usable labels exists for them (ROADMAP.md section 2 lists every dataset
that was checked and why each one fails). So nothing here is a model and nothing here is a
"grade". Each function measures one physical property of THIS photo, and says what it measured.

TWO KINDS OF OUTPUT
  * skin_tone   - a colour DESCRIPTOR (Individual Typology Angle). ITA is standard colorimetry
                  (Chardon et al. 1991; Del Bino & Bernerd 2013), so the arithmetic is not in
                  question. What IS in question is the camera: white balance and exposure move
                  it. The result carries the spread between face regions and the lighting
                  checks, and abstains when the light makes the number meaningless.
  * beta        - under_eye_darkness, dark_spots, redness, pores. Each is a WITHIN-FACE,
                  RELATIVE measurement (this part of your face vs the rest of your face). That
                  choice is deliberate: ROADMAP 2.1 and 2.3 measured ABSOLUTE colour indices
                  against 200 human grades and they failed, mostly because white balance,
                  exposure and camera differ between photos. A relative measure cancels most of
                  that. It has NOT been checked against human grades (that data is not
                  reachable from where this was built); eval/probe_new_concerns.py does that
                  check with kill criteria written down before it is run. Until it passes,
                  every beta result says `validated: false`, uses no severity grade, and is
                  meant for comparing your own scans under the same light, not for comparing
                  people.

NOT HERE ON PURPOSE
  * puffiness / eye bags - swelling is 3-D shape. One 2-D photo under unknown light cannot tell
                  a bulge from a shadow, and there is no labelled data to learn it from. The
                  consent-based collection kit (collect/, docs/DATA-COLLECTION.md) exists to
                  gather that data.
  * moisture, radiance - no evidence a photo measures them.

GEOMETRY
YuNet's 5 landmarks are mapped onto a fixed 512x512 "canonical" face with a similarity
transform, so every region below is defined once, in inter-ocular units (U = 160 px between the
eye centres). Distances in millimetres assume the average adult inter-pupillary distance of
63 mm, which is good to about +/-10% per person - so mm figures are approximate.
"""
from __future__ import annotations

import base64
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

CANON = 512
U = 160.0                      # canonical inter-ocular distance in px
EYE_Y = 200.0
EYE_X = (176.0, 336.0)         # image-left eye, image-right eye
MM_PER_IOD = 63.0              # average adult inter-pupillary distance (approximate)

# ArcFace's 112x112 5-point template, rescaled so the eyes are U apart at (176,200)/(336,200).
_ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                 [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
_S = U / (_ARC[1, 0] - _ARC[0, 0])
TEMPLATE = np.stack([(_ARC[:, 0] - 56.0) * _S + 256.0,
                     (_ARC[:, 1] - 51.6) * _S + EYE_Y], axis=1).astype(np.float32)

# Minimum NATIVE inter-ocular distance (px in the uploaded photo) for each measurement.
# Below these the detail being measured is smaller than a pixel of the original photo.
MIN_IOD = {"skin_tone": 40, "under_eye_darkness": 60, "redness": 60, "dark_spots": 110,
           "pores": 260}

# Status of each output, shown to the person. Change a beta entry only after
# eval/probe_new_concerns.py passes its pre-registered criteria on real graded photos.
STATUS = {
    "skin_tone": "descriptor",
    "under_eye_darkness": "beta",
    "dark_spots": "beta",
    "redness": "beta",
    "pores": "beta",
}

# Del Bino & Bernerd 2013 ITA bands (degrees).
ITA_BANDS = [(55.0, "very light"), (41.0, "light"), (28.0, "intermediate"), (10.0, "tan"),
             (-30.0, "brown"), (-1e9, "dark")]

# A colour difference of about 2.3 CIELAB units is the commonly quoted just-noticeable
# difference (Sharma, Digital Color Imaging Handbook, 2003). Used ONLY to word a relative
# difference ("not noticeably" vs "darker"); it is not a clinical cut-off.
JND = 2.3

# Spot size range (diameter, mm). Below 1.5 mm it is pores, grain or stubble at selfie range.
SPOT_MM = (1.5, 12.0)

# A dark, yellow-hued patch bigger than this share of the canonical canvas is hair, not a spot
# (a 12 mm spot is ~0.3% of the canvas).
HAIR_MIN_AREA_FRAC = 0.004


# ----------------------------------------------------------------------------
# colour
# ----------------------------------------------------------------------------
def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8/float RGB (..., 3) in sRGB -> CIELAB (D65), explicit maths so it can be checked
    against textbook values (tests/test_concerns.py does)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    e = 216.0 / 24389.0
    k = 24389.0 / 27.0
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Inverse of srgb_to_lab, to uint8 sRGB (clipped). Used by the synthetic checks."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    e, k = 216.0 / 24389.0, 24389.0 / 27.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > e, f ** 3, (116.0 * f - 16.0) / k)
    xyz = xyz * np.array([0.95047, 1.0, 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314],
                  [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    lin = np.clip(xyz @ m.T, 0.0, 1.0)
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(np.round(c * 255.0), 0, 255).astype(np.uint8)


def ita_degrees(L: float, b: float) -> Optional[float]:
    """Individual Typology Angle. None when b* is too close to zero to define it (grey or
    blue-tinted pixels are not skin colour)."""
    if b <= 1.0:
        return None
    return math.degrees(math.atan2(L - 50.0, b))


def ita_band(ita: float) -> str:
    for lo, name in ITA_BANDS:
        if ita > lo:
            return name
    return "dark"


# ----------------------------------------------------------------------------
# alignment and regions
# ----------------------------------------------------------------------------
def _ordered(lm: np.ndarray) -> np.ndarray:
    lm = np.asarray(lm, dtype=np.float32).reshape(5, 2).copy()
    if lm[0, 0] > lm[1, 0]:            # keep image-left eye first, and its mouth corner
        lm[[0, 1]] = lm[[1, 0]]
        lm[[3, 4]] = lm[[4, 3]]
    return lm


def align(lm: np.ndarray, scale: float = 1.0) -> Tuple[np.ndarray, float]:
    """Similarity transform original-photo -> canonical (x scale). Returns (2x3 matrix,
    native inter-ocular distance in px)."""
    lm = _ordered(lm)
    M, _ = cv2.estimateAffinePartial2D(lm, TEMPLATE * scale, method=cv2.LMEDS)
    if M is None:
        raise ValueError("landmark alignment failed")
    iod = float(np.hypot(*(lm[1] - lm[0])))
    return M, iod


def _ell(mask: np.ndarray, cx, cy, rx, ry, val=255):
    cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (max(1, int(round(rx))), max(1, int(round(ry)))),
                0, 0, 360, val, -1)


def region_masks(s: float = 1.0) -> Dict[str, np.ndarray]:
    """Named regions on the canonical face (at scale s). Values 0/255 uint8."""
    n = int(CANON * s)
    u, ey = U * s, EYE_Y * s
    ex = [x * s for x in EYE_X]
    cx = 256.0 * s
    z = lambda: np.zeros((n, n), np.uint8)  # noqa: E731
    R: Dict[str, np.ndarray] = {}

    m = z(); cv2.rectangle(m, (int(cx - 0.70 * u), int(ey - 0.78 * u)), (int(cx + 0.70 * u), int(ey - 0.47 * u)), 255, -1)
    R["forehead"] = m
    for side, e in (("cheek_l", ex[0]), ("cheek_r", ex[1])):
        out = -1 if side == "cheek_l" else 1
        m = z(); _ell(m, e + out * 0.14 * u, ey + 0.78 * u, 0.26 * u, 0.25 * u); R[side] = m
    m = z(); cv2.rectangle(m, (int(cx - 0.17 * u), int(ey + 0.22 * u)), (int(cx + 0.17 * u), int(ey + 0.56 * u)), 255, -1)
    R["nose"] = m
    m = z(); _ell(m, cx, ey + 1.55 * u, 0.36 * u, 0.15 * u); R["chin"] = m
    # under-eye band: 0.17-0.40 U below the eye centre; stops short of the nose bridge
    for side, e, inner in (("under_eye_l", ex[0], +1), ("under_eye_r", ex[1], -1)):
        xa, xb = e - inner * 0.28 * u, e + inner * 0.22 * u
        m = z(); cv2.rectangle(m, (int(min(xa, xb)), int(ey + 0.17 * u)), (int(max(xa, xb)), int(ey + 0.40 * u)), 255, -1)
        R[side] = m
    # cheek directly below each eye: the reference ROADMAP 2.1 found least bad
    # (kept lateral of the eye centre, away from the shadow beside the nose)
    for side, e, inner in (("ref_l", ex[0], +1), ("ref_r", ex[1], -1)):
        xa, xb = e - inner * 0.25 * u, e + inner * 0.08 * u
        m = z(); cv2.rectangle(m, (int(min(xa, xb)), int(ey + 0.55 * u)), (int(max(xa, xb)), int(ey + 0.78 * u)), 255, -1)
        R[side] = m
    # never skin: eye openings, brows, nostrils, mouth
    m = z()
    for e in ex:
        _ell(m, e, ey, 0.32 * u, 0.13 * u)
        cv2.rectangle(m, (int(e - 0.40 * u), int(ey - 0.45 * u)), (int(e + 0.40 * u), int(ey - 0.15 * u)), 255, -1)
    _ell(m, cx, ey + 1.16 * u, 0.55 * u, 0.22 * u)                     # mouth / lips
    _ell(m, cx, ey + 0.66 * u, 0.30 * u, 0.09 * u)                     # nostrils / nose base
    for sgn in (-1, 1):                                                 # smile / nasolabial folds
        cv2.line(m, (int(cx + sgn * 0.24 * u), int(ey + 0.55 * u)), (int(cx + sgn * 0.48 * u), int(ey + 1.22 * u)),
                 255, max(1, int(round(0.10 * u))))
    R["exclude"] = m
    return R


_REGIONS: Dict[float, Dict[str, np.ndarray]] = {}


def _regions(s: float = 1.0) -> Dict[str, np.ndarray]:
    if s not in _REGIONS:
        _REGIONS[s] = region_masks(s)
    return _REGIONS[s]


def _warp(img: np.ndarray, M: np.ndarray, n: int, interp: int) -> np.ndarray:
    return cv2.warpAffine(img, M, (n, n), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _valid_canvas(img_shape, M: np.ndarray, n: int) -> np.ndarray:
    """Canonical pixels that came from inside the photo (not the border fill)."""
    ones = np.full(img_shape[:2], 255, np.uint8)
    return _warp(ones, M, n, cv2.INTER_NEAREST) > 0


def _skin_ref(lab: np.ndarray, zone: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Median skin colour (L, a, b) and robust L spread of a reference zone (the cheeks and
    chin: the least likely places for hair, brows or glare)."""
    if zone.sum() < 50:
        return None
    L, a, b = lab[..., 0][zone], lab[..., 1][zone], lab[..., 2][zone]
    mL = float(np.median(L))
    return mL, float(np.median(a)), float(np.median(b)), float(np.median(np.abs(L - mL))) * 1.4826 + 1.0


def _skin_pixels(lab: np.ndarray, zone: np.ndarray, ref=None) -> np.ndarray:
    """Within `zone`, keep pixels whose colour is close to the reference skin colour: drops
    hair, brows, glasses, background and specular glare without a model. Lightness is allowed
    to vary more than hue, because shading changes L* far more than a*/b*."""
    sel = zone & np.isfinite(lab[..., 0])
    if ref is None:
        ref = _skin_ref(lab, sel)
    if ref is None:
        return sel
    mL, ma, mb, madL = ref
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # a* may rise a long way (that is what redness IS) but not fall far (green = not skin)
    keep = sel & (np.abs(L - mL) < max(20.0, 3.0 * madL)) & (a - ma > -12.0) & (a - ma < 25.0) & (np.abs(b - mb) < 14.0)
    # specular glare: brightest and least chromatic
    glare = (L > mL + max(12.0, 2.5 * madL)) & (np.hypot(a - ma, b - mb) < 6.0)
    # hair (a fringe over the forehead, sideburns): darker than skin AND more yellow in hue
    hue = np.degrees(np.arctan2(b, a))
    href = math.degrees(math.atan2(mb, ma))
    hair = ((L < mL - 10.0) & (hue > href + 5.0) & sel).astype(np.uint8)
    # a brown spot is dark and yellowish too; hair differs by being a LARGE connected area
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(hair, connectivity=8)
    big = np.zeros(hair.shape, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > HAIR_MIN_AREA_FRAC * hair.shape[0] ** 2:
            big |= lab_cc == i
    return keep & ~glare & ~big


def _png(mask01: np.ndarray) -> str:
    a = (np.clip(mask01, 0, 1) * 255).astype(np.uint8)
    bgra = np.dstack([np.full_like(a, 255)] * 3 + [a])
    ok, buf = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise ValueError("png encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _layer_back(mask_canon: np.ndarray, M: np.ndarray, img_shape, layer_id: str, label: str,
                max_side: int = 512, **extra) -> Optional[Dict[str, Any]]:
    """Canonical mask (float 0..1) -> face-map layer (PNG + bbox in photo pixels)."""
    h, w = img_shape[:2]
    n = mask_canon.shape[0]
    Mi = cv2.invertAffineTransform(M)
    corners = np.array([[0, 0, 1], [n, 0, 1], [0, n, 1], [n, n, 1]], np.float64) @ Mi.T
    x1, y1 = max(0, int(math.floor(corners[:, 0].min()))), max(0, int(math.floor(corners[:, 1].min())))
    x2, y2 = min(w, int(math.ceil(corners[:, 0].max()))), min(h, int(math.ceil(corners[:, 1].max())))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    sc = min(1.0, max_side / float(max(x2 - x1, y2 - y1)))
    ow, oh = max(1, int(round((x2 - x1) * sc))), max(1, int(round((y2 - y1) * sc)))
    T = Mi.copy()
    T[:, 2] -= [x1, y1]
    T *= sc
    out = cv2.warpAffine(mask_canon.astype(np.float32), T, (ow, oh), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if float(out.max()) <= 0.0:
        return None
    d = {"id": layer_id, "label": label, "source": "rule-based", "bbox": [x1, y1, x2, y2],
         "size": [ow, oh], "png": _png(out), "beta": True}
    d.update(extra)
    return d


# Canonical-space masks from the last measure() call in this thread, for eval scripts only.
_DEBUG: Dict[str, np.ndarray] = {}


def eye_strip(img: np.ndarray, lm: np.ndarray, width: int = 900) -> np.ndarray:
    """Both eyes and the skin under them, levelled and scaled the same way for every photo, so
    raters compare like with like."""
    M, _ = align(lm, scale=2.0)
    canon = cv2.warpAffine(img, M, (1024, 1024), flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
    u, ey = U * 2, EYE_Y * 2
    x1, x2 = int(EYE_X[0] * 2 - 0.65 * u), int(EYE_X[1] * 2 + 0.65 * u)
    y1, y2 = int(ey - 0.35 * u), int(ey + 0.85 * u)
    strip = canon[max(0, y1):y2, max(0, x1):x2]
    s = width / float(strip.shape[1])
    return cv2.resize(strip, (width, int(strip.shape[0] * s)), interpolation=cv2.INTER_AREA)


def face_crop(img: np.ndarray, lm: np.ndarray, width: int = 900) -> np.ndarray:
    """Forehead to chin, levelled, at a fixed scale: for grading spots, redness and pores."""
    M, _ = align(lm, scale=2.0)
    canon = cv2.warpAffine(img, M, (1024, 1024), flags=cv2.INTER_AREA, borderValue=(0, 0, 0))
    u, ey = U * 2, EYE_Y * 2
    x1, x2 = int(512 - 1.25 * u), int(512 + 1.25 * u)
    y1, y2 = int(ey - 1.05 * u), int(ey + 1.85 * u)
    crop = canon[max(0, y1):y2, max(0, x1):x2]
    s = width / float(crop.shape[1])
    return cv2.resize(crop, (width, int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)


def _abstain(reason: str, **kw) -> Dict[str, Any]:
    return {"status": "abstained", "reason": reason, **kw}


# ----------------------------------------------------------------------------
# measurements
# ----------------------------------------------------------------------------
def _tone(lab, skin, quality) -> Dict[str, Any]:
    zones = {}
    for z in ("cheek_l", "cheek_r", "chin"):
        p = skin[z]
        if p.sum() >= 150:
            L, b = float(np.median(lab[..., 0][p])), float(np.median(lab[..., 2][p]))
            ita = ita_degrees(L, b)
            if ita is not None:
                zones[z] = {"L": round(L, 1), "b": round(b, 1), "ita": round(ita, 1)}
    if len(zones) < 2:
        return _abstain("not enough clear skin was visible to measure colour")
    allp = np.zeros_like(skin["chin"])
    for z in zones:
        allp |= skin[z]
    L = float(np.median(lab[..., 0][allp]))
    b = float(np.median(lab[..., 2][allp]))
    ita = ita_degrees(L, b)
    if ita is None:
        return _abstain("the light is too blue or grey for skin colour to be read")
    itas = [v["ita"] for v in zones.values()]
    spread = max(itas) - min(itas)
    reasons: List[str] = []
    cast = (quality or {}).get("color_cast") or {}
    if cast.get("tinted"):
        reasons.append("the light is tinted " + str(cast.get("tint", "")).split(" (")[0])
    exp = next((c for c in (quality or {}).get("checks") or [] if c.get("id") == "exposure"), None)
    if exp is not None and not exp.get("pass", True):
        reasons.append("the photo is too dark or too bright")
    if "cheek_l" in zones and "cheek_r" in zones and abs(zones["cheek_l"]["L"] - zones["cheek_r"]["L"]) > 8.0:
        reasons.append("one side of the face is lit more than the other")
    if spread > 12.0:
        reasons.append("face regions disagree by %.0f degrees" % spread)
    return {
        "status": "ok",
        "ita_degrees": round(ita, 1),
        "category": ita_band(ita),
        "range_degrees": [round(min(itas), 1), round(max(itas), 1)],
        "L": round(L, 1), "b": round(b, 1),
        "by_region": zones,
        "reliability": "low" if reasons else "ok",
        "reliability_reasons": reasons,
        "scale": "Individual Typology Angle; bands from Del Bino & Bernerd 2013: >55 very light, "
                 "41-55 light, 28-41 intermediate, 10-28 tan, -30-10 brown, < -30 dark",
        "note": "Colour of the skin in THIS photo. Phone white balance and exposure move it, so "
                "compare scans taken in the same daylight. It is not a Fitzpatrick type and says "
                "nothing about how skin reacts to sun.",
    }


def _under_eye(lab, skin, valid, pose, M, img_shape) -> Tuple[Dict[str, Any], Optional[Dict]]:
    sides = {}
    for s in ("l", "r"):
        ue, rf = skin["under_eye_" + s], skin["ref_" + s]
        if ue.sum() < 60 or rf.sum() < 60:
            continue
        Lu, Lr = float(np.median(lab[..., 0][ue])), float(np.median(lab[..., 0][rf]))
        sides[s] = {"under_eye_L": round(Lu, 1), "cheek_L": round(Lr, 1), "darker_by": round(Lr - Lu, 1)}
    if len(sides) < 2:
        return _abstain("both under-eye areas and the cheeks below them need to be clearly visible"), None
    yaw = abs(float((pose or {}).get("yaw_deg") or 0.0))
    if yaw > 12.0:
        return _abstain("head is turned (~%d deg); face the camera straight on" % round(yaw)), None
    asym = abs(sides["l"]["darker_by"] - sides["r"]["darker_by"])
    if asym > 6.0:
        return _abstain("the two eyes measure %.1f L* apart, which means the light is uneven; "
                        "face a window or even light" % asym, sides=sides), None
    d = (sides["l"]["darker_by"] + sides["r"]["darker_by"]) / 2.0
    notes = []
    if asym > 3.0:
        notes.append("the two sides differ by %.1f L*" % asym)
    if d < -8.0:
        notes.append("the under-eye looks much LIGHTER than the cheek, which usually means light from "
                     "above or concealer, not skin colour")
    word = ("not noticeably darker than your cheeks" if d < JND else
            "a little darker than your cheeks" if d < 3 * JND else
            "clearly darker than your cheeks")
    # map: under-eye pixels darker than that side's cheek reference by more than a JND
    m = np.zeros(lab.shape[:2], np.float32)
    for s in ("l", "r"):
        ref = sides[s]["cheek_L"]
        sel = skin["under_eye_" + s]
        m[sel] = np.clip((ref - lab[..., 0][sel] - JND) / 8.0, 0, 1)
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    layer = _layer_back(m, M, img_shape, "under_eye", "Under-eye (beta)", value=round(d, 1))
    return {"status": "ok", "darker_by_L": round(d, 1), "display": word, "sides": sides,
            "reliability": "low" if notes else "ok", "reliability_reasons": notes,
            "left_right_gap": round(asym, 1), "unit": "CIELAB L* (lightness) units",
            "measures": "how much darker the skin just under the eyes is than the cheek below it, "
                        "in this photo",
            "limits": "Shadows from overhead light or deep-set eyes look the same as pigment, "
                      "concealer hides it, and it cannot see puffiness."}, layer


def _local_residual(L: np.ndarray, sel: np.ndarray, sigma: float) -> np.ndarray:
    m = sel.astype(np.float32)
    num = cv2.GaussianBlur(np.where(sel, L, 0).astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    bg = num / np.maximum(den, 1e-3)
    return (L - bg).astype(np.float32)


SPOT_SHARP_MIN = 20.0        # sharpness value from quality.py


def _at_least(value, limit: float) -> bool:
    try:
        return float(value) >= limit
    except (TypeError, ValueError):
        return False


def _spots(lab, skin_all, skin_tight, iod, quality, M, img_shape) -> Tuple[Dict[str, Any], Optional[Dict]]:
    if iod < MIN_IOD["dark_spots"]:
        return _abstain("face is too small in the photo to see small spots; move closer"), None
    sharp = next((c for c in (quality or {}).get("checks") or [] if c.get("id") == "sharpness"), None)
    # Its own, lower limit: on sharp photos blurred to 20-40 the count moved no more than at 40-80.
    if sharp is not None and not sharp.get("pass", True) and not _at_least(sharp.get("value"), SPOT_SHARP_MIN):
        return _abstain("photo is not sharp enough to see small spots"), None
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # smooth at ~0.4 mm so pores and grain average out and only patches remain
    Ls = cv2.GaussianBlur(L, (0, 0), 1.0)
    r = _local_residual(Ls, skin_all, 0.15 * U)
    # pixel noise from the finest scale only, so face shading does not inflate the threshold
    fine = L - cv2.GaussianBlur(L, (0, 0), 1.0)
    noise = float(np.median(np.abs(fine[skin_tight]))) * 1.4826
    thr = max(5.0, 4.0 * noise)
    core = (r < -thr) & skin_tight
    # a spot is a region darker than 3/4 of the threshold that contains at least one pixel darker
    # than the full threshold (hysteresis), so one soft-edged spot is one component, not several
    weak = ((r < -0.75 * thr) & skin_tight).astype(np.uint8)
    n, lab_cc, stats, cent = cv2.connectedComponentsWithStats(weak, connectivity=8)
    has_core = np.zeros(n, bool)
    has_core[np.unique(lab_cc[core])] = True
    mm_px = MM_PER_IOD / U
    keep = np.zeros_like(core)
    count, kept_area = 0, 0
    da = _local_residual(a, skin_all, 0.15 * U)
    for i in range(1, n):
        if not has_core[i]:
            continue
        area = stats[i, cv2.CC_STAT_AREA]
        dmm = 2.0 * math.sqrt(area / math.pi) * mm_px
        if dmm < SPOT_MM[0] or dmm > SPOT_MM[1]:
            continue
        comp = lab_cc == i
        if area >= 12:
            # spots are compact blobs; shading along a crease or a hair is long or ragged
            ys_, xs_ = np.nonzero(comp)
            cov = np.cov(np.vstack([xs_, ys_]).astype(np.float64))
            ev = np.linalg.eigvalsh(cov)
            if ev[0] <= 0 or math.sqrt(ev[1] / ev[0]) > 2.2:
                continue
            cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
            if hull > 0 and area / hull < 0.7:
                continue
        if float(np.median(da[comp])) > 6.0:                   # red: a blemish, not pigment
            continue
        keep |= comp
        count += 1
        kept_area += area
    tot = int(skin_tight.sum())
    if tot < 2000:
        return _abstain("not enough clear skin was visible"), None
    pct = 100.0 * kept_area / tot
    word = ("none found" if count == 0 else "a few" if count <= 5 else "several" if count <= 15 else "many")
    layer = _layer_back(cv2.dilate(keep.astype(np.float32), np.ones((3, 3), np.uint8)), M, img_shape,
                        "dark_spots", "Spots (beta)", count=count) if count else None
    _DEBUG["spots"] = keep
    _DEBUG["skin_tight"] = skin_tight
    return {"status": "ok", "count": count, "area_percent_of_skin": round(float(pct), 2), "display": word,
            "threshold_L": round(thr, 1),
            "measures": "small round patches 1.5-12 mm across that are darker than the skin around "
                        "them (red ones are left to the redness check)",
            "limits": "Moles and freckles count as spots. Makeup hides them, and stubble or "
                      "pores at close range can be counted by mistake."}, layer


def _redness(lab, skin_all, skin_tight, M, img_shape) -> Tuple[Dict[str, Any], Optional[Dict]]:
    _DEBUG["skin_tight"] = skin_tight
    tot = int(skin_tight.sum())
    if tot < 2000:
        return _abstain("not enough clear skin was visible"), None
    a = cv2.GaussianBlur(np.where(skin_all, lab[..., 1], 0).astype(np.float32), (0, 0), 0.03 * U)
    w = cv2.GaussianBlur(skin_all.astype(np.float32), (0, 0), 0.03 * U)
    a = a / np.maximum(w, 1e-3)
    med = float(np.median(lab[..., 1][skin_tight]))
    excess = a - med
    red = (excess > 2 * JND) & skin_tight
    pct = 100.0 * float(red.sum()) / tot
    mean_ex = float(excess[red].mean()) if red.any() else 0.0
    word = ("even" if pct < 3 else "a few redder patches" if pct < 12 else "noticeably uneven")
    layer = _layer_back(np.clip((excess - 2 * JND) / 6.0, 0, 1) * red, M, img_shape,
                        "redness", "Redness (beta)", percent=round(pct, 1), percent_of="skin") if red.any() else None
    return {"status": "ok", "redder_area_percent": round(pct, 1), "mean_excess_a": round(mean_ex, 1),
            "face_average_a": round(med, 1), "display": word, "unit": "CIELAB a* (red-green) units",
            "measures": "share of your visible skin that is noticeably redder (a* more than "
                        "%.1f above) than your own face's average" % (2 * JND),
            "limits": "Relative to your own average, so evenly red skin reads as even. Darker "
                      "skin shows redness with less colour contrast, so this under-reports there. "
                      "Recent washing, heat or exercise raises it."}, layer


def _pores(img_rgb, M, iod, quality, img_shape) -> Tuple[Dict[str, Any], Optional[Dict]]:
    if iod < MIN_IOD["pores"]:
        return _abstain("pores need a close, high-resolution photo (eyes at least %d px apart; "
                        "this photo has %d)" % (MIN_IOD["pores"], round(iod))), None
    sharp = next((c for c in (quality or {}).get("checks") or [] if c.get("id") == "sharpness"), None)
    if sharp is not None and not sharp.get("pass", True):
        return _abstain("photo is not sharp enough to see pores"), None
    s = 2.0                                               # 320 px between the eyes, ~0.2 mm/px
    n = int(CANON * s)
    M2 = M * s
    rgb = _warp(img_rgb, M2, n, cv2.INTER_AREA if iod > U * s else cv2.INTER_LINEAR)
    valid = _valid_canvas(img_shape, M2, n)
    R = _regions(s)
    lab = srgb_to_lab(rgb).astype(np.float32)
    L = lab[..., 0]
    excl = R["exclude"] > 0
    core = ((R["cheek_l"] > 0) | (R["cheek_r"] > 0)) & valid & ~excl
    ref = _skin_ref(lab, core)
    out_layer = np.zeros((n, n), np.float32)
    zones, total_n, total_cm2 = {}, 0, 0.0
    mm_px = MM_PER_IOD / (U * s)
    for z in ("nose", "cheek_l", "cheek_r"):
        sel = _skin_pixels(lab, (R[z] > 0) & valid & ~excl, ref)
        sel = cv2.erode(sel.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if sel.sum() < 1500:
            continue
        # black-hat at pore scale: dark pits smaller than ~0.8 mm
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k)
        resp = bh * sel
        noise = float(np.median(resp[sel])) * 1.4826 + 0.3
        thr = max(2.5, 3.0 * noise)
        peaks = (resp > thr) & (resp >= cv2.dilate(resp, np.ones((3, 3), np.uint8)))
        cnt = int(peaks.sum())
        cm2 = float(sel.sum()) * (mm_px ** 2) / 100.0
        zones[z] = {"count": cnt, "per_cm2": round(cnt / cm2, 1) if cm2 > 0 else None}
        total_n += cnt
        total_cm2 += cm2
        out_layer = np.maximum(out_layer, cv2.dilate(peaks.astype(np.float32), np.ones((3, 3), np.uint8)))
    if not zones or total_cm2 <= 0:
        return _abstain("not enough clear cheek or nose skin was visible"), None
    dens = total_n / total_cm2
    layer = _layer_back(out_layer, M2, img_shape, "pores", "Pores (beta)", max_side=768,
                        value=round(dens, 1)) if total_n else None
    return {"status": "ok", "visible_per_cm2": round(dens, 1), "by_region": zones,
            "unit": "visible dark pits per square cm (approximate: assumes 63 mm between pupils)",
            "measures": "small dark pits on the nose and cheeks that this photo resolves",
            "limits": "Measures the camera as much as the skin: focus, resolution, beauty "
                      "filters, makeup and light angle all change it. Only compare scans from "
                      "the same phone, distance and light."}, layer


def measure(image_rgb: np.ndarray, landmarks: Optional[np.ndarray], quality: Optional[Dict] = None,
            face_skin_mask: Optional[np.ndarray] = None, overlays: bool = True) -> Dict[str, Any]:
    """All rule-based measurements for one photo. Never raises; each part abstains on its own.

    face_skin_mask: optional uint8/bool mask in ORIGINAL photo pixels (non-zero = face skin),
    e.g. from the region segmenter. When given it is AND-ed with the colour rule.
    """
    res: Dict[str, Any] = {"skin_tone": None, "beta": {}, "layers": []}
    if landmarks is None:
        why = "needs the eye and mouth landmarks, which this face detector did not give"
        res["skin_tone"] = _abstain(why)
        res["beta"] = {k: _abstain(why) for k in STATUS if k != "skin_tone"}
        return res
    try:
        img = np.ascontiguousarray(image_rgb[:, :, :3])
        M, iod = align(landmarks)
        pose = (quality or {}).get("pose") or {}
        rgb = _warp(img, M, CANON, cv2.INTER_AREA if iod > U else cv2.INTER_LINEAR)
        valid = _valid_canvas(img.shape, M, CANON)
        if face_skin_mask is not None:
            fm = _warp((np.asarray(face_skin_mask) > 0).astype(np.uint8) * 255, M, CANON, cv2.INTER_NEAREST) > 0
            valid &= fm
        lab = srgb_to_lab(rgb).astype(np.float32)
        R = _regions()
        excl = R["exclude"] > 0
        core = ((R["cheek_l"] > 0) | (R["cheek_r"] > 0) | (R["chin"] > 0)) & valid & ~excl
        ref = _skin_ref(lab, core)
        if ref is not None:                      # one pass of self-cleaning on the reference
            ref = _skin_ref(lab, _skin_pixels(lab, core, ref)) or ref
        skin = {k: _skin_pixels(lab, (v > 0) & valid & ~excl, ref) for k, v in R.items() if k != "exclude"}
        skin_all = np.zeros_like(valid)
        for k in ("forehead", "cheek_l", "cheek_r", "nose", "chin"):
            skin_all |= skin[k]
        # spots/redness skip the under-eye band (dark circles would read as spots) and stay
        # away from region edges, where the local background estimate is one-sided
        skin_tight = cv2.erode(skin_all.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    except Exception as e:
        why = "could not line up the face (%s)" % type(e).__name__
        res["skin_tone"] = _abstain(why)
        res["beta"] = {k: _abstain(why) for k in STATUS if k != "skin_tone"}
        return res

    res["native_inter_eye_px"] = round(iod, 1)

    def guarded(key, fn, *args):
        if iod < MIN_IOD[key]:
            return _abstain("face is too small in the photo for this check (eyes %d px apart, needs %d); "
                            "move closer or use the back camera" % (round(iod), MIN_IOD[key])), None
        try:
            return fn(*args)
        except Exception as e:  # pragma: no cover - defensive
            return _abstain("measurement failed (%s)" % type(e).__name__), None

    try:
        res["skin_tone"] = _tone(lab, skin, quality) if iod >= MIN_IOD["skin_tone"] else _abstain(
            "face is too small in the photo")
    except Exception as e:  # pragma: no cover
        res["skin_tone"] = _abstain("measurement failed (%s)" % type(e).__name__)

    out = {
        "under_eye_darkness": guarded("under_eye_darkness", _under_eye, lab, skin, valid, pose, M, img.shape),
        "dark_spots": guarded("dark_spots", _spots, lab, skin_all, skin_tight, iod, quality, M, img.shape),
        "redness": guarded("redness", _redness, lab, skin_all, skin_tight, M, img.shape),
        "pores": guarded("pores", _pores, img, M, iod, quality, img.shape),
    }
    for k, (r, layer) in out.items():
        r["status_kind"] = STATUS[k]
        r["validated"] = False
        res["beta"][k] = r
        if overlays and layer is not None:
            res["layers"].append({**layer, "default_on": False})
    res["skin_tone"]["status_kind"] = STATUS["skin_tone"]
    res["not_measured"] = {
        "puffiness": "Swelling is 3-D shape; one photo cannot tell a bulge from a shadow, and no "
                     "labelled data exists yet. See docs/DATA-COLLECTION.md.",
        "moisture": "No evidence a photo can measure skin water content.",
    }
    return res
