"""
Skin Analyser - input image quality assessor (pure numpy + cv2, no torch).

WHY THIS EXISTS
---------------
Every model served by `analyzer.SkinAnalyzer` was trained on tight, aligned, well-lit face
crops (UTKFace, FFHQ / FFHQ-Wrinkle, CelebAMask, ACNE04). Real phone uploads are not that.
When the input drifts off that distribution the models still return a confident-looking
number - they never say "I could not see this". This module is the honest counterweight:
it measures the six input conditions that we have actually observed to break inference,
and lets the API mark a result untrustworthy instead of silently shipping noise.

It is a *screening* tool, not a metrology suite. Each metric below is stated with its real
scope and its real limits:

  1. face_detected  Hard gate. The CALLER owns this fact: `SkinAnalyzer` decides whether it
                    fed the models a face crop or fell back to the WHOLE image, and passes
                    that boolean in as `face_found`. This module never re-derives it from
                    geometry when the caller told us, so `image_quality.checks[0].pass` and
                    the response's own `face_detected` can never disagree. Nothing downstream
                    is meaningful when it is false: every model saw a scene, not a face.
  2. face_size      min(w, h) of the detector box in ORIGINAL pixels. The classifiers run at
                    224px and the wrinkle segmenter at 1024px; upsampling a 90px face into
                    1024px invents zero new detail, it only makes the interpolator's guesses
                    look like skin texture.
  3. sharpness      Variance of the Laplacian on the GRAYSCALE FACE CROP only - background
                    bokeh and busy scenery would otherwise inflate a whole-image number and
                    hide a blurry face. Wrinkle segmentation resolves 1-3px ridges, so motion
                    blur or a missed focus destroys that signal outright rather than degrading
                    it gracefully. Laplacian variance is resolution-dependent, so the crop is
                    resampled to a fixed long side (LAPLACIAN_NORM_SIDE) in BOTH directions
                    first - large crops are area-downsampled, small ones linearly upsampled -
                    so a 12MP phone and a 640px webcam are scored on one scale. Upsampling a
                    genuinely small crop LOWERS its variance, which is the correct outcome: a
                    150px face really does carry less measurable detail than a 512px one.
  4. exposure       Mean luminance of the face crop (0-255) plus a clipping fraction (pixels
                    with any channel <=2 or >=253). Clipped pixels carry no recoverable
                    texture: crushed shadows swallow acne lesions and blown highlights erase
                    the 1-3px ridges the wrinkle segmenter is scored on. (The oily_regions
                    model is NOT affected the way you might assume - it never measured oil or
                    highlights at all; its labels came from a geometric T-zone rule.)
  5. frontality     APPROXIMATE, AND NOT A MEASURED ANGLE. We are given a bounding box, not
                    landmarks, so there is no eye line and no true pitch/yaw/roll. We use the
                    box ASPECT RATIO as a weak proxy: a frontal face box is roughly 0.75-0.85
                    w/h (YuNet) or square (Haar fallback), and a turned or tilted head
                    foreshortens one axis. The relative departure from that band is mapped
                    LINEARLY to pseudo-degrees (POSE_DEG_PER_RATIO): ~1% of box-shape
                    deviation reads as ~1 deg. The linear map is deliberate - the previous
                    acos() map is vertical near 1.0 and turned a 2% box-shape wobble into a
                    "13 deg off-frontal" failure on ordinary frontal selfies. It cannot
                    separate yaw from pitch from roll, and a head rotated about the camera
                    axis that keeps the box shape intact is invisible to it. The hint and the
                    warning both state that the number comes from box shape; the `value`
                    string keeps the short contract form ("4 deg tilt") because the contract
                    pins that shape.
  6. framing        Face box area as a share of the frame. Too small means the subject is far
                    away (compounds face_size); too large means the shot is cropped in tight
                    and the forehead - which the wrinkle model needs most - may be cut off.
                    Thresholds are read off the RAW detector box but tuned for the EXPANDED
                    crop the analyzer actually feeds the models (see the FRAMING_* comment).

PASS vs SCORE
-------------
Every check's score is anchored so that `score >= 0.5` if and only if `pass` is true (see
`_pass_ramp` / `_band_pass_ramp`). Before that anchoring a check could pass at its exact
threshold and still report 0.23, so a photo where all six checks passed rendered an amber
bar under a green "usable" pill. The two numbers now agree by construction.

CONTRACT
--------
`assess()` returns the `image_quality` object of the /analyze contract: exactly six checks,
always these ids, always this order. It NEVER raises. A quality checker that 500s the
endpoint it is meant to protect is worse than no quality checker, so the whole body is
wrapped and any unexpected input yields a valid degraded dict with `usable: false`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

FaceBox = Tuple[float, float, float, float]

# -- thresholds (all tuned against the failure modes described in the module docstring) ----
# face_size: classifiers at 224px, wrinkle segmenter at 1024px.
FACE_PX_FULL = 400.0          # >= this: nothing is gained by asking for more
FACE_PX_ZERO = 112.0          # <= this: half the classifier input; pure interpolation
FACE_PX_PASS = 224.0          # the classifier input size - below it we are upsampling

# sharpness: variance of Laplacian on the normalised grayscale face crop.
LAPLACIAN_NORM_SIDE = 512     # crops are resampled to this long side, UP or DOWN, so the
                              # threshold means the same thing on any camera
# Set on 73 sharp FFHQ photos (2026-12-31): median 120, 5th percentile 58, all above 40. The old
# limit of 80 failed 22% of them. Blurring them moved the dark-spot count by 1 (median) at every
# level below 80, so 40 costs that check nothing we could measure.
SHARP_FULL = 120.0
SHARP_ZERO = 15.0
SHARP_PASS = 40.0

# exposure: mean luminance of the face crop + clipped-pixel fraction.
EXPOSURE_IDEAL = (95.0, 175.0)
EXPOSURE_DARK_ZERO = 30.0
EXPOSURE_BRIGHT_ZERO = 240.0
EXPOSURE_PASS = (70.0, 200.0)
CLIP_LOW = 2                  # a pixel this dark carries no texture
CLIP_HIGH = 253               # ... nor this bright
CLIP_FREE = 0.05              # up to 5% clipped is normal (nostrils, catchlights)
CLIP_ZERO = 0.25              # at 25% clipped the crop is mostly not skin any more
CLIP_PASS = 0.10

# frontality: box aspect ratio as a weak stand-in for head pose.
# YuNet emits ~0.75-0.85 w/h on a frontal face; the Haar fallback emits SQUARE windows by
# construction, so the accepted band runs up to 1.0 or every Haar detection would fail here.
# That asymmetry is a detector convention, not a pose measurement - hence the wide upper edge.
RATIO_BAND = (0.75, 1.00)
# Relative shape deviation -> pseudo-degrees, LINEAR (see docstring item 5). 100 deg per unit
# of deviation puts the POSE_DEG_PASS boundary at ~12% outside the band, i.e. ratio ~0.66
# against the 0.75 edge - a visibly turned head, not the 2% box wobble that used to fail here.
POSE_DEG_PER_RATIO = 100.0
POSE_DEG_MAX = 90.0           # the proxy is meaningless past this; clamp rather than pretend
POSE_DEG_ZERO = 25.0          # estimated degrees off-frontal at which the score hits 0
POSE_DEG_PASS = 12.0

# framing: face box area / frame area.
# NOTE: these are read off the RAW detector box, but `SkinAnalyzer._detect_and_crop_face`
# feeds the models a box expanded ~1.5x in width and ~1.65x in height (~2.5x the area). So the
# expanded crop is already clipping against the frame edge - cutting exactly the forehead the
# wrinkle model needs - once the RAW box passes ~0.40 of the frame. Keep these in sync with
# that expansion: if the expansion factor in analyzer.py changes, retune these.
FRAMING_IDEAL = (0.15, 0.35)
FRAMING_SMALL_ZERO = 0.02
FRAMING_LARGE_ZERO = 0.70
FRAMING_PASS = (0.08, 0.42)

# frontality WITH landmarks (YuNet's 5 points). When the detector gives landmarks we stop
# guessing from box shape and measure two things that actually exist in the picture:
#   roll  - the angle of the eye line, in real degrees (atan2 of the two eye centres)
#   yaw   - how far the nose tip sits off the eye midpoint, as a fraction of the inter-eye
#           distance, turned into an ESTIMATED angle with a simple head model (the nose tip
#           sits ~NOSE_DEPTH_IOD inter-eye distances in front of the eye plane, so a turn of
#           theta moves it sideways by NOSE_DEPTH_IOD * sin(theta) eye-widths).
# Roll is a measurement; yaw is still an estimate (the head model is an average face), and the
# hint says which is which. Pitch (looking up/down) is not measured.
NOSE_DEPTH_IOD = 0.6
ROLL_DEG_PASS = 10.0
YAW_DEG_PASS = 15.0

# colour cast: mean chroma of the face crop in CIELAB (OpenCV's 8-bit Lab, a/b centred on 128).
# Skin is naturally warm, so the neutral point is shifted toward +a/+b. This is ADVISORY: it
# never changes `usable`, because no model here was validated against white balance, but a
# strong tint is exactly what makes "redness" or "oily" calls unreliable on any skin model.
SKIN_AB_NEUTRAL = (14.0, 18.0)   # typical (a*, b*) of skin under daylight, Lab units
COLOR_CAST_WARN = 14.0           # Lab distance from that point that counts as a visible tint

CHECK_IDS: Tuple[str, ...] = (
    "face_detected", "face_size", "sharpness", "exposure", "frontality", "framing",
)
CHECK_LABELS: Dict[str, str] = {
    "face_detected": "Face detected",
    "face_size": "Face resolution",
    "sharpness": "Sharpness",
    "exposure": "Lighting",
    "frontality": "Head pose",
    "framing": "Face fills frame",
}
# Of the FIVE non-gate checks. face_detected is a separate hard gate and is deliberately NOT
# counted here: counting it made the effective rule "3 of 5" while the comment claimed 4, so a
# blurry, badly lit, turned-away face still reported usable: true. 4 of 5 is the deliberate
# choice - one failing condition is tolerable, two mean the numbers are not worth showing
# without the warning banner.
MIN_PASSING_CHECKS = 4

# Values meaning "this check was never actually measured" (as opposed to measured and failed).
UNMEASURED_VALUES = ("unknown", "not measured")


# ----------------------------------------------------------------------------
# Helpers - every one of these is total: no exceptions, no division by zero
# ----------------------------------------------------------------------------
def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else float(x)


def _ramp(value: float, zero_at: float, full_at: float) -> float:
    """Linear 0..1: 0 at `zero_at`, 1 at `full_at`. Works in either direction."""
    if not math.isfinite(value):
        return 0.0
    span = full_at - zero_at
    if abs(span) < 1e-9:
        return 1.0 if value >= full_at else 0.0
    return _clamp01((value - zero_at) / span)


def _pass_ramp(value: float, zero_at: float, pass_at: float, full_at: float) -> float:
    """0 at `zero_at`, EXACTLY 0.5 at the pass threshold, 1 at `full_at`.

    Works in either direction (`full_at` may sit above or below `zero_at` - frontality wants
    fewer degrees, everything else wants a bigger number). This is what keeps `score >= 0.5`
    and `pass is True` from ever disagreeing.
    """
    if not math.isfinite(value):
        return 0.0
    ascending = full_at >= zero_at
    beyond_pass = value >= pass_at if ascending else value <= pass_at
    if beyond_pass:
        return _clamp01(0.5 + 0.5 * _ramp(value, pass_at, full_at))
    return _clamp01(0.5 * _ramp(value, zero_at, pass_at))


def _band_pass_ramp(value: float, lo_zero: float, lo_pass: float, lo_full: float,
                    hi_full: float, hi_pass: float, hi_zero: float) -> float:
    """Two-sided `_pass_ramp` for checks with an acceptable BAND (exposure mean, framing
    fraction): 1.0 inside [lo_full, hi_full], exactly 0.5 on either pass edge, 0 at either
    zero edge."""
    if not math.isfinite(value):
        return 0.0
    if value < lo_pass:
        return _clamp01(0.5 * _ramp(value, lo_zero, lo_pass))
    if value > hi_pass:
        return _clamp01(0.5 * _ramp(value, hi_zero, hi_pass))
    if value < lo_full:
        return _clamp01(0.5 + 0.5 * _ramp(value, lo_pass, lo_full))
    if value > hi_full:
        return _clamp01(0.5 + 0.5 * _ramp(value, hi_pass, hi_full))
    return 1.0


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd) if math.isfinite(x) else 0.0


def _check(cid: str, passed: bool, score: float, value: str, hint: str) -> Dict[str, Any]:
    return {
        "id": cid,
        "label": CHECK_LABELS[cid],
        "pass": bool(passed),
        "score": _r(_clamp01(score)),
        "value": str(value),
        "hint": str(hint),
    }


def _sanitize_box(face_box: Optional[Sequence[float]], w: int, h: int) -> Optional[FaceBox]:
    """Coerce a detector box to finite, in-frame pixels; None if it is unusable."""
    if face_box is None:
        return None
    try:
        bx, by, bw, bh = (float(v) for v in tuple(face_box)[:4])
    except Exception:
        return None
    if not all(math.isfinite(v) for v in (bx, by, bw, bh)):
        return None
    if bw <= 1.0 or bh <= 1.0:
        return None
    # Detector boxes can hang off the frame edge; clip to what actually exists.
    x1 = max(0.0, min(bx, float(w)))
    y1 = max(0.0, min(by, float(h)))
    x2 = max(0.0, min(bx + bw, float(w)))
    y2 = max(0.0, min(by + bh, float(h)))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def _crop(image_rgb: np.ndarray, box: Optional[FaceBox]) -> Tuple[np.ndarray, bool]:
    """Face crop for the pixel metrics. Falls back to the whole frame (flagged False) so
    sharpness/exposure still report something honest when no face was found."""
    if box is None:
        return image_rgb, False
    x, y, w, h = box
    x1, y1 = int(max(0, math.floor(x))), int(max(0, math.floor(y)))
    x2, y2 = int(math.ceil(x + w)), int(math.ceil(y + h))
    sub = image_rgb[y1:y2, x1:x2]
    if sub.size == 0 or sub.shape[0] < 8 or sub.shape[1] < 8:
        return image_rgb, False
    return sub, True


def _whole_frame_note(on_face: bool) -> str:
    """Appended to a HINT (never to the contract-pinned `value`) when a pixel metric had to be
    measured on the whole photo because no usable face crop existed."""
    return "" if on_face else " (measured on the whole photo - there was no face crop)"


def _degraded(reason: str) -> Dict[str, Any]:
    """A valid, contract-shaped answer for inputs we could not measure at all.

    The checks report value "not measured", NOT "no": a crash inside the quality checker must
    not impersonate a face-detection failure, or the UI blames the detector for our bug.
    """
    hints = {
        "face_detected": "Point the camera at your face",
        "face_size": "Move closer - the face is too small for fine detail",
        "sharpness": "Hold still / tap to focus - the image is blurry",
        "exposure": "Face a window or add soft, even light",
        "frontality": "Look straight at the camera, keep head level",
        "framing": "Fill more of the frame with your face",
    }
    return {
        "usable": False,
        "score": 0.0,
        "checks": [_check(cid, False, 0.0, "not measured", hints[cid]) for cid in CHECK_IDS],
        "warnings": [f"Quality check could not run ({reason}) - treat results as unverified"],
    }


# ----------------------------------------------------------------------------
# Per-check builders
# ----------------------------------------------------------------------------
def _check_face(box: Optional[FaceBox], face_found: Optional[bool] = None) -> Dict[str, Any]:
    """Hard gate. Without a face the models were fed the uncropped frame and every downstream
    number is off-distribution - no partial credit, 1.0 or 0.0.

    `face_found` is AUTHORITATIVE when the caller supplies it: it is the boolean the analyzer
    actually acted on. Box geometry is only a fallback for callers that have no such flag.
    Deriving this from geometry while the analyzer had decided otherwise produced two
    contradictory `face_detected` signals in one response (e.g. the analyzer rejecting an
    expanded crop as too small while the raw box still sanitized fine, or vice versa).
    """
    found = bool(face_found) if face_found is not None else (box is not None)
    return _check(
        "face_detected", found, 1.0 if found else 0.0,
        "yes" if found else "no",
        "Keep your face centred and filling the frame" if found
        else "No face found - point the camera straight at your face, fill the frame",
    )


def _check_face_size(box: Optional[FaceBox]) -> Dict[str, Any]:
    if box is None:
        return _check("face_size", False, 0.0, "unknown",
                      "Move closer - the face is too small for fine detail")
    px = min(box[2], box[3])
    score = _pass_ramp(px, FACE_PX_ZERO, FACE_PX_PASS, FACE_PX_FULL)
    passed = px >= FACE_PX_PASS
    hint = ("Move closer - the face is too small for fine detail" if not passed
            else "Keep the face large in the frame for fine detail")
    return _check("face_size", passed, score, f"{int(round(px))} px", hint)


def _check_sharpness(crop_gray: Optional[np.ndarray], on_face: bool,
                     native_long_side: Optional[int] = None) -> Dict[str, Any]:
    """Variance of the Laplacian on the resolution-normalised grayscale face crop. The crop is
    resampled to LAPLACIAN_NORM_SIDE in BOTH directions before measuring (see the module
    docstring), so one scale covers a 12MP phone and a 640px webcam.

    WHAT THIS CANNOT DO, and why the hint depends on the crop size.
    Upsampling invents no high-frequency content, so a crop smaller than LAPLACIAN_NORM_SIDE
    loses variance no matter how well focused it was. Measured on synthetic tack-sharp face
    texture through this exact code path: 512px native -> var 282, 400px -> 49, 320px -> 22,
    224px -> 5. FACE_PX_PASS is 224, so at the smallest face `face_size` accepts, sharpness
    CANNOT reach SHARP_PASS (40) and does not even clear SHARP_ZERO (15) - it scores 0.

    The measurement is still the one we want (a 224px face really does carry less usable
    detail, and the wrinkle segmenter really does need 1-3px ridges). What was wrong was the
    ADVICE: telling someone whose photo is perfectly still and in focus to "hold still / tap
    to focus" sends them to fix a problem they do not have. Below the normalisation side the
    binding constraint is resolution, so say that instead.
    """
    if crop_gray is None or crop_gray.size == 0:
        return _check("sharpness", False, 0.0, "unknown",
                      "Hold still / tap to focus - the image is blurry")
    lap = cv2.Laplacian(crop_gray, cv2.CV_64F)
    var = float(lap.var()) if lap.size else 0.0
    score = _pass_ramp(var, SHARP_ZERO, SHARP_PASS, SHARP_FULL)
    passed = var >= SHARP_PASS
    # An upsampled crop is resolution-limited, not necessarily blurry - and the two have
    # different remedies. Only claim "blurry" when the crop was big enough to tell.
    upsampled = (native_long_side is not None and 0 < native_long_side < LAPLACIAN_NORM_SIDE)
    if passed:
        hint = "Hold still and tap to focus before shooting"
    elif upsampled:
        hint = ("Move closer or use a higher-resolution camera - the face is too small to "
                "measure fine detail, so this cannot pass however sharp the photo is")
    else:
        hint = "Hold still / tap to focus - the image is blurry"
    return _check("sharpness", passed, score, f"{int(round(var))}", hint + _whole_frame_note(on_face))


def _check_exposure(crop_rgb: Optional[np.ndarray], crop_gray: Optional[np.ndarray],
                    on_face: bool) -> Dict[str, Any]:
    """Mean luminance of the face crop plus the fraction of clipped pixels. Clipped pixels are
    unrecoverable: crushed shadows hide acne lesions, blown highlights erase wrinkle ridges."""
    if crop_gray is None or crop_gray.size == 0 or crop_rgb is None or crop_rgb.size == 0:
        return _check("exposure", False, 0.0, "unknown",
                      "Face a window or add soft, even light")
    mean = float(crop_gray.mean())
    n = int(crop_rgb.shape[0]) * int(crop_rgb.shape[1])
    if n <= 0:
        clip = 0.0
    else:
        hi = crop_rgb.max(axis=2)
        lo = crop_rgb.min(axis=2)
        clip = float(np.count_nonzero((hi >= CLIP_HIGH) | (lo <= CLIP_LOW))) / float(n)

    mean_score = _band_pass_ramp(
        mean, EXPOSURE_DARK_ZERO, EXPOSURE_PASS[0], EXPOSURE_IDEAL[0],
        EXPOSURE_IDEAL[1], EXPOSURE_PASS[1], EXPOSURE_BRIGHT_ZERO)
    if clip <= CLIP_PASS:
        clip_score = 1.0 if clip <= CLIP_FREE else 0.5 + 0.5 * _ramp(clip, CLIP_PASS, CLIP_FREE)
    else:
        clip_score = 0.5 * _ramp(clip, CLIP_ZERO, CLIP_PASS)
    # min(), not a product: the score must cross 0.5 exactly when BOTH conditions pass.
    score = min(mean_score, _clamp01(clip_score))
    passed = (EXPOSURE_PASS[0] <= mean <= EXPOSURE_PASS[1]) and clip <= CLIP_PASS

    clip_pct = int(round(clip * 100))
    if mean < EXPOSURE_PASS[0]:
        hint = "Too dark - face a window or add light"
    elif mean > EXPOSURE_PASS[1]:
        hint = "Too bright - step out of direct sun and turn off the flash"
    elif clip > CLIP_PASS:
        hint = (f"Harsh light ({clip_pct}% of pixels clipped) - turn away from the lamp so "
                "highlights stop blowing out")
    else:
        hint = f"Use soft, even light on your face - avoid backlight ({clip_pct}% clipped)"
    hint += _whole_frame_note(on_face)

    # Contract-pinned value shape: "48 / 255". The clipping figure lives in the hint.
    return _check("exposure", passed, score, f"{int(round(mean))} / 255", hint)


def _check_frontality(box: Optional[FaceBox]) -> Dict[str, Any]:
    """APPROXIMATE head pose from the box ASPECT RATIO - we have no landmarks, so there is no
    eye line and no measured angle. A frontal box is ~0.75-0.85 w/h (YuNet) or square (Haar);
    a turned or tilted head foreshortens one axis. The relative departure from the accepted
    band is mapped LINEARLY to pseudo-degrees (POSE_DEG_PER_RATIO).

    Be clear about what this is NOT: it is not a measured pose angle, it cannot separate yaw
    from pitch from roll, it understates real yaw, and a head rotated about the camera axis
    that keeps the box shape intact is invisible to it. The hint and the warning say so in
    words; the `value` string keeps the short contract form ("4 deg tilt").

    The old acos() mapping is gone on purpose: acos is vertical near 1.0, so a box 2% narrower
    than the stated frontal band read as "~13 deg off-frontal" and failed ordinary frontal
    selfies. The linear map is gentler and monotonic, and puts the fail boundary at ~12% shape
    deviation (ratio ~0.66) - a visibly turned head.
    """
    if box is None:
        return _check("frontality", False, 0.0, "unknown",
                      "Look straight at the camera, keep head level")
    w, h = box[2], box[3]
    if h <= 0.0 or w <= 0.0:
        return _check("frontality", False, 0.0, "unknown",
                      "Look straight at the camera, keep head level")
    ratio = w / h
    lo_r, hi_r = RATIO_BAND
    # rel <= 1: how far outside the accepted band the box shape sits, in either direction.
    if ratio < lo_r:
        rel = ratio / max(lo_r, 1e-9)          # narrower than frontal -> turned head (yaw)
    elif ratio > hi_r:
        rel = hi_r / max(ratio, 1e-9)          # wider than square -> tilted head / bad box
    else:
        rel = 1.0                              # inside the band: no evidence of off-frontal
    deviation = 1.0 - _clamp01(rel)
    deg = min(POSE_DEG_MAX, POSE_DEG_PER_RATIO * deviation)
    score = _pass_ramp(deg, POSE_DEG_ZERO, POSE_DEG_PASS, 0.0)
    passed = deg <= POSE_DEG_PASS
    hint = ("Look straight at the camera, keep head level" if not passed
            else "Keep looking straight at the camera")
    hint += " (approximated from the detector box shape, not a measured pose angle)"
    return _check("frontality", passed, score, f"{int(round(deg))} deg tilt", hint)


def _sanitize_landmarks(landmarks: Optional[Any]) -> Optional[np.ndarray]:
    """YuNet's 5x2 landmark array (right eye, left eye, nose, mouth corners) or None."""
    if landmarks is None:
        return None
    try:
        lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    except Exception:
        return None
    if lm.shape[0] < 3 or not np.all(np.isfinite(lm[:3])):
        return None
    return lm


def landmark_pose(landmarks: Optional[Any]) -> Optional[Dict[str, float]]:
    """Roll (measured) and yaw (estimated) in degrees from the eyes and nose tip, or None.

    Signs are in IMAGE terms (the unmirrored photo): positive roll = the image-right eye sits
    lower; positive yaw = the nose tip sits to the image-right of the eye midpoint. Callers
    that talk to a person should not turn these into left/right words - a selfie preview is
    mirrored, so "turn left" would be wrong half the time."""
    lm = _sanitize_landmarks(landmarks)
    if lm is None:
        return None
    (ax, ay), (bx, by), (nx, ny) = lm[0], lm[1], lm[2]
    # YuNet labels the subject's right eye first, which is on the IMAGE left; order them by x
    if ax > bx:
        ax, ay, bx, by = bx, by, ax, ay
    dx, dy = bx - ax, by - ay
    iod = math.hypot(dx, dy)
    if iod < 4.0:
        return None
    roll = math.degrees(math.atan2(dy, dx))
    # project the nose offset onto the eye line, so a tilted head is not read as a turned one
    mx, my = (ax + bx) / 2.0, (ay + by) / 2.0
    along = ((nx - mx) * dx + (ny - my) * dy) / iod
    rel = along / iod
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, rel / NOSE_DEPTH_IOD))))
    return {"roll_deg": _r(roll, 1), "yaw_deg": _r(yaw, 1), "inter_eye_px": _r(iod, 1)}


def _check_frontality_landmarks(pose: Dict[str, float]) -> Dict[str, Any]:
    """Head pose from landmarks (see landmark_pose). The `value` keeps the contract shape
    ("N deg tilt"), reporting the larger of |roll| and |yaw|."""
    roll, yaw = abs(pose["roll_deg"]), abs(pose["yaw_deg"])
    # put both on the same pass scale: 0.5 exactly when the worse one sits on its threshold
    roll_s = _pass_ramp(roll, ROLL_DEG_PASS * 2.0, ROLL_DEG_PASS, 0.0)
    yaw_s = _pass_ramp(yaw, YAW_DEG_PASS * 2.0, YAW_DEG_PASS, 0.0)
    score = min(roll_s, yaw_s)
    passed = roll <= ROLL_DEG_PASS and yaw <= YAW_DEG_PASS
    if roll > ROLL_DEG_PASS and roll_s <= yaw_s:
        hint = "Keep your head level - your eyes should be on one horizontal line"
    elif yaw > YAW_DEG_PASS:
        hint = "Turn your face to look straight into the camera"
    else:
        hint = "Keep looking straight at the camera"
    hint += (f" (eye-line tilt {int(round(roll))} deg measured from landmarks; head turn "
             f"~{int(round(yaw))} deg estimated from nose position)")
    return _check("frontality", passed, score, f"{int(round(max(roll, yaw)))} deg tilt", hint)


def color_cast(crop_rgb: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Advisory white-balance check on the face crop. Returns None when it cannot measure."""
    if crop_rgb is None or crop_rgb.size == 0:
        return None
    try:
        lab = cv2.cvtColor(np.ascontiguousarray(crop_rgb[:, :, :3]), cv2.COLOR_RGB2LAB)
    except Exception:
        return None
    a = float(lab[:, :, 1].mean()) - 128.0
    b = float(lab[:, :, 2].mean()) - 128.0
    da, db = a - SKIN_AB_NEUTRAL[0], b - SKIN_AB_NEUTRAL[1]
    dist = math.hypot(da, db)
    tint = "none"
    if dist >= COLOR_CAST_WARN:
        # name the dominant direction in plain words
        if abs(db) >= abs(da):
            tint = "yellow / orange (warm indoor light)" if db > 0 else "blue (cool light or shade)"
        else:
            tint = "red / magenta" if da > 0 else "green (fluorescent light)"
    return {
        "a": _r(a, 1), "b": _r(b, 1), "distance": _r(dist, 1),
        "tinted": dist >= COLOR_CAST_WARN, "tint": tint,
        "hint": ("Light looks tinted " + tint + " - daylight from a window gives truer skin colour"
                 if dist >= COLOR_CAST_WARN else "Light colour looks neutral"),
        "affects_usable": False,
    }


def _check_framing(box: Optional[FaceBox], w: int, h: int) -> Dict[str, Any]:
    """Face area as a share of the frame. Small = subject too far; large = the EXPANDED crop
    the analyzer feeds the models probably cuts the forehead, which is exactly where the
    wrinkle segmenter finds most of its signal (see the FRAMING_* comment)."""
    total = float(w) * float(h)
    if box is None or total <= 0.0:
        return _check("framing", False, 0.0, "unknown",
                      "Fill more of the frame with your face")
    frac = _clamp01((box[2] * box[3]) / total)
    score = _band_pass_ramp(
        frac, FRAMING_SMALL_ZERO, FRAMING_PASS[0], FRAMING_IDEAL[0],
        FRAMING_IDEAL[1], FRAMING_PASS[1], FRAMING_LARGE_ZERO)
    passed = FRAMING_PASS[0] <= frac <= FRAMING_PASS[1]
    if frac < FRAMING_PASS[0]:
        hint = "Fill more of the frame with your face"
    elif frac > FRAMING_PASS[1]:
        hint = "Back off slightly - keep your whole forehead and chin in frame"
    else:
        hint = "Keep your whole face, forehead to chin, filling the frame"
    return _check("framing", passed, score, f"{int(round(frac * 100))}%", hint)


# ----------------------------------------------------------------------------
# Warnings
# ----------------------------------------------------------------------------
def _warning_for(chk: Dict[str, Any]) -> str:
    cid, label, value = chk["id"], chk["label"], chk["value"]
    if cid != "face_detected" and value in UNMEASURED_VALUES:
        return f"{label}: could not be measured - treat this result as unverified"
    if cid == "face_detected":
        return "Face detected: none found - models saw the whole photo, results are unreliable"
    if cid == "face_size":
        return f"Face resolution: too small ({value}) - fine detail is interpolated, not measured"
    if cid == "sharpness":
        return f"Sharpness: image is blurry ({value}) - wrinkle detail may be lost"
    if cid == "exposure":
        return f"Lighting: poor exposure ({value} mean luminance) - results may be unreliable"
    if cid == "frontality":
        return (f"Head pose: the detector box is off-square ({value}, approximated from box "
                "shape - not a measured pose angle) - results may be unreliable")
    if cid == "framing":
        return f"Face fills frame: poor framing ({value}) - part of the face may be missing"
    return f"{label}: failed ({value})"


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def assess(image_rgb: np.ndarray,
           face_box: Optional[Sequence[float]] = None,
           face_found: Optional[bool] = None,
           landmarks: Optional[Any] = None) -> Dict[str, Any]:
    """Score how usable an uploaded photo is for the five skin models.

    Args:
        image_rgb: HxWx3 uint8 RGB array - the ORIGINAL upload, not the face crop. All the
            geometric checks (size, framing) are only meaningful in original-image pixels.
        face_box: (x, y, w, h) in ORIGINAL-image pixels from the caller's already-run
            detector (`SkinAnalyzer._detect_and_crop_face`), or None when no face was found.
            This function deliberately does NOT build its own detector: the API detects once
            and passes the result in, so quality and inference always agree on the same face.
        face_found: the boolean the caller ACTUALLY ACTED ON - True when the models were fed
            a face crop, False when they were fed the whole frame. AUTHORITATIVE for the
            face_detected gate whenever it is not None; box geometry is used only as a
            fallback. This is what stops `image_quality.checks[0].pass` from contradicting
            the response's own `face_detected` field.
        landmarks: optional YuNet 5-point landmarks (5x2, original pixels). When present the
            frontality check measures eye-line roll and estimates head turn from them instead
            of guessing from the box shape; `pose` in the result says which was used.

    Returns:
        The `image_quality` object of the /analyze contract - `usable`, overall `score`,
        exactly six `checks` in the fixed order, and human-readable `warnings` for every
        failed check, most severe first. Never raises: any unexpected input degrades to a
        valid dict with `usable: false` rather than taking /analyze down with it.
    """
    try:
        if image_rgb is None or not isinstance(image_rgb, np.ndarray):
            return _degraded("no image")
        img = image_rgb
        if img.ndim == 2:  # grayscale upload - replicate so the checks still run
            img = np.repeat(img[:, :, None], 3, axis=2)
        if img.ndim != 3 or img.shape[2] < 3:
            return _degraded("unexpected image shape")
        img = img[:, :, :3]
        if img.dtype != np.uint8:
            img = np.clip(np.nan_to_num(img, nan=0.0), 0, 255).astype(np.uint8)
        h, w = int(img.shape[0]), int(img.shape[1])
        if h < 2 or w < 2:
            return _degraded("image too small")

        box = _sanitize_box(face_box, w, h)
        crop_rgb, on_face = _crop(img, box)
        pose = landmark_pose(landmarks) if box is not None else None

        # One grayscale conversion, resolution-normalised BOTH ways, shared by sharpness and
        # exposure. Down-only normalisation scored small crops on a different (easier) scale
        # than large ones - backwards, since a small crop is the less trustworthy input.
        # Remembered BEFORE normalisation: below LAPLACIAN_NORM_SIDE the sharpness number is
        # resolution-bound rather than focus-bound, and the two need different advice.
        native_long = int(max(crop_rgb.shape[0], crop_rgb.shape[1])) if crop_rgb is not None else 0
        try:
            gray = cv2.cvtColor(np.ascontiguousarray(crop_rgb), cv2.COLOR_RGB2GRAY)
            long_side = max(gray.shape[0], gray.shape[1])
            if long_side > 0 and long_side != LAPLACIAN_NORM_SIDE:
                s = LAPLACIAN_NORM_SIDE / float(long_side)
                interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
                gray = cv2.resize(gray, (max(1, int(round(gray.shape[1] * s))),
                                         max(1, int(round(gray.shape[0] * s)))),
                                  interpolation=interp)
        except Exception:
            gray = None

        checks: List[Dict[str, Any]] = [
            _check_face(box, face_found),
            _check_face_size(box),
            _check_sharpness(gray, on_face, native_long),
            _check_exposure(crop_rgb, gray, on_face),
            _check_frontality_landmarks(pose) if pose is not None else _check_frontality(box),
            _check_framing(box, w, h),
        ]

        by_id = {c["id"]: c for c in checks}
        # The gate is NOT part of the tally - it is a separate hard requirement, so the
        # constant means exactly what its comment says (see MIN_PASSING_CHECKS).
        gate_ok = bool(by_id["face_detected"]["pass"])
        n_pass = sum(1 for c in checks if c["pass"] and c["id"] != "face_detected")
        # If the grayscale conversion failed, sharpness and exposure were never measured at
        # all; the geometric checks alone must never be allowed to claim usability.
        measured = all(c["value"] not in UNMEASURED_VALUES for c in checks)
        usable = bool(gate_ok and n_pass >= MIN_PASSING_CHECKS and measured)
        overall = sum(float(c["score"]) for c in checks) / float(len(checks) or 1)

        # Most severe first: lowest score wins, ties broken by contract order (which puts the
        # face_detected gate ahead of everything else).
        failed = [(c["score"], i, c) for i, c in enumerate(checks) if not c["pass"]]
        failed.sort(key=lambda t: (t[0], t[1]))
        warnings = [_warning_for(c) for _, _, c in failed]

        out = {
            "usable": usable,
            "score": _r(_clamp01(overall)),
            "checks": checks,
            "warnings": warnings,
        }
        # Extras beyond the six-check contract. Both are additive keys; neither changes `usable`.
        out["pose"] = ({**pose, "method": "landmarks: roll measured, yaw estimated"}
                       if pose is not None else {"method": "detector box shape (no landmarks)"})
        cast = color_cast(crop_rgb if on_face else None)
        if cast is not None:
            out["color_cast"] = cast
            if cast["tinted"]:
                out["advisories"] = [cast["hint"]]
        return out
    except Exception as e:  # a quality checker must never 500 the endpoint it protects
        return _degraded(f"{type(e).__name__}: {e}")


# ----------------------------------------------------------------------------
# Live capture guidance (camera preview)
# ----------------------------------------------------------------------------
# The full `assess()` is meant for the photo that gets analysed. A camera preview needs
# something else: one short instruction, a few times a second, on a SMALL frame (the browser
# sends ~480 px so the round trip stays cheap). Pixel-detail checks (sharpness) are
# meaningless on a downscaled frame, so guidance only uses what survives downscaling:
# position, size, pose, brightness, colour. The shutter photo still goes through `assess()`.
GUIDE_CENTER_TOL = 0.12      # face centre may sit this far (fraction of frame) from the middle
GUIDE_FILL = (0.10, 0.40)    # face-box area share of the frame, same scale as FRAMING_PASS
GUIDE_DARK, GUIDE_BRIGHT = EXPOSURE_PASS


def guidance(image_rgb: np.ndarray,
             face_box: Optional[Sequence[float]],
             landmarks: Optional[Any] = None,
             source_long_side: Optional[int] = None) -> Dict[str, Any]:
    """One instruction for the live preview, most important first. Never raises.

    `source_long_side` is the long side of the camera frame BEFORE the browser downscaled it,
    so the face-resolution estimate refers to the photo the shutter will actually take."""
    try:
        img = np.asarray(image_rgb)
        if img.ndim != 3 or img.shape[2] < 3 or min(img.shape[:2]) < 16:
            return {"ready": False, "hint": "Waiting for the camera...", "hints": [], "measures": {}}
        img = img[:, :, :3]
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        box = _sanitize_box(face_box, w, h)
        hints: List[Tuple[str, str]] = []          # (id, words)
        measures: Dict[str, Any] = {}
        if box is None:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            mean = float(gray.mean())
            measures["brightness"] = int(round(mean))
            if mean < GUIDE_DARK * 0.7:
                hints.append(("light", "Too dark to find a face - face a window or turn on a light"))
            hints.append(("face", "Bring your face into the oval"))
            return {"ready": False, "hint": hints[0][1], "hints": [t for _, t in hints],
                    "ids": [i for i, _ in hints], "measures": measures}

        bx, by, bw, bh = box
        cx, cy = (bx + bw / 2.0) / w, (by + bh / 2.0) / h
        fill = (bw * bh) / float(w * h)
        scale = (float(source_long_side) / max(w, h)) if source_long_side else 1.0
        face_px = min(bw, bh) * scale
        crop = img[int(by):int(by + bh), int(bx):int(bx + bw)]
        gray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2GRAY) if crop.size else None
        mean = float(gray.mean()) if gray is not None else 0.0
        measures.update({"center": [_r(cx), _r(cy)], "fill": _r(fill, 3),
                         "face_px_estimate": int(round(face_px)), "brightness": int(round(mean))})

        if fill < GUIDE_FILL[0] or (source_long_side and face_px < FACE_PX_PASS):
            hints.append(("closer", "Move a little closer"))
        elif fill > GUIDE_FILL[1]:
            hints.append(("back", "Move back a little - keep your forehead and chin in view"))
        if abs(cx - 0.5) > GUIDE_CENTER_TOL or abs(cy - 0.5) > GUIDE_CENTER_TOL * 1.3:
            hints.append(("center", "Centre your face in the oval"))
        if mean < GUIDE_DARK:
            hints.append(("dark", "More light please - face a window or a lamp"))
        elif mean > GUIDE_BRIGHT:
            hints.append(("bright", "Too bright - step out of direct light"))
        pose = landmark_pose(landmarks)
        if pose is not None:
            measures["pose"] = pose
            if abs(pose["roll_deg"]) > ROLL_DEG_PASS:
                hints.append(("level", "Keep your head level"))
            if abs(pose["yaw_deg"]) > YAW_DEG_PASS:
                hints.append(("turn", "Look straight into the camera"))
        cast = color_cast(crop if crop.size else None)
        if cast is not None:
            measures["color_cast"] = {k: cast[k] for k in ("distance", "tinted", "tint")}
            if cast["tinted"]:
                hints.append(("tint", "The light is tinted - daylight works best"))
        ready = not any(i != "tint" for i, _ in hints)
        return {"ready": ready,
                "hint": hints[0][1] if hints else "Looks good - hold still and take the photo",
                "hints": [t for _, t in hints], "ids": [i for i, _ in hints],
                "measures": measures}
    except Exception as e:  # guidance must never break the preview
        return {"ready": False, "hint": "Hold on...", "hints": [], "measures": {},
                "error": f"{type(e).__name__}"}
