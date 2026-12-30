"""
Skin Analyser — real inference layer (matches the ACTUALLY-trained notebooks).

This REPLACES the old `inference/pipeline.py` + `models/*.py`, which were wired to an
abandoned architecture set (DEX age, HED wrinkle, timm-ViT skin type, scse U-Net++)
and could not load the notebook checkpoints. Each loader here mirrors exactly what the
corresponding notebook trained, so the promoted `.pt` checkpoints load cleanly.

Models served (checkpoint -> architecture):
  skin_type      classifier_dinov2_final.pt   DINOv2 ViT-B/14 + MLP head, 3 classes
  acne_severity  acne_severity_dinov2_final.pt DINOv2 ViT-B/14 + MLP head, 4 ordinal grades
  oily_seg       seg_unetpp_final.pt          smp U-Net++ EfficientNet-B4, 3 classes
  age            age_volo_mivolo_final.pt     timm volo_d1_224 (MiVOLO init) ordinal, 101 bins,
                                              expected-value decode — MAE 4.23y (ViT-B/16
                                              v1 ckpt still loads as fallback)
  wrinkle        wrinkle_seg_1024_final.pt    smp U-Net++ EfficientNet-B4 binary SEGMENTATION
                                              (nb-06 @1024px native res, FFHQ-Wrinkle manual
                                              masks, val Dice 0.632 / severity 60.5% exact,
                                              95.5% within-1; severity = mask coverage vs the
                                              GT-quartile thresholds stored in the checkpoint;
                                              the older 512px ckpt still loads as fallback)

All four classification/seg checkpoints are dicts saved as {'model_state': ..., ...}.
Any model whose checkpoint is absent is skipped (so partial setups still run) and reported
under `_missing`.

Face cropping: every model was trained on tightly aligned face crops (UTKFace, FFHQ,
CelebAMask, ACNE04). A face detector crops the face before inference so real selfies match
that distribution. Backend order: YuNet DNN (cv2.FaceDetectorYN + models/yunet.onnx —
robust to angled faces) -> Haar cascade (bundled with cv2, frontal-only) -> whole image.

DINOv2 loads its architecture code from torch.hub on first use (needs internet once; the
repo is then cached). We pass pretrained=False — the fine-tuned weights come from the
checkpoint, not the 330 MB pretrained download.
"""
from __future__ import annotations

import math
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:                      # package import (uvicorn serve.api:app)
    from . import quality
    from . import concerns
    from . import lighting
    from . import config
    from . import skin_reader
except ImportError:       # flat/script import
    import quality
    import concerns
    import lighting
    import config
    import skin_reader

# Rule-based skin tone + beta checks (serve/concerns.py). On by default; BETA_CONCERNS=0 turns
# them off (the models are unaffected).
BETA_CONCERNS = os.environ.get("BETA_CONCERNS", "1").lower() not in ("0", "false", "no")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ----------------------------------------------------------------------------
# Architectures — must match the notebooks exactly (key names depend on this)
# ----------------------------------------------------------------------------
class DINOv2Classifier(nn.Module):
    """nb-03 (skin type) and acne-severity. Backbone + LayerNorm->256->GELU->Drop->N head."""

    def __init__(self, num_classes: int, embed_dim: int = 768):
        super().__init__()
        self.backbone = torch.hub.load(
            "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8",
            "dinov2_vitb14", pretrained=False, verbose=False, trust_repo=True
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


class AgeModel(nn.Module):
    """Ordinal head over 101 age bins on a timm backbone.
    v2 (nb-04-v2, deployed): volo_d1_224 + MiVOLO init, 384-d — MAE 4.23y.
    v1 (nb-04): vit_base_patch16_224.augreg_in21k, 768-d — MAE 4.40y (fallback)."""

    def __init__(self, backbone_name: str = "volo_d1_224", embed_dim: int = 384,
                 max_age: int = 100):
        super().__init__()
        import timm

        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, max_age + 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def _build_segmenter():
    """nb-02. plain smp U-Net++ EfficientNet-B4, 3 classes (no scse, no boundary head)."""
    import segmentation_models_pytorch as smp

    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=3
    )


def _build_wrinkle_segmenter():
    """nb-06. smp U-Net++ EfficientNet-B4, 1 class (binary wrinkle mask)."""
    import segmentation_models_pytorch as smp

    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1
    )


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _state_dict(ckpt):
    """Notebooks save {'model_state': sd, ...}; tolerate a few key spellings + raw sd."""
    if isinstance(ckpt, dict):
        for k in ("model_state", "model_state_dict", "state_dict"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
    return ckpt


# ----------------------------------------------------------------------------
# Crop regimes
#
# A detector box (x, y, w, h) plus optional 5-point landmarks -> the region a model is fed.
# These are the regimes nb-09 scored on 3,402 held-out faces through the deployed age model
# (MAE, lower is better; "aligned baseline" = the training-style crop, 4.275):
#
#     sq1.0   4.315   square, side = max(w,h), centred on the box   <- adopted for age
#     box     4.423   the raw detector box
#     serve   4.945   x[-0.25w,+1.25w] y[-0.45h,+1.20h]             <- historical default
#     full    4.941   no detection at all
#
# `serve` scored the same as feeding the whole image: the expansion is so large that on most
# photos it runs off the frame (75% of crops clipped at a border) and the face ends up at
# ~40% of the 224 px input. The models trained on tight crops never saw that.
#
# nb-10 then asked the same question of the other models on THEIR held-out splits:
#
#     skin_type  full 0.9095  serve 0.8556  sq1.4 0.8698  sq1.0 0.7651  box 0.6968  -> ADOPT full
#                SUPERSEDED 2026-11-13 by `match0.21` (see _crop_match): `full` held on dataset
#                framing but collapsed at webcam framing (98.3% -> 72.2%); match0.21 = full there.
#     acne       full 0.8345  serve 0.8483  sq1.4 0.8483  sq1.0 0.8103  box 0.7931  -> keep serve
#     wrinkle    full 0.6318  serve 0.6198  sq1.4 0.6236  sq1.0 0.5863  box 0.5345  -> keep serve
#                (Dice; `serve` costs 0.012, under the 0.02 pre-registered bar)
#
# Any model whose checkpoint records a `crop_regime` is fed that regime; the rest keep `serve`
# because that is what they were validated against.
# ----------------------------------------------------------------------------
_Box = Tuple[float, float, float, float]


_Rect = Tuple[int, int, int, int]   # x1, y1, x2, y2 in original-image pixels (x2/y2 exclusive)


def _clip_rect(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Optional[_Rect]:
    """The pixel rectangle _clip_crop slices, or None when it degenerates below 24 px."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
    return (x1, y1, x2, y2) if (x2 - x1 >= 24 and y2 - y1 >= 24) else None


def _clip_crop(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Optional[np.ndarray]:
    r = _clip_rect(img, x1, y1, x2, y2)
    return None if r is None else img[r[1]:r[3], r[0]:r[2]]


# Where each axis-aligned regime sits in the ORIGINAL image. The face-map overlay needs this:
# a segmentation mask is produced in crop space, and drawing it back on the photo means knowing
# exactly which rectangle that crop was. Rotating (`aligned*`) regimes have no rectangle, so a
# model served one of those simply gets no overlay rather than a misplaced one.
def _rect_serve(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[_Rect]:
    bx, by, bw, bh = box
    return _clip_rect(img, bx - 0.25 * bw, by - 0.45 * bh, bx + 1.25 * bw, by + 1.20 * bh)


def _rect_box(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[_Rect]:
    bx, by, bw, bh = box
    return _clip_rect(img, bx, by, bx + bw, by + bh)


def _rect_sq(k: float):
    def f(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[_Rect]:
        bx, by, bw, bh = box
        cx, cy, side = bx + bw / 2, by + bh / 2, k * max(bw, bh)
        return _clip_rect(img, cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    return f


def _rect_match(frac: float):
    """The rectangle `_crop_match` slices; the whole image when it is already framed that tightly."""
    def f(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[_Rect]:
        bx, by, bw, bh = box
        h, w = img.shape[:2]
        side = float(np.sqrt(max(bw * bh, 1.0) / frac))
        if side >= min(h, w):
            return (0, 0, w, h)
        cx, cy = bx + bw / 2, by + bh / 2
        x1 = float(np.clip(cx - side / 2, 0, w - side))
        y1 = float(np.clip(cy - side / 2, 0, h - side))
        return _clip_rect(img, x1, y1, x1 + side, y1 + side)
    return f


def _rect_full(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[_Rect]:
    h, w = img.shape[:2]
    return (0, 0, w, h)


def _slice(img: np.ndarray, r: Optional[_Rect]) -> Optional[np.ndarray]:
    return None if r is None else img[r[1]:r[3], r[0]:r[2]]


def _crop_full(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """The whole upload, face or no face. nb-10 measured the skin-type classifier at 90.95% (inflated
    by copies of training photos in val, see docs/03-skin-type.md; the comparison is paired) on
    its own val frames and 85.56% on the `serve` crop of the same frames (paired CI on the
    gap [+3.3, +7.6] pp); every tighter crop was worse still, and 48/630 of its training-style
    images have no detectable face at all. That model learned from whole frames and wants
    the whole frame. Note the caveat in the model card: a phone selfie is a different kind of
    whole frame from a dataset image."""
    return img


def _crop_match(frac: float):
    """A square around the face sized so the face box fills `frac` of it - the framing the model
    was trained on - whatever the upload's framing. If that square would not fit in the image,
    the upload is already framed at least that tightly and is returned whole (== `full`).

    Why skin_type needs it (2026-11-13, 299 images of its own dataset, faces detected): `full`
    was adopted on dataset photos, where the face box fills a median 20.9% of the frame. A webcam
    selfie with the face at ~5% of the frame is a different input: `full` fell 98.3% -> 72.2% when
    the same images were placed on a plain wall at webcam framing, while `match0.21` held 94.0%
    (paired +21.7 pp, CI [+16.4, +26.8]) and cost -0.3 pp (CI [-2.0, +1.0]) on the original
    framing. Absolute accuracies are inflated (most of those images were training images); the
    paired differences are the measurement."""
    rect = _rect_match(frac)

    def f(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[np.ndarray]:
        h, w = img.shape[:2]
        r = rect(img, box, lm)
        return img if r == (0, 0, w, h) else _slice(img, r)
    return f


def _crop_serve(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[np.ndarray]:
    return _slice(img, _rect_serve(img, box, lm))


def _crop_box(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[np.ndarray]:
    return _slice(img, _rect_box(img, box, lm))


def _crop_sq(k: float):
    rect = _rect_sq(k)

    def f(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return _slice(img, rect(img, box, lm))
    return f


def _crop_aligned(k: float):
    """Eyes rotated level about their midpoint, then the square crop. Needs YuNet landmarks;
    without them (Haar fallback) it degrades to the unrotated square of the same size."""
    sq = _crop_sq(k)

    def f(img: np.ndarray, box: _Box, lm: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if lm is None or len(lm) < 2:
            return sq(img, box, None)
        (rx, ry), (lx, ly) = lm[0], lm[1]
        ang = float(np.degrees(np.arctan2(ly - ry, lx - rx)))
        ex, ey = (rx + lx) / 2, (ry + ly) / 2
        M = cv2.getRotationMatrix2D((float(ex), float(ey)), ang, 1.0)
        h, w = img.shape[:2]
        rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bx, by, bw, bh = box
        cx, cy = M @ np.array([bx + bw / 2, by + bh / 2, 1.0])
        side = k * max(bw, bh)
        return _clip_crop(rot, cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    return f


_CROP_REGIMES = {
    "full": _crop_full,
    "match0.21": _crop_match(0.21),
    "serve": _crop_serve,
    "box": _crop_box,
    **{f"sq{k}": _crop_sq(k) for k in (1.0, 1.2, 1.4, 1.6)},
    **{f"aligned{k}": _crop_aligned(k) for k in (1.0, 1.2, 1.4)},
}
# Same keys minus the rotating regimes. Kept in step with _CROP_REGIMES by a test.
_CROP_RECTS = {
    "full": _rect_full,
    "match0.21": _rect_match(0.21),
    "serve": _rect_serve,
    "box": _rect_box,
    **{f"sq{k}": _rect_sq(k) for k in (1.0, 1.2, 1.4, 1.6)},
}
DEFAULT_CROP_REGIME = "serve"


# ----------------------------------------------------------------------------
# Face-map overlay
#
# The two segmenters already produce per-pixel masks; until now the API threw them away and
# kept only a percentage. These helpers turn a mask into a small PNG plus the rectangle of the
# original photo it covers, so any client can draw it straight back on the face.
#
# Encoding: a 4-channel PNG, white RGB, the mask in alpha. The client tints it with its own
# colour (canvas `source-in`), so colours are a UI decision, not baked into the API.
# ----------------------------------------------------------------------------
OVERLAY_MAX_SIDE = {"wrinkle": 768, "oily_seg": 512}


def _overlay_png(mask: np.ndarray, out_w: int, out_h: int, boost: float = 1.0) -> str:
    """mask: HxW float in [0,1] (model space) -> base64 data-URL PNG at out_w x out_h.

    Downscaling uses area averaging, then `boost` lifts partial coverage so 1-2 px wrinkle
    lines survive a 1024 -> 768 resize instead of vanishing under a hard threshold."""
    import base64

    m = cv2.resize(mask.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_AREA)
    a = (np.clip(m * boost, 0.0, 1.0) * 255).astype(np.uint8)
    bgra = np.dstack([np.full_like(a, 255)] * 3 + [a])
    ok, buf = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise ValueError("png encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _overlay_layer(layer_id: str, label: str, source: str, mask: np.ndarray, rect: _Rect,
                   max_side: int, boost: float = 1.0, **extra) -> Dict:
    x1, y1, x2, y2 = rect
    cw, ch = x2 - x1, y2 - y1
    s = min(1.0, max_side / float(max(cw, ch)))
    ow, oh = max(1, int(round(cw * s))), max(1, int(round(ch * s)))
    out = {"id": layer_id, "label": label, "source": source,
           "bbox": [int(x1), int(y1), int(x2), int(y2)],
           "size": [ow, oh],
           "png": _overlay_png(mask, ow, oh, boost)}
    out.update(extra)
    return out


def _read_age_meta(ckpt):
    """Extract age-specific metadata from a checkpoint dict.

    Returns (mae, by_decade, crop_regime) where any field may be None.
    Unknown crop_regime strings are returned as None (callers warn).
    """
    if not isinstance(ckpt, dict):
        return None, None, None
    mae = round(float(ckpt["mae"]), 2) if isinstance(ckpt.get("mae"), (int, float)) else None
    raw_mbd = ckpt.get("mae_by_decade")
    by_decade = ({int(k): float(v) for k, v in raw_mbd.items()}
                 if isinstance(raw_mbd, dict) and raw_mbd else None)
    regime = ckpt.get("crop_regime") if isinstance(ckpt.get("crop_regime"), str) else None
    if regime is not None and regime not in _CROP_REGIMES:
        warnings.warn(f"[age] unknown crop_regime {regime!r}; not stored")
        regime = None
    return mae, by_decade, regime


def _read_ensemble_meta(ckpt, partner_file) -> Optional[Dict]:
    """The ensemble numbers stamped in an `age_alt` / `age_v2` checkpoint, if they were measured
    WITH exactly `partner_file` (one filename for the pair, a list of filenames for the trio). An
    ensemble's MAE is a property of the whole set, not of any member; if the members that loaded
    are not the ones it was measured with, there is no honest number to report and the caller
    must not serve the combination."""
    if not isinstance(ckpt, dict) or partner_file is None:
        return None
    want = list(partner_file) if isinstance(partner_file, (list, tuple)) else partner_file
    got = ckpt.get("ensemble_with")
    got = list(got) if isinstance(got, (list, tuple)) else got
    if got != want or (isinstance(want, list) and None in want):
        return None
    mae = ckpt.get("ensemble_mae")
    if not isinstance(mae, (int, float)):
        return None
    mbd = ckpt.get("ensemble_mae_by_decade")
    return {
        "with": partner_file,
        "mae": round(float(mae), 2),
        "mae_by_decade": ({int(k): float(v) for k, v in mbd.items()} if isinstance(mbd, dict) and mbd else None),
        "gain_vs_primary": ckpt.get("ensemble_gain_vs_v3"),
        "gain_ci95": ckpt.get("ensemble_gain_ci95"),
        "method": ckpt.get("ensemble_method", "mean of expected ages"),
        "measured_on": ckpt.get("ensemble_measured_on"),
        "n_members": len(want) + 1 if isinstance(want, list) else 2,
    }


def _preprocess(img_rgb: np.ndarray, size: int) -> torch.Tensor:
    """RGB uint8 HxWx3 -> (1,3,size,size) ImageNet-normalised float tensor."""
    x = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)


def classify_logits(logits: torch.Tensor, labels: List[str], temperature: Optional[float] = None,
                    basis: Optional[str] = None) -> Dict:
    """Logits -> the classifier dict, with optional temperature scaling.

    Temperature scaling (Guo et al. 2017) divides the logits by one constant fitted on held-out
    data. It never changes WHICH class wins - only how sure the model claims to be - so it is
    the safe way to make `confidence` and the 0.5 `low_confidence` line mean something. Without
    a fitted temperature the probabilities are the raw softmax, and `calibration` says so."""
    t = float(temperature) if temperature else 1.0
    probs = F.softmax(logits.float() / t, dim=-1)
    idx = int(probs.argmax())
    conf = round(float(probs[idx]), 4)
    srt = sorted((float(p) for p in probs), reverse=True)
    return {
        "class_index": idx,
        "label": labels[idx],
        "confidence": conf,
        "low_confidence": conf < 0.5,
        # gap between the top two classes: a 0.48 / 0.46 split is a coin toss even above 0.5
        "margin": round(srt[0] - (srt[1] if len(srt) > 1 else 0.0), 4),
        "probabilities": {labels[i]: round(float(probs[i]), 4) for i in range(len(labels))},
        "calibration": {
            "calibrated": temperature is not None,
            "temperature": round(t, 4),
            "basis": (basis or "temperature scaling") if temperature is not None else
                     "raw softmax - no temperature has been fitted for this checkpoint yet "
                     "(eval/calibrate.py), so confidence is the model's own, uncalibrated claim",
        },
    }


# A wrinkle coverage within this log-distance of a band edge (~ +/-20%) is "borderline": the
# severity label could flip on a re-take. Chosen, not fitted - eval/repeatability.py is how to
# replace it with a measured photo-to-photo spread.
WRINKLE_BORDERLINE_LOG = math.log(1.20)


def wrinkle_band_margin(coverage: float, thresholds) -> Dict:
    """Distance from the wrinkle coverage to the nearest severity-band edge."""
    try:
        thr = [float(t) for t in thresholds if float(t) > 0]
    except Exception:
        thr = []
    if not thr:
        return {"nearest_edge": None, "log_ratio": None, "relative": None}
    c = max(float(coverage), 1e-6)
    nearest = min(thr, key=lambda t: abs(math.log(c / t)))
    lr = abs(math.log(c / nearest))
    return {"nearest_edge": round(nearest, 5), "log_ratio": round(lr, 4),
            "relative": round(c / nearest - 1.0, 3),
            "basis": "how far coverage sits from the nearest severity-band edge; under "
                     f"{round((math.exp(WRINKLE_BORDERLINE_LOG) - 1) * 100)}% away the band "
                     "could flip on a re-take, so low_confidence is set"}


# ----------------------------------------------------------------------------
# Analyzer
# ----------------------------------------------------------------------------
class SkinAnalyzer:
    SKIN_TYPES = ["oily", "dry", "normal"]
    ACNE_GRADES = ["mild", "moderate", "severe", "very_severe"]
    WRINKLE_LEVELS = ["none", "mild", "moderate", "severe"]
    SEG_CLASSES = ["background", "t_zone", "general_oily"]

    # (key, [candidate checkpoint filenames], input_size)
    _SPEC = {
        "skin_type": (["classifier_dinov2_final.pt", "classifier_dinov2_last.pt",
                       "classifier_dinov2_best.pt", "skin_classifier.pth"], 224),
        "acne_severity": (["acne_severity_dinov2_final.pt", "acne_severity_dinov2_last.pt",
                           "acne_severity_dinov2_best.pt"], 224),
        "oily_seg": (["seg_unetpp_final.pt", "seg_unetpp_best.pt", "segmentation.pth"], 512),
        "age": (["age_volo_v3_final.pt",
                 "age_volo_mivolo_final.pt", "age_volo_mivolo_last.pt",
                 "age_vitb16_final.pt", "age_vitb16_last.pt"], 224),
        # Second age member. v3 (trained+served on `serve`) and v3b (trained+served on `sq1.0`)
        # tie alone - 4.146 vs 4.188, CI through zero - but they saw different views of every
        # face, and the mean of their two estimates scores 4.071 on the same 3,402 held-out
        # faces (paired CI [+0.03, +0.12] vs v3), with the largest gains where v3 is weakest:
        # Black faces +0.18 y, 70s/80s +0.5 y. Cost: one extra 0.11 s pass. The ensemble's own
        # measured MAE and per-decade table are stamped in THIS checkpoint (`ensemble_*` keys)
        # and are used only when its declared partner is the primary that actually loaded.
        "age_alt": (["age_volo_v3_sq1.0_final.pt"], 224),
        # Third age member: the v2 weights on the `serve` crop. Worst alone (4.97) but the least
        # biased on young adults (+0.77 y at 18-24, where v3/v3b read +2.1/+2.7). The equal mean
        # of all three costs 0.11 y overall and gains 0.28 y at 18-24 / 0.11 y at 15-34 - the
        # app's audience. Numbers and their derivation: serve/stamp_age_trio.py. Served only
        # when BOTH partners it was measured with loaded.
        "age_v2": (["age_volo_v2_member_final.pt"], 224),
        "wrinkle": (["wrinkle_seg_1024_final.pt", "wrinkle_seg_unetpp_final.pt",
                     "wrinkle_seg_unetpp_last.pt", "wrinkle_seg_best.pt"], 512),
    }
    # Absent optional members are simply not loaded - they never appear in `missing`, so a
    # deployment without the second age checkpoint is a healthy single-model deployment.
    _OPTIONAL = {"age_alt", "age_v2"}
    _AGE_KEYS = ("age", "age_alt", "age_v2")
    # The two U-Net++ segmenters take most of a CPU scan. Channels-last convolutions ran about
    # 15% (wrinkle, 1024 px) and 29% (oily_seg) faster on 4 laptop threads, and wrinkle 27% on 2
    # (8.3 -> 6.1 s, alternating runs, n=3 each on a busy machine), with the same mask
    # pixel for pixel and logits within 2e-5 (one generated portrait, torch 2.14).
    _CHANNELS_LAST = ("wrinkle", "oily_seg")
    # fallback if a checkpoint predates the thresholds (GT coverage quartiles from nb-06)
    _DEFAULT_WRINKLE_THRESHOLDS = [0.0032, 0.0054, 0.0082]

    def __init__(self, checkpoint_dir: str = "checkpoints", device: Optional[str] = None):
        self.dir = Path(checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # On a shared CPU host torch sizes its thread pool from the HOST's cores, not the
        # container's 2 vCPUs, and the oversubscribed threads fight each other. TORCH_THREADS
        # (set in deploy/Dockerfile) pins it; unset leaves torch's own default.
        n = os.environ.get("TORCH_THREADS", "").strip()
        if self.device.type == "cpu" and n.isdigit() and int(n) > 0:
            torch.set_num_threads(int(n))
        self.models: Dict[str, nn.Module] = {}
        self.sizes: Dict[str, int] = {}
        self.loaded: List[str] = []
        self.missing: List[str] = []
        self.wrinkle_thresholds: List[float] = list(self._DEFAULT_WRINKLE_THRESHOLDS)
        self.age_mae_years: float = 4.23   # overwritten per the age ckpt actually loaded
        # Which crop each model is fed. Every model was trained on some crop geometry, and
        # nb-09 measured what serving the wrong one costs the age model: +0.67 y MAE, with
        # the production crop scoring the same as no face detection at all. A checkpoint that
        # records its `crop_regime` is served that regime; anything else gets "serve", the
        # historical default. See _crop_for().
        self.crop_regime: Dict[str, str] = {}
        self.age_mae_by_decade: Optional[Dict[int, float]] = None
        # Filled only when age_alt loads AND its stamped partner is the age checkpoint that
        # actually loaded: {"mae", "mae_by_decade", "with", "gain_ci95", ...}. See _estimate_age.
        self.age_ensemble: Optional[Dict] = None
        self._age_primary_file: Optional[str] = None
        self._age_alt_file: Optional[str] = None
        # Temperature-scaling constants per classifier, read from the checkpoint key
        # `temperature` (fitted by eval/calibrate.py on the held-out split). 1.0 = the raw
        # softmax, which is what every checkpoint carries until someone runs the fit.
        self.temperature: Dict[str, float] = {}
        self.calibration_basis: Dict[str, str] = {}
        self.face_init_error: Optional[str] = None
        self.last_face_status: str = "not_run"
        # cv2.FaceDetectorYN keeps per-call state (setInputSize); the live-guidance endpoint
        # and the inference worker call it from different threads.
        self._face_lock = threading.Lock()
        self._face_backend: Optional[str] = None
        self._face_detector = self._build_face_detector()
        self._load_all()
        self.skin_reader: Optional[skin_reader.SkinReader] = None
        if config.SKIN_READER:
            self._load_skin_reader()

    # -- loading ------------------------------------------------------------
    def _find(self, names: List[str]) -> Optional[Path]:
        for n in names:
            # exact in checkpoints/, then anywhere beneath it (datasets keep nested paths)
            p = self.dir / n
            if p.exists():
                return p
            hits = list(self.dir.rglob(n))
            if hits:
                return hits[0]
        return None

    def _build(self, key: str, path: Optional[Path] = None) -> nn.Module:
        if key == "skin_type":
            return DINOv2Classifier(num_classes=3)
        if key == "acne_severity":
            return DINOv2Classifier(num_classes=4)
        if key == "oily_seg":
            return _build_segmenter()
        if key in self._AGE_KEYS:
            # arch is determined by which checkpoint was found
            if path is not None and "vitb16" in path.name.lower():
                return AgeModel("vit_base_patch16_224.augreg_in21k", embed_dim=768)
            return AgeModel("volo_d1_224", embed_dim=384)
        if key == "wrinkle":
            return _build_wrinkle_segmenter()
        raise KeyError(key)

    def _conv_format(self) -> torch.memory_format:
        """Memory layout for the convolutional segmenters; only measured, so only used, on CPU."""
        return torch.channels_last if self.device.type == "cpu" else torch.contiguous_format

    def _load_all(self):
        for key, (names, size) in self._SPEC.items():
            path = self._find(names)
            if path is None:
                if key not in self._OPTIONAL:
                    self.missing.append(key)
                continue
            try:
                model = self._build(key, path)
                ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
                if key == "wrinkle" and isinstance(ckpt, dict):
                    self.wrinkle_thresholds = list(
                        ckpt.get("severity_thresholds", self._DEFAULT_WRINKLE_THRESHOLDS))
                # the 1024-native retrain must also be served at 1024 (train/serve match)
                if key == "wrinkle" and "1024" in path.name:
                    size = 1024
                # report the MAE belonging to the checkpoint that actually loaded
                if key == "age":
                    age_mae, age_mbd, age_regime = _read_age_meta(ckpt)
                    if age_mae is not None:
                        self.age_mae_years = age_mae
                    else:
                        self.age_mae_years = 4.40 if "vitb16" in path.name.lower() else 4.23
                    if age_mbd is not None:
                        self.age_mae_by_decade = age_mbd
                    if age_regime is not None:
                        self.crop_regime[key] = age_regime
                    self._age_primary_file = path.name
                elif key == "age_alt":
                    # its own crop, like any model; its ensemble numbers count only if the
                    # partner it was measured with is the primary that loaded (dict order
                    # guarantees "age" was processed first)
                    _, _, alt_regime = _read_age_meta(ckpt)
                    if alt_regime is not None:
                        self.crop_regime[key] = alt_regime
                    ens = _read_ensemble_meta(ckpt, self._age_primary_file)
                    if ens is None:
                        warnings.warn(f"[age_alt] {path.name} has no ensemble metadata for partner "
                                      f"{self._age_primary_file!r}; loading it would serve an "
                                      f"unmeasured combination - skipped")
                        continue
                    self.age_ensemble = ens
                    self._age_alt_file = path.name
                elif key == "age_v2":
                    # the trio's numbers count only if BOTH partners it was measured with are
                    # the ones that loaded (age_alt was skipped -> _age_alt_file is None -> no)
                    _, _, v2_regime = _read_age_meta(ckpt)
                    if v2_regime is not None:
                        self.crop_regime[key] = v2_regime
                    ens = _read_ensemble_meta(ckpt, [self._age_primary_file, self._age_alt_file])
                    if ens is None:
                        warnings.warn(f"[age_v2] {path.name} was not measured with "
                                      f"{self._age_primary_file!r} + {self._age_alt_file!r}; "
                                      f"loading it would serve an unmeasured combination - skipped")
                        continue
                    self.age_ensemble = ens
                else:
                    if key in ("skin_type", "acne_severity") and isinstance(ckpt, dict):
                        t = ckpt.get("temperature")
                        if isinstance(t, (int, float)) and 0.05 <= float(t) <= 20.0:
                            self.temperature[key] = float(t)
                            self.calibration_basis[key] = str(
                                ckpt.get("temperature_basis") or "temperature scaling")
                        elif t is not None:
                            warnings.warn(f"[{key}] ignoring out-of-range temperature {t!r}")
                    # a checkpoint that names its training crop is served that crop
                    regime = ckpt.get("crop_regime") if isinstance(ckpt, dict) else None
                    if isinstance(regime, str) and regime in _CROP_REGIMES:
                        self.crop_regime[key] = regime
                    elif isinstance(regime, str):
                        warnings.warn(f"[{key}] unknown crop_regime {regime!r} in {path.name}; "
                                      f"serving the default crop")
                sd = _state_dict(ckpt)
                model.load_state_dict(sd, strict=True)
                model.to(self.device).eval()
                if key in self._CHANNELS_LAST:
                    model.to(memory_format=self._conv_format())
                self.models[key] = model
                self.sizes[key] = size
                self.loaded.append(key)
            except Exception as e:  # one bad/missing model must not kill the rest
                warnings.warn(f"[{key}] failed to load {path.name}: {e}")
                self.missing.append(key)

    def _load_skin_reader(self) -> None:
        """Optional and switched on by SKIN_READER=1. Without it, or if its file is bad, the acne
        model and the colour rules do the work as before."""
        path = self._find([skin_reader.FILE_NAME])
        try:
            if path is None:
                raise FileNotFoundError(f"{skin_reader.FILE_NAME} is not in {self.dir}")
            self.skin_reader = skin_reader.SkinReader(path, self.device)
            self.loaded.append("skin_reader")
        except Exception as e:
            warnings.warn(f"[skin_reader] failed to load: {e}")
            self.missing.append("skin_reader")

    def _read_skin(self, image_rgb: np.ndarray, lm) -> Dict[str, Dict]:
        if self.skin_reader is None or lm is None:      # it needs the eyes to level the face
            return {}
        try:
            return self.skin_reader.read(image_rgb, lm)
        except Exception as e:                          # one failed reading must not lose the scan
            warnings.warn(f"[skin_reader] failed on this photo: {e}")
            return {}

    # -- face detection -----------------------------------------------------
    @staticmethod
    def _find_yunet_onnx() -> Optional[str]:
        cands = [
            os.environ.get("YUNET_ONNX", ""),
            "models/yunet.onnx",
            str(Path(__file__).resolve().parent.parent / "models" / "yunet.onnx"),
        ]
        for c in cands:
            if c and os.path.isfile(c):
                return c
        return None

    def _build_face_detector(self):
        # Prefer YuNet DNN (robust to angled faces); fall back to Haar (frontal-only).
        onnx = self._find_yunet_onnx()
        if onnx and hasattr(cv2, "FaceDetectorYN"):
            try:
                det = cv2.FaceDetectorYN.create(onnx, "", (320, 320), score_threshold=0.6)
                self._face_backend = "yunet"
                return det
            except Exception as e:
                self.face_init_error = f"yunet {type(e).__name__}: {e}"
        elif not onnx:
            self.face_init_error = "yunet onnx not found"
        try:
            xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cc = cv2.CascadeClassifier(xml)
            if not cc.empty():
                self._face_backend = "haar"
                return cc
            self.face_init_error = (self.face_init_error or "") + " | haar cascade empty"
        except Exception as e:
            self.face_init_error = (self.face_init_error or "") + f" | haar {type(e).__name__}: {e}"
        return None

    def detect_face(self, image_rgb: np.ndarray, record_status: bool = False):
        """Public, thread-safe detection for callers outside analyze() (live guidance).
        Does not overwrite `last_face_status` unless asked, so /health keeps reporting the
        last real analysis rather than the last preview frame."""
        prev = self.last_face_status
        out = self._detect_face(image_rgb)
        if not record_status:
            self.last_face_status = prev
        return out

    def _detect_face(self, image_rgb: np.ndarray):
        with self._face_lock:
            return self._detect_face_locked(image_rgb)

    def _detect_face_locked(self, image_rgb: np.ndarray):
        """Return (box, landmarks) for the largest detected face, or (None, None).

        `box` is the RAW detector box (x, y, w, h) in ORIGINAL-image pixels. `landmarks` is
        the YuNet 5-point array (right eye, left eye, nose, mouth corners) in the same pixels,
        or None under the Haar fallback. Both are returned rather than stashed on self because
        FastAPI runs the sync analyze() in a threadpool, so an instance attribute would leak
        across concurrent requests.
        """
        if self._face_detector is None:
            self.last_face_status = "no_detector"
            return None, None
        h, w = image_rgb.shape[:2]
        try:
            if self._face_backend == "yunet":
                bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                scale = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
                small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
                self._face_detector.setInputSize((small.shape[1], small.shape[0]))
                _, faces = self._face_detector.detect(small)
                if faces is not None and len(faces):
                    f = max(faces, key=lambda r: r[2] * r[3])
                    box = (float(f[0] / scale), float(f[1] / scale),
                           float(f[2] / scale), float(f[3] / scale))
                    lm = (np.asarray(f[4:14], dtype=np.float32) / scale).reshape(5, 2)
                    self.last_face_status = f"ok:{self._face_backend}"
                    return box, lm
            else:  # haar
                gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
                faces = self._face_detector.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
                if len(faces):
                    fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                    self.last_face_status = f"ok:{self._face_backend}"
                    return (float(fx), float(fy), float(fw), float(fh)), None
        except Exception as e:
            self.last_face_status = f"process_error: {type(e).__name__}: {e}"
            return None, None
        self.last_face_status = "no_detection"
        return None, None

    def _crop_for(self, key: str, image_rgb: np.ndarray, box, lm) -> np.ndarray:
        """The region model `key` is fed: its checkpoint's crop regime if it declared one,
        else the historical default. Falls back to the whole image when no face was found or
        the crop degenerates - that path is measurably worse (nb-09: 4.94 vs 4.31 y for age)
        and the quality gate is what tells the user."""
        if box is None:
            return image_rgb
        regime = self.crop_regime.get(key, DEFAULT_CROP_REGIME)
        crop = _CROP_REGIMES[regime](image_rgb, box, lm)
        return crop if crop is not None else image_rgb

    def _rect_for(self, key: str, image_rgb: np.ndarray, box, lm) -> Optional[_Rect]:
        """Where _crop_for's crop sits in the original image, for drawing masks back on it.
        Mirrors _crop_for's fallbacks exactly (no face / degenerate crop -> whole image).
        None for a rotating regime, whose crop is not a rectangle of the photo."""
        full = (0, 0, image_rgb.shape[1], image_rgb.shape[0])
        if box is None:
            return full
        regime = self.crop_regime.get(key, DEFAULT_CROP_REGIME)
        fn = _CROP_RECTS.get(regime)
        if fn is None:
            return None
        r = fn(image_rgb, box, lm)
        return r if r is not None else full

    def _detect_and_crop_face(self, image_rgb: np.ndarray):
        """Compatibility shim for callers that want one default crop: (crop, found, box)."""
        box, lm = self._detect_face(image_rgb)
        if box is None:
            return image_rgb, False, None
        crop = _crop_serve(image_rgb, box, lm)
        if crop is None:
            self.last_face_status = "box_too_small"
            return image_rgb, False, None
        return crop, True, box

    # -- inference ----------------------------------------------------------
    @torch.inference_mode()
    def analyze(self, image_rgb: np.ndarray, overlays: bool = True) -> Dict:
        if image_rgb.dtype != np.uint8:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
        # Detect once; crop PER MODEL. Each model is fed the crop geometry its checkpoint
        # was validated under (see _crop_for), and falls back to the whole image when no face
        # is found.
        face_box, face_lm = self._detect_face(image_rgb)
        face_found = face_box is not None
        crop = lambda key: self._crop_for(key, image_rgb, face_box, face_lm)  # noqa: E731
        out: Dict = {"status": "success", "face_detected": face_found,
                     # assessed on the ORIGINAL upload (the geometric checks need original
                     # pixels), using the box this same detection produced — so the quality
                     # gate and the models can never disagree about which face was analysed.
                     "image_quality": quality.assess(image_rgb, face_box, face_found, face_lm),
                     "_loaded": list(self.loaded), "_missing": list(self.missing),
                     "_crop_regime": {k: self.crop_regime.get(k, DEFAULT_CROP_REGIME)
                                      for k in self.loaded}}

        # Per-model wall time, so latency claims are measured rather than guessed.
        timing: Dict[str, float] = {}
        t = time.perf_counter()

        def lap(key: str) -> None:
            nonlocal t
            now = time.perf_counter()
            timing[key] = round((now - t) * 1000.0, 1)
            t = now

        lap("detect_and_quality")
        if config.SKIN_TYPE_ENABLED and "skin_type" in self.models:   # off: see config.py
            out["skin_type"] = self._classify("skin_type", crop("skin_type"), self.SKIN_TYPES)
            lap("skin_type")
        reading = self._read_skin(image_rgb, face_lm)
        if self.skin_reader is not None:
            lap("skin_reader")
        if "acne" in reading:
            out["acne"] = skin_reader.as_acne(reading["acne"])
        elif "acne_severity" in self.models:
            r = self._classify("acne_severity", crop("acne_severity"), self.ACNE_GRADES)
            r["grade"] = r.pop("class_index")
            out["acne"] = r
            lap("acne_severity")
        masks: Dict[str, np.ndarray] = {}
        if "wrinkle" in self.models:
            out["wrinkle"] = self._wrinkle_from_seg(crop("wrinkle"))
            masks["wrinkle"] = out["wrinkle"].pop("_mask")
            lap("wrinkle")
        if "age" in self.models:
            out["age"] = self._estimate_age({k: crop(k) for k in self._AGE_KEYS if k in self.models})
            lap("age")
        if "oily_seg" in self.models:
            out["oily_regions"] = self._segment(crop("oily_seg"))
            masks["oily_seg"] = out["oily_regions"].pop("_mask")
            lap("oily_seg")
        concern_layers: List[Dict] = []
        if BETA_CONCERNS:
            # Rule-based, no weights: skin tone (ITA) + the beta checks. See serve/concerns.py.
            skin = self._face_skin_mask(image_rgb, face_box, face_lm, masks)
            c = concerns.measure(image_rgb, face_lm, out["image_quality"], face_skin_mask=skin,
                                 overlays=overlays)
            out["skin_tone"] = c["skin_tone"]
            out["beta"] = {k: (skin_reader.as_beta(k, reading[k], v) if k in reading else v)
                           for k, v in c["beta"].items()}
            out["not_measured"] = c.get("not_measured", {})
            concern_layers = c.get("layers", [])
            lap("concerns")
        if overlays:
            out["overlays"] = self._build_overlays(image_rgb, face_box, face_lm, masks, out)
            out["overlays"]["layers"].extend(concern_layers)
            lap("overlays")
        timing["total"] = round(sum(timing.values()), 1)
        out["_timing_ms"] = timing
        out["_threads"] = torch.get_num_threads()
        return out

    def _face_skin_mask(self, image_rgb: np.ndarray, box, lm, masks: Dict[str, np.ndarray]):
        """Face pixels (t-zone + rest of face) from the region segmenter, in photo pixels, so
        the colour measurements skip hair and background. None when that model is absent or
        its crop rotates - concerns.py then relies on its colour rule alone."""
        m = masks.get("oily_seg")
        if m is None:
            return None
        try:
            rect = self._rect_for("oily_seg", image_rgb, box, lm)
            if rect is None:
                return None
            x1, y1, x2, y2 = rect
            full = np.zeros(image_rgb.shape[:2], np.uint8)
            full[y1:y2, x1:x2] = cv2.resize((m > 0).astype(np.uint8), (x2 - x1, y2 - y1),
                                            interpolation=cv2.INTER_NEAREST)
            return full if full.any() else None
        except Exception:  # pragma: no cover - defensive
            return None

    def _build_overlays(self, image_rgb: np.ndarray, box, lm, masks: Dict[str, np.ndarray],
                        out: Dict) -> Dict:
        """Masks -> drawable layers in original-image coordinates. Never fails the scan: an
        overlay is a display aid, so any problem drops that layer and says why."""
        h, w = image_rgb.shape[:2]
        layers: List[Dict] = []
        skipped: Dict[str, str] = {}
        for key, mask in masks.items():
            try:
                rect = self._rect_for(key, image_rgb, box, lm)
                if rect is None:
                    skipped[key] = (f"crop regime {self.crop_regime.get(key)!r} rotates the face, "
                                    "so its mask has no rectangle on the photo")
                    continue
                if key == "wrinkle":
                    w_out = out.get("wrinkle") or {}
                    layers.append(_overlay_layer(
                        "wrinkle", "Lines", "wrinkle", mask, rect,
                        OVERLAY_MAX_SIDE["wrinkle"], boost=2.5,
                        percent=w_out.get("coverage_percent"), percent_of="crop",
                        default_on=True))
                elif key == "oily_seg":
                    o = out.get("oily_regions") or {}
                    areas = o.get("class_areas") or {}
                    face = float(areas.get("t_zone", 0)) + float(areas.get("general_oily", 0))
                    rest = round(float(areas.get("general_oily", 0)) / face * 100, 1) if face > 1e-6 else 0.0
                    layers.append(_overlay_layer(
                        "t_zone", "T-zone", "oily_seg", (mask == 1).astype(np.float32), rect,
                        OVERLAY_MAX_SIDE["oily_seg"],
                        percent=o.get("t_zone_percent_of_face"), percent_of="face",
                        default_on=True))
                    layers.append(_overlay_layer(
                        "face_rest", "Rest of face", "oily_seg", (mask == 2).astype(np.float32),
                        rect, OVERLAY_MAX_SIDE["oily_seg"],
                        percent=rest, percent_of="face", default_on=False))
            except Exception as e:  # pragma: no cover - defensive
                skipped[key] = f"{type(e).__name__}: {e}"
        return {
            "image_size": [int(w), int(h)],
            "layers": layers,
            "skipped": skipped,
            "no_map": (["skin_type"] if config.SKIN_TYPE_ENABLED else []) + ["acne"],
            "no_map_reason": ("Skin type and breakouts are whole-face grades from classifiers; "
                              "they do not say where on the face, so they have no map."
                              if config.SKIN_TYPE_ENABLED else
                              "Breakouts are a whole-face grade from a classifier; it does not "
                              "say where on the face, so it has no map."),
            "how_to_draw": "Each layer's PNG holds the mask in its alpha channel. Draw it scaled "
                           "into `bbox` ([x1, y1, x2, y2], pixels of the uploaded image after "
                           "EXIF rotation) and tint it with any colour.",
        }

    def _classify(self, key: str, img: np.ndarray, labels: List[str]) -> Dict:
        x = _preprocess(img, self.sizes[key]).to(self.device)
        logits = self.models[key](x)
        return classify_logits(logits[0].cpu(), labels, self.temperature.get(key),
                               self.calibration_basis.get(key))

    def _expected_age(self, key: str, img: np.ndarray) -> float:
        """Expected value over the 101 bins for one age member, fed its own crop."""
        x = _preprocess(img, self.sizes[key]).to(self.device)
        probs = F.softmax(self.models[key](x), dim=1)[0].cpu()
        bins = torch.arange(probs.shape[0], dtype=torch.float32)
        return float((probs * bins).sum())

    def _estimate_age(self, crops: Dict[str, np.ndarray]) -> Dict:
        """`crops` maps each loaded age member ("age", optionally "age_alt", "age_v2") to ITS crop.

        With one member this is the v3 estimate. With the full ensemble the reported age is the
        mean of the members' expected ages, and the MAE / per-decade table come from the numbers
        stamped in the last member's checkpoint (measured for exactly that set on the held-out
        split). If the member count does not match what was measured, the ensemble numbers are
        not reported and the primary alone is served. Every member's estimate is returned so
        nothing is hidden by the average."""
        # Warm-lamp / under-exposed crops read older (off-distribution for the daylight
        # training set). No-op for well-lit crops, so daylight accuracy is untouched.
        adjusted, light_info = {}, {}
        for k, c in crops.items():
            adjusted[k], light_info[k] = lighting.normalise_for_age(c)
        members = {k: self._expected_age(k, adjusted[k]) for k in self._AGE_KEYS
                   if k in self.models and k in adjusted}
        ensemble = (self.age_ensemble is not None
                    and len(members) == self.age_ensemble.get("n_members", 2))
        if not ensemble and "age" in members:
            # an unmeasured subset is never averaged: serve the primary, whose MAE we know
            members = {"age": members["age"]}
        age = sum(members.values()) / len(members)
        mae = self.age_ensemble["mae"] if ensemble else self.age_mae_years
        mbd = (self.age_ensemble["mae_by_decade"] if ensemble else self.age_mae_by_decade)
        out: Dict = {"predicted_age": round(age, 1),
                     # report the MAE of what actually produced this number, not a constant
                     "mae_years": mae,
                     "crop_regime": self.crop_regime.get("age", DEFAULT_CROP_REGIME),
                     "lighting": light_info.get("age", {"adjusted": False})}
        if mbd:
            # per-decade error measured for THIS model/pair under THIS crop; schema.py uses it
            # for the per-prediction uncertainty instead of a module constant
            out["mae_by_decade"] = {int(k): round(v, 2) for k, v in mbd.items()}
        if ensemble:
            out["ensemble"] = {
                "method": self.age_ensemble["method"],
                "members": {k: {"predicted_age": round(v, 1),
                                "crop_regime": self.crop_regime.get(k, DEFAULT_CROP_REGIME)}
                            for k, v in members.items()},
                "gain_vs_single_years": self.age_ensemble.get("gain_vs_primary"),
                "gain_ci95": self.age_ensemble.get("gain_ci95"),
                "basis": self.age_ensemble.get("measured_on"),
            }
        return out

    def _wrinkle_from_seg(self, img: np.ndarray) -> Dict:
        """Binary wrinkle mask -> pixel coverage -> severity via the checkpoint's
        GT-quartile thresholds. confidence = mean sigmoid prob over predicted pixels."""
        x = _preprocess(img, self.sizes["wrinkle"]).to(self.device, memory_format=self._conv_format())
        prob = torch.sigmoid(self.models["wrinkle"](x))[0, 0]
        mask = prob > 0.5
        coverage = float(mask.float().mean())
        # thresholds come verbatim from the checkpoint — validate before indexing WRINKLE_LEVELS,
        # or a malformed ckpt turns every /analyze into a 500
        thr = self.wrinkle_thresholds
        if not (isinstance(thr, (list, tuple)) and len(thr) == len(self.WRINKLE_LEVELS) - 1
                and all(isinstance(t, (int, float)) for t in thr)):
            warnings.warn(f"[wrinkle] bad severity_thresholds {thr!r}; using defaults")
            thr = self._DEFAULT_WRINKLE_THRESHOLDS
        sev = int(np.clip(np.digitize(coverage, thr), 0, len(self.WRINKLE_LEVELS) - 1))
        # NB: this field carries two different quantities on the same scale, so say which.
        # It is a mask statistic, NOT a calibrated class confidence — this is a segmenter.
        if mask.any():
            conf = round(float(prob[mask].mean()), 4)
            basis = "mean sigmoid probability over predicted wrinkle pixels"
        else:
            conf = 1.0 - round(float(prob.max()), 4)
            basis = "1 - max sigmoid probability (empty mask: no pixel exceeded 0.5)"
        # `conf` above can never fall below 0.5 by construction (it averages only pixels that
        # already passed 0.5), so `conf < 0.5` never fired. The honest uncertainty for a
        # severity BAND is how close the coverage sits to a band edge: see wrinkle_band_margin.
        margin = wrinkle_band_margin(coverage, thr)
        borderline = (margin["log_ratio"] is not None
                      and margin["log_ratio"] < WRINKLE_BORDERLINE_LOG)
        return {
            "severity_class": sev,
            "label": self.WRINKLE_LEVELS[sev],
            "coverage_percent": round(coverage * 100, 2),
            "confidence": conf,
            "confidence_basis": basis,
            "low_confidence": bool(borderline),
            "band_margin": margin,
            # the GT coverage quartiles this severity was bucketed against; schema.py turns a
            # raw coverage into a percentile of the training distribution using them
            "_thresholds": [float(t) for t in thr],
            "method": "segmentation (Dice 0.63 @1024px, FFHQ-Wrinkle manual masks)",
            # model-space binary mask; analyze() pops it into the face-map overlay
            "_mask": mask.cpu().numpy().astype(np.float32),
        }

    def _segment(self, img: np.ndarray) -> Dict:
        """Anatomical T-zone / facial-region segmentation.

        HONEST SCOPE: this model was trained on labels SYNTHESIZED by a geometric rule
        ("top 35% of the CelebAMask skin bbox + the nose = t_zone"). Its mIoU 0.932 measures
        how faithfully it reproduces that rule — it has never seen a sebum, shine or oiliness
        label, so nothing here is a measurement of oil.

        It therefore reports region GEOMETRY only. Two deliberate changes from the earlier
        version, both to stop it lying:
          * the old `oily_percentage` was t_zone + general_oily, i.e. every non-background
            pixel — which is just "how much of the frame is face", a function of how tightly
            the detector cropped. Measured live it sat in a 31-36% band for every face and
            flipped the verdict on ~2pp of framing. Replaced by a FACE-RELATIVE ratio.
          * the old `skin_type_from_segmentation` disagreed with the real DINOv2 skin-type
            classifier on 3 of 5 test faces. A second, unvalidated skin-type answer is worse
            than none — dropped. (That classifier is itself withheld since 2026-12-30: see
            config.SKIN_TYPE_ENABLED.)
        """
        x = _preprocess(img, self.sizes["oily_seg"]).to(self.device, memory_format=self._conv_format())
        mask = self.models["oily_seg"](x)[0].argmax(0).cpu().numpy()
        total = max(mask.size, 1)
        areas = {self.SEG_CLASSES[c]: round(float((mask == c).sum()) / total, 4) for c in range(3)}
        face = areas["t_zone"] + areas["general_oily"]
        return {
            # t_zone as a share of facial skin — invariant to how tightly the face was cropped
            "t_zone_percent_of_face": round(areas["t_zone"] / face * 100, 1) if face > 1e-6 else 0.0,
            "face_area_percent_of_crop": round(face * 100, 1),
            "class_areas": areas,
            "measures": "anatomical T-zone region (oil-prone by dermatological convention); "
                        "NOT a measurement of oil, sebum or shine",
            **({"for_skin_type_see": "skin_type"} if config.SKIN_TYPE_ENABLED else {}),
            # model-space class map (0 bg, 1 t_zone, 2 rest of face); popped by analyze()
            "_mask": mask,
        }
