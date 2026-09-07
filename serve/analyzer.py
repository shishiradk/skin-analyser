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

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:                      # package import (uvicorn serve.api:app)
    from . import quality
except ImportError:       # flat/script import
    import quality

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
            "facebookresearch/dinov2", "dinov2_vitb14", pretrained=False, verbose=False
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


def _preprocess(img_rgb: np.ndarray, size: int) -> torch.Tensor:
    """RGB uint8 HxWx3 -> (1,3,size,size) ImageNet-normalised float tensor."""
    x = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)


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
        "age": (["age_volo_mivolo_final.pt", "age_volo_mivolo_last.pt",
                 "age_vitb16_final.pt", "age_vitb16_last.pt"], 224),
        "wrinkle": (["wrinkle_seg_1024_final.pt", "wrinkle_seg_unetpp_final.pt",
                     "wrinkle_seg_unetpp_last.pt", "wrinkle_seg_best.pt"], 512),
    }
    # fallback if a checkpoint predates the thresholds (GT coverage quartiles from nb-06)
    _DEFAULT_WRINKLE_THRESHOLDS = [0.0032, 0.0054, 0.0082]

    def __init__(self, checkpoint_dir: str = "checkpoints", device: Optional[str] = None):
        self.dir = Path(checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.models: Dict[str, nn.Module] = {}
        self.sizes: Dict[str, int] = {}
        self.loaded: List[str] = []
        self.missing: List[str] = []
        self.wrinkle_thresholds: List[float] = list(self._DEFAULT_WRINKLE_THRESHOLDS)
        self.age_mae_years: float = 4.23   # overwritten per the age ckpt actually loaded
        self.face_init_error: Optional[str] = None
        self.last_face_status: str = "not_run"
        self._face_backend: Optional[str] = None
        self._face_detector = self._build_face_detector()
        self._load_all()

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
        if key == "age":
            # arch is determined by which checkpoint was found
            if path is not None and "vitb16" in path.name.lower():
                return AgeModel("vit_base_patch16_224.augreg_in21k", embed_dim=768)
            return AgeModel("volo_d1_224", embed_dim=384)
        if key == "wrinkle":
            return _build_wrinkle_segmenter()
        raise KeyError(key)

    def _load_all(self):
        for key, (names, size) in self._SPEC.items():
            path = self._find(names)
            if path is None:
                self.missing.append(key)
                continue
            try:
                model = self._build(key, path)
                ckpt = torch.load(str(path), map_location="cpu")
                if key == "wrinkle" and isinstance(ckpt, dict):
                    self.wrinkle_thresholds = list(
                        ckpt.get("severity_thresholds", self._DEFAULT_WRINKLE_THRESHOLDS))
                # the 1024-native retrain must also be served at 1024 (train/serve match)
                if key == "wrinkle" and "1024" in path.name:
                    size = 1024
                # report the MAE belonging to the checkpoint that actually loaded
                if key == "age":
                    self.age_mae_years = 4.40 if "vitb16" in path.name.lower() else 4.23
                sd = _state_dict(ckpt)
                model.load_state_dict(sd, strict=True)
                model.to(self.device).eval()
                self.models[key] = model
                self.sizes[key] = size
                self.loaded.append(key)
            except Exception as e:  # one bad/missing model must not kill the rest
                warnings.warn(f"[{key}] failed to load {path.name}: {e}")
                self.missing.append(key)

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

    def _detect_and_crop_face(self, image_rgb: np.ndarray):
        """Return (face_crop, found, box) for the largest detected face, expanded to include
        forehead + chin like the aligned training data; else (image, False, None).

        `box` is the RAW detector box (x, y, w, h) in ORIGINAL-image pixels — NOT the expanded
        crop. It is returned rather than stashed on self because FastAPI runs the sync analyze()
        in a threadpool, so an instance attribute would leak across concurrent requests.
        """
        if self._face_detector is None:
            self.last_face_status = "no_detector"
            return image_rgb, False, None
        h, w = image_rgb.shape[:2]
        box = None  # (bx, by, bw, bh) in pixels
        try:
            if self._face_backend == "yunet":
                bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                scale = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
                small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
                self._face_detector.setInputSize((small.shape[1], small.shape[0]))
                _, faces = self._face_detector.detect(small)
                if faces is not None and len(faces):
                    f = max(faces, key=lambda r: r[2] * r[3])
                    box = (f[0] / scale, f[1] / scale, f[2] / scale, f[3] / scale)
            else:  # haar
                gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
                faces = self._face_detector.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
                if len(faces):
                    fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                    box = (float(fx), float(fy), float(fw), float(fh))
        except Exception as e:
            self.last_face_status = f"process_error: {type(e).__name__}: {e}"
            return image_rgb, False, None
        if box is None:
            self.last_face_status = "no_detection"
            return image_rgb, False, None
        bx, by, bw, bh = box
        # expand: extra on top (forehead), a bit on sides and chin
        x1 = int(max(0, bx - 0.25 * bw)); x2 = int(min(w, bx + 1.25 * bw))
        y1 = int(max(0, by - 0.45 * bh)); y2 = int(min(h, by + 1.20 * bh))
        if x2 - x1 < 24 or y2 - y1 < 24:
            self.last_face_status = "box_too_small"
            return image_rgb, False, None
        self.last_face_status = f"ok:{self._face_backend}"
        return image_rgb[y1:y2, x1:x2], True, (float(bx), float(by), float(bw), float(bh))

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def analyze(self, image_rgb: np.ndarray) -> Dict:
        if image_rgb.dtype != np.uint8:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
        # Crop to the detected face so each model sees an aligned face like its training
        # data; fall back to the whole image when no face is found.
        face_img, face_found, face_box = self._detect_and_crop_face(image_rgb)
        out: Dict = {"status": "success", "face_detected": face_found,
                     # assessed on the ORIGINAL upload (the geometric checks need original
                     # pixels), using the box this same detection produced — so the quality
                     # gate and the models can never disagree about which face was analysed.
                     "image_quality": quality.assess(image_rgb, face_box, face_found),
                     "_loaded": list(self.loaded), "_missing": list(self.missing)}

        if "skin_type" in self.models:
            out["skin_type"] = self._classify("skin_type", face_img, self.SKIN_TYPES)
        if "acne_severity" in self.models:
            r = self._classify("acne_severity", face_img, self.ACNE_GRADES)
            r["grade"] = r.pop("class_index")
            out["acne"] = r
        if "wrinkle" in self.models:
            out["wrinkle"] = self._wrinkle_from_seg(face_img)
        if "age" in self.models:
            out["age"] = self._estimate_age(face_img)
        if "oily_seg" in self.models:
            out["oily_regions"] = self._segment(face_img)
        return out

    def _classify(self, key: str, img: np.ndarray, labels: List[str]) -> Dict:
        x = _preprocess(img, self.sizes[key]).to(self.device)
        probs = F.softmax(self.models[key](x), dim=1)[0].cpu()
        idx = int(probs.argmax())
        conf = round(float(probs[idx]), 4)
        return {
            "class_index": idx,
            "label": labels[idx],
            "confidence": conf,
            "low_confidence": conf < 0.5,
            "probabilities": {labels[i]: round(float(probs[i]), 4) for i in range(len(labels))},
        }

    def _estimate_age(self, img: np.ndarray) -> Dict:
        x = _preprocess(img, self.sizes["age"]).to(self.device)
        logits = self.models["age"](x)
        probs = F.softmax(logits, dim=1)[0].cpu()
        bins = torch.arange(probs.shape[0], dtype=torch.float32)
        return {"predicted_age": round(float((probs * bins).sum()), 1),
                # report the MAE of whichever checkpoint actually loaded, not a constant
                "mae_years": self.age_mae_years}

    def _wrinkle_from_seg(self, img: np.ndarray) -> Dict:
        """Binary wrinkle mask -> pixel coverage -> severity via the checkpoint's
        GT-quartile thresholds. confidence = mean sigmoid prob over predicted pixels."""
        x = _preprocess(img, self.sizes["wrinkle"]).to(self.device)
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
        return {
            "severity_class": sev,
            "label": self.WRINKLE_LEVELS[sev],
            "coverage_percent": round(coverage * 100, 2),
            "confidence": conf,
            "confidence_basis": basis,
            "low_confidence": conf < 0.5,
            # the GT coverage quartiles this severity was bucketed against; schema.py turns a
            # raw coverage into a percentile of the training distribution using them
            "_thresholds": [float(t) for t in thr],
            "method": "segmentation (Dice 0.63 @1024px, FFHQ-Wrinkle manual masks)",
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
            classifier (90.95% val acc, trained on actual oily/dry/normal labels) on 3 of 5
            test faces. A second, unvalidated skin-type answer is worse than none — dropped.
            Consumers should read the `skin_type` field instead.
        """
        x = _preprocess(img, self.sizes["oily_seg"]).to(self.device)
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
            "for_skin_type_see": "skin_type",
        }
