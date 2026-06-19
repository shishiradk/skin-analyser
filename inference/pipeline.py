"""
Full end-to-end skin analysis inference pipeline.

Orchestrates all models:
    1. Face detection + alignment (MTCNN / dlib)
    2. Parallel inference:
        - Acne detection   (YOLOv8)
        - Oily segmentation (U-Net++)
        - Skin classification (ViT-B/16)
        - Age estimation   (DEX)
        - Wrinkle detection (HED + ResNet34)
    3. Post-processing + ethical safeguards
    4. Structured JSON output

GPU memory layout: models share the same device; inference is sequential
within a single image (GPU memory-efficient) and batched for throughput.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from models import (
    AcneDetector,
    OilyRegionSegmenter,
    SkinTypeClassifier,
    DEXAgeEstimator,
    WrinkleDetector,
)
from utils.face_detection import FaceDetector
from utils.alignment import FaceAligner
from inference.postprocess import PostProcessor


IMAGENET_NORM = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

DETECTION_SIZE = 640
SEGMENTATION_SIZE = 512
CLASSIFICATION_SIZE = 224


def _to_tensor(image_rgb: np.ndarray, size: int) -> torch.Tensor:
    """Resize, normalise, add batch dim."""
    resized = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0
    tensor = IMAGENET_NORM(tensor)
    return tensor.unsqueeze(0)


class SkinAnalysisPipeline:
    """
    End-to-end skin analysis pipeline.

    Usage:
        pipeline = SkinAnalysisPipeline.from_checkpoint_dir("checkpoints/")
        result = pipeline.analyze("face.jpg")
        print(json.dumps(result, indent=2))
    """

    def __init__(
        self,
        acne_detector: AcneDetector,
        segmenter: OilyRegionSegmenter,
        classifier: SkinTypeClassifier,
        age_estimator: DEXAgeEstimator,
        wrinkle_detector: WrinkleDetector,
        face_detector: Optional[FaceDetector] = None,
        face_aligner: Optional[FaceAligner] = None,
        device: str = "cuda",
        conf_threshold: float = 0.3,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        def _to_device(m):
            m.to(self.device).eval()
            return m

        self.acne_detector = _to_device(acne_detector)
        self.segmenter = _to_device(segmenter)
        self.classifier = _to_device(classifier)
        self.age_estimator = _to_device(age_estimator)
        self.wrinkle_detector = _to_device(wrinkle_detector)

        self.face_detector = face_detector or FaceDetector()
        self.face_aligner = face_aligner or FaceAligner()
        self.postprocessor = PostProcessor(conf_threshold=conf_threshold)
        self.conf_threshold = conf_threshold

    @classmethod
    def from_checkpoint_dir(
        cls,
        checkpoint_dir: str,
        device: str = "cuda",
        **kwargs,
    ) -> "SkinAnalysisPipeline":
        """Load all models from a checkpoint directory."""
        ckpt_dir = Path(checkpoint_dir)

        def _load(model_cls, filename, **model_kwargs):
            path = ckpt_dir / filename
            if path.exists():
                return model_cls.load(str(path), **model_kwargs)
            warnings.warn(f"Checkpoint not found: {path}. Using untrained model.")
            return model_cls(**model_kwargs)

        return cls(
            acne_detector=_load(AcneDetector, "acne_detector.pth"),
            segmenter=_load(OilyRegionSegmenter, "segmentation.pth"),
            classifier=_load(SkinTypeClassifier, "skin_classifier.pth"),
            age_estimator=_load(DEXAgeEstimator, "age_estimator.pth"),
            wrinkle_detector=_load(WrinkleDetector, "wrinkle_detector.pth"),
            device=device,
            **kwargs,
        )

    @torch.no_grad()
    def analyze(
        self,
        image_input,               # path str, np.ndarray, or torch.Tensor
        metadata: Optional[Dict] = None,
        tta: bool = False,
        return_raw: bool = False,
    ) -> Dict[str, Any]:
        """
        Full pipeline inference.

        Args:
            image_input: image path, BGR np.ndarray, or (1,3,H,W) tensor
            metadata:    optional dict with {'fitzpatrick': int, 'age': int}
            tta:         enable test-time augmentation on segmentation
            return_raw:  include raw model outputs in result

        Returns:
            Structured analysis dict with confidence scores and disclaimers.
        """
        t_start = time.time()
        metadata = metadata or {}

        # 1. Load & preprocess
        image_rgb = self._load_image(image_input)
        aligned_face = self._detect_and_align(image_rgb)

        if aligned_face is None:
            return {
                "error": "No face detected in image",
                "status": "failed",
                "processing_time_ms": (time.time() - t_start) * 1000,
            }

        # 2. Prepare tensors for each model
        det_tensor = _to_tensor(aligned_face, DETECTION_SIZE).to(self.device)
        seg_tensor = _to_tensor(aligned_face, SEGMENTATION_SIZE).to(self.device)
        cls_tensor = _to_tensor(aligned_face, CLASSIFICATION_SIZE).to(self.device)

        # 3. Run all models
        acne_result = self.acne_detector.predict(
            det_tensor, conf=self.conf_threshold, multi_scale=tta
        )

        seg_result = self.segmenter.predict(seg_tensor, tta=tta)

        classifier_result = self.classifier.predict(cls_tensor)

        age_result = self.age_estimator.predict(cls_tensor)

        wrinkle_result = self.wrinkle_detector.predict(det_tensor)

        # 4. Post-process + ethical safeguards
        hydration_proxy = self._hydration_proxy(aligned_face)

        result = {
            "status": "success",
            "acne": acne_result,
            "oily_regions": {
                "oily_percentage": seg_result["oily_percentage"],
                "skin_type_from_segmentation": seg_result["skin_type_estimate"],
                "class_areas": seg_result["class_areas"],
            },
            "skin_type": classifier_result["skin_type"],
            "dark_circles_proxy": classifier_result["dark_circles_proxy"],
            "wrinkle_presence_proxy": classifier_result["wrinkle_presence_proxy"],
            "wrinkles_detailed": wrinkle_result,
            "age_estimation": age_result,
            "hydration_proxy": hydration_proxy,
            "dullness_proxy": classifier_result["dullness_proxy"],
            "processing_time_ms": round((time.time() - t_start) * 1000, 1),
            "model_versions": self._get_versions(),
        }

        # Ethical safeguards
        result = self.postprocessor.apply_safeguards(result, metadata)

        if return_raw:
            result["_raw"] = {
                "seg_mask": seg_result["mask"].tolist(),
                "age_probs": age_result["probabilities"],
            }

        return result

    def batch_analyze(
        self,
        image_paths: List[str],
        batch_size: int = 8,
        **kwargs,
    ) -> List[Dict]:
        """Analyze multiple images with progress reporting."""
        from tqdm import tqdm
        results = []
        for path in tqdm(image_paths, desc="Batch inference"):
            try:
                results.append(self.analyze(path, **kwargs))
            except Exception as e:
                results.append({
                    "status": "error",
                    "error": str(e),
                    "image_path": path,
                })
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_image(self, image_input) -> np.ndarray:
        if isinstance(image_input, str) or isinstance(image_input, Path):
            img = cv2.imread(str(image_input))
            if img is None:
                raise FileNotFoundError(f"Cannot read image: {image_input}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, np.ndarray):
            if image_input.shape[-1] == 3:
                return image_input
            return cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, torch.Tensor):
            arr = image_input.squeeze(0).permute(1, 2, 0).cpu().numpy()
            return (arr * 255).clip(0, 255).astype(np.uint8)
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    def _detect_and_align(self, image_rgb: np.ndarray) -> Optional[np.ndarray]:
        try:
            bbox, landmarks = self.face_detector.detect(image_rgb)
            if bbox is None:
                return None
            aligned = self.face_aligner.align(image_rgb, landmarks)
            return aligned
        except Exception:
            # Fallback: return full image if face detection fails
            return image_rgb

    def _hydration_proxy(self, image_rgb: np.ndarray) -> Dict:
        """
        Texture-based hydration proxy using Local Binary Patterns.
        WARNING: this is NOT a measurement of actual skin hydration.
        """
        try:
            from skimage.feature import local_binary_pattern
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(float)
            lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
            texture_var = float(np.var(lbp))
            proxy_score = float(1.0 / (1.0 + texture_var / 200.0))
            level = (
                "well_hydrated" if proxy_score > 0.7
                else "moderately_hydrated" if proxy_score > 0.4
                else "possibly_dehydrated"
            )
        except Exception:
            proxy_score = 0.0
            level = "unknown"

        return {
            "proxy_score": round(proxy_score, 4),
            "classification": level,
            "confidence_level": "very_low",
            "warning": (
                "This score is a texture-based proxy ONLY. "
                "True skin hydration requires capacitance or impedance sensors. "
                "Do NOT use for clinical or medical decisions."
            ),
        }

    @staticmethod
    def _get_versions() -> Dict[str, str]:
        return {
            "acne_detector": "yolov8-medium-acne-v1",
            "segmenter": "unetplusplus-efficientnet-b4-v1",
            "classifier": "vit-b16-imagenet21k-v1",
            "age_estimator": "dex-efficientnet-b3-v1",
            "wrinkle_detector": "hed-resnet34-v1",
        }

    def save_result(self, result: Dict, path: str) -> None:
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=str)
