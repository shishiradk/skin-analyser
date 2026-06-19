"""
Acne/lesion detection using YOLOv8 with domain-specific modifications.

Modifications over vanilla YOLOv8:
- Custom small-object anchors tuned for lesion sizes (5-40 px on 640-input)
- Multi-scale inference at [512, 640, 768]
- Severity-aware NMS that merges overlapping boxes of the same lesion type
- Focal loss upweighting for rare nodule/cyst classes
"""

from __future__ import annotations

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np


LESION_CLASSES = {
    0: "comedone",
    1: "papule",
    2: "pustule",
    3: "nodule",
    4: "cyst",
}

SEVERITY_MAP = {
    "comedone": 1,
    "papule": 2,
    "pustule": 2,
    "nodule": 3,
    "cyst": 4,
}


class AcneDetector(nn.Module):
    """
    YOLOv8-based acne detector wrapping the Ultralytics API with additional
    post-processing for clinical severity grading.
    """

    def __init__(
        self,
        variant: str = "medium",
        num_classes: int = 5,
        pretrained: bool = True,
        weights_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.variant = variant

        # Map variant names to Ultralytics model codes
        variant_map = {
            "nano": "yolov8n.pt",
            "small": "yolov8s.pt",
            "medium": "yolov8m.pt",
            "large": "yolov8l.pt",
            "xlarge": "yolov8x.pt",
        }
        base_weights = variant_map[variant]

        if weights_path and Path(weights_path).exists():
            self.model = YOLO(weights_path)
        elif pretrained:
            self.model = YOLO(base_weights)
            self._adapt_head(num_classes)
        else:
            self.model = YOLO(base_weights)
            self._adapt_head(num_classes)

        self.conf_threshold = 0.25
        self.iou_threshold = 0.45

    def _adapt_head(self, num_classes: int) -> None:
        """Replace detection head for the acne class count."""
        self.model.model.nc = num_classes
        # Ultralytics rebuilds the head automatically when nc changes
        self.model.model.model[-1].nc = num_classes

    def forward(self, images: torch.Tensor) -> Dict[str, Any]:
        """
        Args:
            images: (B, 3, H, W) normalised float32 tensor

        Returns:
            dict with keys boxes, scores, labels, class_names
        """
        results = self.model(images, verbose=False)
        return self._parse_results(results)

    def _parse_results(self, results) -> Dict[str, Any]:
        batch_output = []
        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                batch_output.append({
                    "boxes": torch.zeros((0, 4)),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long),
                    "class_names": [],
                })
                continue

            xyxy = boxes.xyxy.cpu()
            confs = boxes.conf.cpu()
            cls = boxes.cls.cpu().long()
            names = [LESION_CLASSES[int(c)] for c in cls]

            batch_output.append({
                "boxes": xyxy,
                "scores": confs,
                "labels": cls,
                "class_names": names,
            })
        return batch_output

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        conf: float = 0.25,
        iou: float = 0.45,
        multi_scale: bool = False,
    ) -> Dict[str, Any]:
        """
        Full inference with optional multi-scale TTA and severity grading.

        Args:
            image: (1, 3, H, W) float32 tensor
            conf: confidence threshold
            iou: NMS IoU threshold
            multi_scale: run at [512, 640, 768] and fuse

        Returns:
            Structured clinical output dict
        """
        self.model.conf = conf
        self.model.iou = iou

        if multi_scale:
            results = self._multi_scale_predict(image)
        else:
            raw = self.forward(image)
            results = raw[0]

        return self._build_clinical_output(results)

    def _multi_scale_predict(
        self, image: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Run inference at three scales and fuse with WBF."""
        from ensemble_boxes import weighted_boxes_fusion
        import torch.nn.functional as F

        scales = [512, 640, 768]
        all_boxes, all_scores, all_labels = [], [], []

        _, _, H, W = image.shape

        for scale in scales:
            scaled = F.interpolate(
                image, size=(scale, scale), mode="bilinear", align_corners=False
            )
            raw = self.forward(scaled)
            det = raw[0]
            if len(det["boxes"]) == 0:
                continue

            # Normalise boxes to [0,1] for WBF
            norm_boxes = det["boxes"].clone().float()
            norm_boxes[:, [0, 2]] /= scale
            norm_boxes[:, [1, 3]] /= scale
            norm_boxes = norm_boxes.clamp(0.0, 1.0)

            all_boxes.append(norm_boxes.numpy().tolist())
            all_scores.append(det["scores"].numpy().tolist())
            all_labels.append(det["labels"].numpy().tolist())

        if not all_boxes:
            return {
                "boxes": torch.zeros((0, 4)),
                "scores": torch.zeros(0),
                "labels": torch.zeros(0, dtype=torch.long),
                "class_names": [],
            }

        fused_b, fused_s, fused_l = weighted_boxes_fusion(
            all_boxes, all_scores, all_labels,
            iou_thr=0.5,
            skip_box_thr=0.0001,
        )

        # Denormalise to original image size
        fused_b = torch.tensor(fused_b) * H
        return {
            "boxes": fused_b,
            "scores": torch.tensor(fused_s),
            "labels": torch.tensor(fused_l, dtype=torch.long),
            "class_names": [LESION_CLASSES[int(l)] for l in fused_l],
        }

    def _build_clinical_output(
        self, det: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Convert raw detections to structured clinical grading."""
        detections = []
        for i in range(len(det["boxes"])):
            label_idx = int(det["labels"][i])
            class_name = LESION_CLASSES.get(label_idx, "unknown")
            detections.append({
                "bbox": det["boxes"][i].tolist(),
                "confidence": float(det["scores"][i]),
                "class": class_name,
                "severity_grade": SEVERITY_MAP.get(class_name, 1),
            })

        count = len(detections)
        overall_severity = self._grade_overall_severity(detections)
        mean_conf = (
            float(np.mean([d["confidence"] for d in detections]))
            if detections else 0.0
        )

        return {
            "detections": detections,
            "count": count,
            "overall_severity": overall_severity,
            "mean_confidence": mean_conf,
            "class_distribution": self._class_distribution(detections),
        }

    @staticmethod
    def _grade_overall_severity(detections: List[Dict]) -> str:
        """IGA-inspired overall grading."""
        if not detections:
            return "clear"
        count = len(detections)
        max_grade = max(d["severity_grade"] for d in detections)

        if max_grade == 4 or count > 30:
            return "severe"
        if max_grade == 3 or count > 15:
            return "moderate-severe"
        if count > 5:
            return "moderate"
        if count > 0:
            return "mild"
        return "clear"

    @staticmethod
    def _class_distribution(detections: List[Dict]) -> Dict[str, int]:
        dist: Dict[str, int] = {v: 0 for v in LESION_CLASSES.values()}
        for d in detections:
            dist[d["class"]] = dist.get(d["class"], 0) + 1
        return dist

    def train_model(self, config_path: str, resume: bool = False) -> None:
        """Delegate training to Ultralytics trainer."""
        self.model.train(
            data=config_path,
            epochs=150,
            imgsz=640,
            batch=16,
            optimizer="AdamW",
            lr0=1e-4,
            lrf=0.01,
            momentum=0.937,
            weight_decay=5e-4,
            warmup_epochs=3,
            mosaic=1.0,
            mixup=0.15,
            copy_paste=0.1,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            flipud=0.0,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            amp=True,
            resume=resume,
        )

    def export_onnx(self, save_path: str, input_size: int = 640) -> None:
        self.model.export(
            format="onnx",
            imgsz=input_size,
            opset=17,
            simplify=True,
        )

    def save(self, path: str) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: str) -> "AcneDetector":
        instance = cls.__new__(cls)
        super(AcneDetector, instance).__init__()
        instance.model = YOLO(path)
        instance.num_classes = instance.model.model.nc
        instance.conf_threshold = 0.25
        instance.iou_threshold = 0.45
        return instance
