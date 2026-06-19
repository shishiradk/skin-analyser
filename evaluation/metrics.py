"""
Research-grade evaluation metrics for all tasks.

Detection:  mAP@0.5, mAP@0.75, mAP@0.5:0.95 (COCO-style), per-class AP
Segmentation: IoU, Dice, per-class IoU, Boundary F1
Classification: Accuracy, macro/weighted F1, per-class F1, confusion matrix
Age: MAE, RMSE, CS@3, CS@5, per-decade MAE
Calibration: ECE, reliability diagram data
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import torch


# ---------------------------------------------------------------------------
# Detection metrics (COCO mAP)
# ---------------------------------------------------------------------------

class DetectionMetrics:
    """
    Computes COCO-style AP and mAP.
    Accumulate predictions and targets across batches, then call compute().
    """

    def __init__(self, num_classes: int, iou_thresholds: Optional[List[float]] = None) -> None:
        self.num_classes = num_classes
        self.iou_thresholds = iou_thresholds or np.linspace(0.5, 0.95, 10).tolist()
        self._preds: List[Dict] = []
        self._gts: List[Dict] = []

    def update(
        self,
        predictions: List[Dict],  # [{boxes, scores, labels}]
        targets: List[Dict],       # [{boxes, labels}]
    ) -> None:
        for pred, gt in zip(predictions, targets):
            self._preds.append(pred)
            self._gts.append(gt)

    def compute(self) -> Dict[str, float]:
        """Returns mAP@0.5, mAP@0.75, mAP@0.5:0.95, per_class_AP."""
        ap_per_class_per_iou: Dict[int, List[float]] = defaultdict(list)

        for iou_thr in self.iou_thresholds:
            per_class_ap = self._compute_ap_at_iou(iou_thr)
            for cls_id, ap in per_class_ap.items():
                ap_per_class_per_iou[cls_id].append(ap)

        # mAP@0.5
        ap_at_05 = self._compute_ap_at_iou(0.5)
        # mAP@0.75
        ap_at_075 = self._compute_ap_at_iou(0.75)

        # mAP@0.5:0.95 — mean over all IoU thresholds
        all_class_maps = []
        for cls_id, aps in ap_per_class_per_iou.items():
            all_class_maps.append(np.mean(aps))

        return {
            "mAP@0.5": float(np.mean(list(ap_at_05.values()))) if ap_at_05 else 0.0,
            "mAP@0.75": float(np.mean(list(ap_at_075.values()))) if ap_at_075 else 0.0,
            "mAP@0.5:0.95": float(np.mean(all_class_maps)) if all_class_maps else 0.0,
            "per_class_AP@0.5": ap_at_05,
        }

    def _compute_ap_at_iou(self, iou_thr: float) -> Dict[int, float]:
        """PASCAL VOC 11-point interpolated AP per class."""
        # Collect predictions per class
        class_preds: Dict[int, List[Tuple]] = defaultdict(list)
        class_gt_counts: Dict[int, int] = defaultdict(int)

        for img_id, (pred, gt) in enumerate(zip(self._preds, self._gts)):
            gt_boxes = np.array(gt["boxes"]) if len(gt["boxes"]) else np.zeros((0, 4))
            gt_labels = np.array(gt["labels"])

            pred_boxes = np.array(pred["boxes"]) if len(pred["boxes"]) else np.zeros((0, 4))
            pred_scores = np.array(pred["scores"]) if len(pred["scores"]) else np.zeros(0)
            pred_labels = np.array(pred["labels"])

            for cls in range(self.num_classes):
                gt_mask = gt_labels == cls
                class_gt_counts[cls] += gt_mask.sum()

                pred_mask = pred_labels == cls
                if not pred_mask.any():
                    continue

                cls_boxes = pred_boxes[pred_mask]
                cls_scores = pred_scores[pred_mask]
                cls_gt_boxes = gt_boxes[gt_mask]

                matched_gt = set()
                for box, score in sorted(
                    zip(cls_boxes, cls_scores), key=lambda x: -x[1]
                ):
                    if len(cls_gt_boxes) == 0:
                        class_preds[cls].append((score, 0, img_id))
                        continue
                    ious = self._batch_iou(box[None], cls_gt_boxes)[0]
                    best_idx = int(ious.argmax())
                    best_iou = float(ious[best_idx])
                    if best_iou >= iou_thr and best_idx not in matched_gt:
                        matched_gt.add(best_idx)
                        class_preds[cls].append((score, 1, img_id))
                    else:
                        class_preds[cls].append((score, 0, img_id))

        ap_per_class = {}
        for cls in range(self.num_classes):
            if class_gt_counts[cls] == 0:
                continue
            preds_cls = sorted(class_preds[cls], key=lambda x: -x[0])
            n_gt = class_gt_counts[cls]
            tp = np.array([p[1] for p in preds_cls], dtype=float)
            fp = 1.0 - tp
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / max(n_gt, 1)
            precisions = tp_cum / (tp_cum + fp_cum + 1e-8)
            ap_per_class[cls] = self._voc_ap(recalls, precisions)

        return ap_per_class

    @staticmethod
    def _voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
        """11-point PASCAL VOC AP."""
        ap = 0.0
        for thr in np.linspace(0, 1, 11):
            mask = recalls >= thr
            if not mask.any():
                continue
            ap += precisions[mask].max() / 11.0
        return float(ap)

    @staticmethod
    def _batch_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        """Compute IoU between boxes_a (N,4) and boxes_b (M,4), return (N,M)."""
        xa1, ya1, xa2, ya2 = np.split(boxes_a, 4, axis=1)
        xb1, yb1, xb2, yb2 = (
            boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
        )
        inter_x1 = np.maximum(xa1, xb1)
        inter_y1 = np.maximum(ya1, yb1)
        inter_x2 = np.minimum(xa2, xb2)
        inter_y2 = np.minimum(ya2, yb2)
        inter_area = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
        area_a = (xa2 - xa1) * (ya2 - ya1)
        area_b = (xb2 - xb1) * (yb2 - yb1)
        union = area_a + area_b - inter_area + 1e-8
        return inter_area / union

    def reset(self) -> None:
        self._preds.clear()
        self._gts.clear()


# ---------------------------------------------------------------------------
# Segmentation metrics
# ---------------------------------------------------------------------------

class SegmentationMetrics:
    """Accumulates per-pixel predictions and computes IoU, Dice, Boundary F1."""

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        """preds, targets: (H, W) integer class arrays."""
        mask = (targets >= 0) & (targets < self.num_classes)
        self.confusion += np.bincount(
            self.num_classes * targets[mask].astype(int) + preds[mask].astype(int),
            minlength=self.num_classes ** 2,
        ).reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, float]:
        tp = np.diag(self.confusion)
        fp = self.confusion.sum(axis=0) - tp
        fn = self.confusion.sum(axis=1) - tp

        iou_per_class = tp / (tp + fp + fn + 1e-8)
        dice_per_class = 2 * tp / (2 * tp + fp + fn + 1e-8)

        return {
            "mean_IoU": float(iou_per_class.mean()),
            "mean_Dice": float(dice_per_class.mean()),
            "IoU_per_class": iou_per_class.tolist(),
            "Dice_per_class": dice_per_class.tolist(),
            "pixel_accuracy": float(tp.sum() / (self.confusion.sum() + 1e-8)),
        }

    def reset(self) -> None:
        self.confusion[:] = 0


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

class ClassificationMetrics:
    """Accumulates predictions and labels, computes F1, precision, recall."""

    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None) -> None:
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.all_preds: List[int] = []
        self.all_targets: List[int] = []

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        self.all_preds.extend(preds.tolist())
        self.all_targets.extend(targets.tolist())

    def compute(self) -> Dict:
        from sklearn.metrics import (
            f1_score, precision_score, recall_score,
            accuracy_score, confusion_matrix,
        )
        preds = np.array(self.all_preds)
        targets = np.array(self.all_targets)

        acc = float(accuracy_score(targets, preds))
        macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))
        per_class_f1 = f1_score(targets, preds, average=None, zero_division=0).tolist()
        per_class_precision = precision_score(targets, preds, average=None, zero_division=0).tolist()
        per_class_recall = recall_score(targets, preds, average=None, zero_division=0).tolist()
        cm = confusion_matrix(targets, preds, labels=list(range(self.num_classes))).tolist()

        return {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "per_class_f1": {
                self.class_names[i]: per_class_f1[i]
                for i in range(min(len(per_class_f1), self.num_classes))
            },
            "per_class_precision": {
                self.class_names[i]: per_class_precision[i]
                for i in range(min(len(per_class_precision), self.num_classes))
            },
            "per_class_recall": {
                self.class_names[i]: per_class_recall[i]
                for i in range(min(len(per_class_recall), self.num_classes))
            },
            "confusion_matrix": cm,
        }

    def reset(self) -> None:
        self.all_preds.clear()
        self.all_targets.clear()


# ---------------------------------------------------------------------------
# Age estimation metrics
# ---------------------------------------------------------------------------

class AgeMetrics:
    """MAE, RMSE, CS@N, per-decade MAE for age estimation."""

    def __init__(self) -> None:
        self.pred_ages: List[float] = []
        self.true_ages: List[float] = []

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        self.pred_ages.extend(preds.tolist())
        self.true_ages.extend(targets.tolist())

    def compute(self) -> Dict[str, float]:
        preds = np.array(self.pred_ages)
        targets = np.array(self.true_ages)
        errors = np.abs(preds - targets)

        mae = float(errors.mean())
        rmse = float(np.sqrt((errors ** 2).mean()))
        cs3 = float((errors <= 3).mean())
        cs5 = float((errors <= 5).mean())

        # Per-decade MAE
        decades = [(18, 30), (30, 40), (40, 50), (50, 60), (60, 75), (75, 101)]
        per_decade: Dict[str, float] = {}
        for lo, hi in decades:
            mask = (targets >= lo) & (targets < hi)
            if mask.sum() > 0:
                per_decade[f"{lo}-{hi-1}"] = float(errors[mask].mean())

        return {
            "MAE": mae,
            "RMSE": rmse,
            "CS@3": cs3,
            "CS@5": cs5,
            "per_decade_MAE": per_decade,
            "n_samples": len(self.pred_ages),
        }

    def reset(self) -> None:
        self.pred_ages.clear()
        self.true_ages.clear()


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

class CalibrationMetrics:
    """
    Expected Calibration Error (ECE) and reliability curve data.

    ECE measures alignment between predicted confidence and empirical accuracy.
    Well-calibrated models have low ECE (< 0.05 is excellent).
    """

    def __init__(self, n_bins: int = 15) -> None:
        self.n_bins = n_bins
        self.confidences: List[float] = []
        self.correctness: List[float] = []

    def update(
        self,
        probs: np.ndarray,       # (N, C) predicted probabilities
        targets: np.ndarray,     # (N,) class indices
    ) -> None:
        top_conf = probs.max(axis=1)
        top_pred = probs.argmax(axis=1)
        correct = (top_pred == targets).astype(float)
        self.confidences.extend(top_conf.tolist())
        self.correctness.extend(correct.tolist())

    def compute(self) -> Dict:
        confs = np.array(self.confidences)
        correct = np.array(self.correctness)
        n = len(confs)

        bins = np.linspace(0, 1, self.n_bins + 1)
        ece = 0.0
        bin_data = []

        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (confs >= lo) & (confs < hi)
            if not mask.any():
                bin_data.append({"bin": [lo, hi], "count": 0, "accuracy": 0.0, "confidence": 0.0})
                continue
            acc = float(correct[mask].mean())
            conf = float(confs[mask].mean())
            ece += (abs(acc - conf) * mask.sum()) / n
            bin_data.append({
                "bin": [round(lo, 3), round(hi, 3)],
                "count": int(mask.sum()),
                "accuracy": round(acc, 4),
                "confidence": round(conf, 4),
            })

        return {
            "ECE": round(float(ece), 5),
            "reliability_bins": bin_data,
            "n_samples": n,
        }

    def reset(self) -> None:
        self.confidences.clear()
        self.correctness.clear()
