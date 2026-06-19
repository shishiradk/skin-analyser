"""
Full pipeline evaluator: runs all models on a test set and computes all metrics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import (
    DetectionMetrics,
    SegmentationMetrics,
    ClassificationMetrics,
    AgeMetrics,
    CalibrationMetrics,
)


class Evaluator:
    """
    Runs inference on a test dataset and aggregates all metrics.
    Can evaluate individual models or the full pipeline.
    """

    def __init__(
        self,
        device: str = "cuda",
        save_dir: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_detection(
        self,
        model: torch.nn.Module,
        data_loader: DataLoader,
        num_classes: int = 5,
        conf_threshold: float = 0.25,
    ) -> Dict[str, Any]:
        """Evaluate acne detection model."""
        model.eval().to(self.device)
        metrics = DetectionMetrics(num_classes=num_classes)

        t0 = time.time()
        with torch.no_grad():
            for images, targets in tqdm(data_loader, desc="Detection eval"):
                images = images.to(self.device)
                preds = model(images)

                for pred, target in zip(preds, targets):
                    metrics.update(
                        [{"boxes": pred["boxes"].cpu().numpy(),
                          "scores": pred["scores"].cpu().numpy(),
                          "labels": pred["labels"].cpu().numpy()}],
                        [{"boxes": target["boxes"].numpy(),
                          "labels": target["labels"].numpy()}],
                    )

        results = metrics.compute()
        results["inference_time_s"] = time.time() - t0
        results["num_images"] = len(data_loader.dataset)

        if self.save_dir:
            self._save_results(results, "detection_metrics.json")

        return results

    def evaluate_segmentation(
        self,
        model: torch.nn.Module,
        data_loader: DataLoader,
        num_classes: int = 3,
    ) -> Dict[str, Any]:
        """Evaluate oily-region segmentation model."""
        model.eval().to(self.device)
        metrics = SegmentationMetrics(num_classes=num_classes)

        with torch.no_grad():
            for images, masks in tqdm(data_loader, desc="Segmentation eval"):
                images = images.to(self.device)
                seg_logits, _ = model(images)
                preds = seg_logits.argmax(dim=1).cpu().numpy()
                gt = masks.numpy()
                for p, g in zip(preds, gt):
                    metrics.update(p, g)

        results = metrics.compute()
        if self.save_dir:
            self._save_results(results, "segmentation_metrics.json")
        return results

    def evaluate_classification(
        self,
        model: torch.nn.Module,
        data_loader: DataLoader,
        num_classes: int = 4,
        class_names: Optional[list] = None,
    ) -> Dict[str, Any]:
        """Evaluate skin-type classifier with calibration."""
        model.eval().to(self.device)
        cls_metrics = ClassificationMetrics(num_classes, class_names)
        cal_metrics = CalibrationMetrics()

        with torch.no_grad():
            for images, labels in tqdm(data_loader, desc="Classification eval"):
                images = images.to(self.device)
                outputs = model(images)
                logits = outputs["skin_type_logits"]
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                preds = probs.argmax(axis=1)
                targets = labels.numpy()
                cls_metrics.update(preds, targets)
                cal_metrics.update(probs, targets)

        results = {**cls_metrics.compute(), "calibration": cal_metrics.compute()}
        if self.save_dir:
            self._save_results(results, "classification_metrics.json")
        return results

    def evaluate_age(
        self,
        model: torch.nn.Module,
        data_loader: DataLoader,
    ) -> Dict[str, Any]:
        """Evaluate DEX age estimator."""
        model.eval().to(self.device)
        metrics = AgeMetrics()
        age_range = torch.arange(101).float().to(self.device)

        with torch.no_grad():
            for images, ages in tqdm(data_loader, desc="Age eval"):
                images = images.to(self.device)
                probs = model(images)
                pred_ages = (probs * age_range).sum(dim=-1).cpu().numpy()
                metrics.update(pred_ages, ages.numpy())

        results = metrics.compute()
        if self.save_dir:
            self._save_results(results, "age_metrics.json")
        return results

    def full_report(self, results: Dict[str, Dict]) -> str:
        """Format a human-readable evaluation report."""
        lines = ["=" * 60, "SKIN ANALYSIS SYSTEM — EVALUATION REPORT", "=" * 60]

        if "detection" in results:
            d = results["detection"]
            lines += [
                "\n[Acne Detection]",
                f"  mAP@0.5:      {d.get('mAP@0.5', 0):.4f}",
                f"  mAP@0.75:     {d.get('mAP@0.75', 0):.4f}",
                f"  mAP@0.5:0.95: {d.get('mAP@0.5:0.95', 0):.4f}",
            ]

        if "segmentation" in results:
            s = results["segmentation"]
            lines += [
                "\n[Oily Region Segmentation]",
                f"  mean IoU:    {s.get('mean_IoU', 0):.4f}",
                f"  mean Dice:   {s.get('mean_Dice', 0):.4f}",
                f"  Pixel Acc:   {s.get('pixel_accuracy', 0):.4f}",
            ]

        if "classification" in results:
            c = results["classification"]
            lines += [
                "\n[Skin Type Classification]",
                f"  Accuracy:    {c.get('accuracy', 0):.4f}",
                f"  Macro F1:    {c.get('macro_f1', 0):.4f}",
                f"  Weighted F1: {c.get('weighted_f1', 0):.4f}",
                f"  ECE:         {c.get('calibration', {}).get('ECE', 0):.5f}",
            ]

        if "age" in results:
            a = results["age"]
            lines += [
                "\n[Age Estimation]",
                f"  MAE:   {a.get('MAE', 0):.2f} years",
                f"  RMSE:  {a.get('RMSE', 0):.2f} years",
                f"  CS@5:  {a.get('CS@5', 0):.4f}",
                f"  CS@3:  {a.get('CS@3', 0):.4f}",
            ]

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)

    def _save_results(self, results: Dict, filename: str) -> None:
        path = self.save_dir / filename
        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Saved: {path}")
