"""
Error analysis tools: find hard negatives, per-Fitzpatrick breakdown,
confusion visualisation, and bias detection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns


class ErrorAnalyzer:
    """
    Post-evaluation error analysis for all tasks.
    Helps identify:
        - Failure modes (which classes/lesion types are hardest)
        - Skin-tone bias (Fitzpatrick I-VI performance gap)
        - Age group bias
        - Calibration failures
    """

    def __init__(self, save_dir: str = "results/error_analysis") -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Confusion matrix visualisation
    # ------------------------------------------------------------------

    def plot_confusion_matrix(
        self,
        cm: List[List[int]],
        class_names: List[str],
        title: str = "Confusion Matrix",
        normalize: bool = True,
    ) -> str:
        cm_arr = np.array(cm)
        if normalize:
            cm_arr = cm_arr.astype(float) / (cm_arr.sum(axis=1, keepdims=True) + 1e-8)
            fmt = ".2f"
        else:
            fmt = "d"

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm_arr, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=class_names, yticklabels=class_names, ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        plt.tight_layout()

        path = self.save_dir / f"{title.lower().replace(' ', '_')}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------
    # Reliability (calibration) diagram
    # ------------------------------------------------------------------

    def plot_reliability_diagram(
        self,
        bin_data: List[Dict],
        title: str = "Reliability Diagram",
    ) -> str:
        confidences = [b["confidence"] for b in bin_data if b["count"] > 0]
        accuracies = [b["accuracy"] for b in bin_data if b["count"] > 0]
        counts = [b["count"] for b in bin_data if b["count"] > 0]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

        bar_width = 1.0 / max(len(bin_data), 1)
        bar_edges = [b["bin"][0] for b in bin_data if b["count"] > 0]
        ax.bar(
            bar_edges, accuracies, width=bar_width, alpha=0.5,
            align="edge", label="Accuracy"
        )
        ax.scatter(confidences, accuracies, c="red", zorder=5)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.legend()
        plt.tight_layout()

        path = self.save_dir / "reliability_diagram.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------
    # Skin-tone bias analysis
    # ------------------------------------------------------------------

    def fitzpatrick_bias_report(
        self,
        per_sample_results: List[Dict],  # [{fitzpatrick: int, correct: bool, ...}]
    ) -> Dict:
        """
        Compute per-Fitzpatrick-type accuracy and flag bias.
        Bias = max-min accuracy gap across Fitzpatrick types I-VI.
        """
        fitz_correct: Dict[int, List[bool]] = {i: [] for i in range(1, 7)}
        for r in per_sample_results:
            fitz = r.get("fitzpatrick", 0)
            if fitz in fitz_correct:
                fitz_correct[fitz].append(r["correct"])

        fitz_accuracy = {}
        for fitz, outcomes in fitz_correct.items():
            if outcomes:
                fitz_accuracy[fitz] = float(np.mean(outcomes))

        if len(fitz_accuracy) >= 2:
            accs = list(fitz_accuracy.values())
            bias_score = float(max(accs) - min(accs))
            bias_flag = bias_score > 0.1
        else:
            bias_score = 0.0
            bias_flag = False

        return {
            "per_fitzpatrick_accuracy": fitz_accuracy,
            "bias_score": bias_score,
            "bias_flagged": bias_flag,
            "recommendation": (
                "Model shows significant skin-tone bias. "
                "Consider: (1) rebalancing dataset by Fitzpatrick type, "
                "(2) domain adaptation, (3) synthetic dark-skin augmentation."
                if bias_flag else "Bias within acceptable range."
            ),
        }

    # ------------------------------------------------------------------
    # Age bias analysis
    # ------------------------------------------------------------------

    def age_bias_report(
        self,
        pred_ages: np.ndarray,
        true_ages: np.ndarray,
    ) -> Dict:
        """MAE per decade and systematic over/under-estimation."""
        errors = pred_ages - true_ages  # signed error
        decades = [(18, 30), (30, 40), (40, 50), (50, 60), (60, 75), (75, 101)]
        per_decade = {}
        for lo, hi in decades:
            mask = (true_ages >= lo) & (true_ages < hi)
            if mask.sum() > 0:
                per_decade[f"{lo}-{hi-1}"] = {
                    "MAE": float(np.abs(errors[mask]).mean()),
                    "bias": float(errors[mask].mean()),  # positive = overestimate
                    "n": int(mask.sum()),
                }

        return {
            "per_decade": per_decade,
            "overall_bias": float(errors.mean()),
            "note": (
                "Positive bias = model overestimates age; "
                "Negative = underestimates."
            ),
        }

    # ------------------------------------------------------------------
    # Hard negative mining (detection)
    # ------------------------------------------------------------------

    def find_hard_negatives(
        self,
        per_image_results: List[Dict],  # [{image_path, false_positives, false_negatives}]
        top_k: int = 50,
    ) -> List[Dict]:
        """Return top-k hardest images (most FPs + FNs) for retraining."""
        scored = []
        for r in per_image_results:
            hard_score = r.get("false_positives", 0) + r.get("false_negatives", 0)
            scored.append({"image_path": r["image_path"], "hard_score": hard_score, **r})
        scored.sort(key=lambda x: -x["hard_score"])
        return scored[:top_k]

    # ------------------------------------------------------------------
    # Saving reports
    # ------------------------------------------------------------------

    def save_full_report(self, analysis: Dict, name: str = "error_analysis") -> str:
        path = self.save_dir / f"{name}.json"
        with open(path, "w") as f:
            json.dump(analysis, f, indent=2, default=str)
        return str(path)
