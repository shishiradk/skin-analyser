"""
Result visualisation: annotate images with model outputs.

Draws:
- Acne bounding boxes with severity colour coding
- Oily region segmentation overlay
- Wrinkle edge maps
- Textual annotations for skin type, age, etc.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgb


# Severity colour palette (BGR for OpenCV)
SEVERITY_COLOURS = {
    "comedone": (180, 180, 0),       # yellow
    "papule":   (0, 180, 255),       # orange
    "pustule":  (0, 100, 255),       # red-orange
    "nodule":   (0, 0, 200),         # red
    "cyst":     (100, 0, 200),       # dark red
    "unknown":  (128, 128, 128),     # grey
}

SEGMENTATION_COLOURS = {
    0: (0, 0, 0, 0),         # background (transparent)
    1: (255, 165, 0, 120),   # T-zone: orange semi-transparent
    2: (255, 255, 0, 80),    # general oily: yellow semi-transparent
}


class ResultVisualizer:
    """
    Produces annotated output images and composite figures.
    """

    def __init__(self, output_dir: str = "results/visualizations") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def draw_acne_detections(
        self,
        image_rgb: np.ndarray,
        acne_result: Dict,
        min_confidence: float = 0.3,
    ) -> np.ndarray:
        """Draw detection boxes with class and confidence labels."""
        vis = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR).copy()
        H, W = vis.shape[:2]

        for det in acne_result.get("detections", []):
            if det["confidence"] < min_confidence:
                continue
            x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
            cls = det.get("class", "unknown")
            colour = SEVERITY_COLOURS.get(cls, SEVERITY_COLOURS["unknown"])
            thickness = max(1, int((x2 - x1) / 30))

            cv2.rectangle(vis, (x1, y1), (x2, y2), colour, thickness)

            label = f"{cls} {det['confidence']:.2f}"
            font_scale = max(0.3, (x2 - x1) / 150)
            cv2.putText(
                vis, label, (x1, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, colour, 1, cv2.LINE_AA,
            )

        # Summary banner
        count = acne_result.get("count", 0)
        severity = acne_result.get("overall_severity", "")
        banner = f"Acne: {count} lesions | {severity}"
        cv2.putText(
            vis, banner, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
        )

        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

    def draw_segmentation_overlay(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,          # (H, W) int class indices
        alpha: float = 0.45,
    ) -> np.ndarray:
        """Blend segmentation mask over the face image."""
        overlay = image_rgb.copy().astype(float)
        mask_resized = cv2.resize(
            mask.astype(np.uint8),
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        for cls_id, rgba in SEGMENTATION_COLOURS.items():
            if cls_id == 0:
                continue
            region = mask_resized == cls_id
            if not region.any():
                continue
            colour = np.array(rgba[:3], dtype=float)
            a = rgba[3] / 255.0 * alpha
            overlay[region] = overlay[region] * (1 - a) + colour * a

        return overlay.clip(0, 255).astype(np.uint8)

    def draw_wrinkle_edges(
        self,
        image_rgb: np.ndarray,
        edge_map: np.ndarray,      # (H, W) float [0,1]
        alpha: float = 0.6,
    ) -> np.ndarray:
        """Overlay HED edge map as red tint on areas with high edge response."""
        edge_resized = cv2.resize(edge_map, (image_rgb.shape[1], image_rgb.shape[0]))
        vis = image_rgb.copy().astype(float)
        red_channel = np.zeros_like(edge_resized)
        vis[:, :, 0] = np.clip(vis[:, :, 0] + edge_resized * 100 * alpha, 0, 255)
        return vis.astype(np.uint8)

    def create_full_report_figure(
        self,
        image_rgb: np.ndarray,
        result: Dict,
        save_name: str = "report.png",
    ) -> str:
        """
        Multi-panel figure showing: original, detections, segmentation,
        and a text summary of all results.
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle("Skin Analysis Report", fontsize=16, fontweight="bold")

        # Panel 1: Original
        axes[0, 0].imshow(image_rgb)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis("off")

        # Panel 2: Acne detections
        acne_vis = self.draw_acne_detections(image_rgb, result.get("acne", {}))
        axes[0, 1].imshow(acne_vis)
        axes[0, 1].set_title("Acne Detection")
        axes[0, 1].axis("off")

        # Panel 3: Oily segmentation (if mask available in result)
        oily = result.get("oily_regions", {})
        axes[0, 2].imshow(image_rgb)
        axes[0, 2].set_title(
            f"Oily Regions ({oily.get('oily_percentage', 0):.1f}% oily)"
        )
        axes[0, 2].axis("off")

        # Panel 4: Wrinkle edges (if edge map available)
        axes[1, 0].imshow(image_rgb)
        axes[1, 0].set_title(
            f"Wrinkle Severity: {result.get('wrinkles_detailed', {}).get('global', {}).get('severity', 'N/A')}"
        )
        axes[1, 0].axis("off")

        # Panel 5: Age distribution (if probabilities available)
        age = result.get("age_estimation", {})
        if age.get("probabilities"):
            probs = age["probabilities"]
            axes[1, 1].bar(range(len(probs)), probs, color="steelblue", alpha=0.7)
            axes[1, 1].axvline(age.get("expected_age", 0), color="red", lw=2, label="Expected")
            axes[1, 1].set_xlabel("Age")
            axes[1, 1].set_ylabel("Probability")
            axes[1, 1].set_title(f"Age Distribution (est. {age.get('expected_age', '?')} yrs)")
            axes[1, 1].legend()
        else:
            axes[1, 1].axis("off")
            axes[1, 1].text(0.5, 0.5, "Age data N/A", ha="center", va="center")

        # Panel 6: Text summary
        axes[1, 2].axis("off")
        summary_lines = self._build_summary_text(result)
        axes[1, 2].text(
            0.05, 0.95, "\n".join(summary_lines),
            transform=axes[1, 2].transAxes,
            fontsize=9, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
        )
        axes[1, 2].set_title("Summary")

        plt.tight_layout()
        save_path = self.output_dir / save_name
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(save_path)

    @staticmethod
    def _build_summary_text(result: Dict) -> List[str]:
        lines = ["=== SKIN ANALYSIS SUMMARY ==="]
        skin = result.get("skin_type", {})
        lines.append(f"Skin Type:  {skin.get('class', 'N/A')} ({skin.get('confidence', 0):.2f})")

        acne = result.get("acne", {})
        lines.append(f"Acne:       {acne.get('count', 0)} lesions, {acne.get('overall_severity', 'N/A')}")

        age = result.get("age_estimation", {})
        lines.append(f"Age Est:    {age.get('expected_age', 'N/A')} yrs")

        wrk = result.get("wrinkles_detailed", {}).get("global", {})
        lines.append(f"Wrinkles:   {wrk.get('severity', 'N/A')}")

        oily = result.get("oily_regions", {})
        lines.append(f"Oily %:     {oily.get('oily_percentage', 0):.1f}%")

        hyd = result.get("hydration_proxy", {})
        lines.append(f"Hydration*: {hyd.get('classification', 'N/A')} (proxy)")

        if result.get("has_warnings"):
            lines.append(f"\n⚠ {len(result.get('warnings', []))} warning(s)")

        lines.append("\n* Low-confidence proxy estimates")
        return lines
