"""
Task-specific loss functions.

Choices justified:
- Segmentation: Dice + Focal avoids background-dominated training; Focal handles
  class imbalance without explicit weighting.
- Age estimation: KL-divergence against Gaussian soft labels; this encodes
  ordinal structure (age 25 closer to 26 than 50) implicitly.
- Classification: CrossEntropy with label smoothing prevents overconfident peaks
  that hurt calibration.
- Boundary: L1 on Sobel-gradient of predicted vs GT mask sharpens predictions
  at oily/dry skin boundaries.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Segmentation losses
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal loss for multi-class segmentation (wraps SMP implementation)."""

    def __init__(
        self,
        mode: str = "multiclass",
        alpha: Optional[float] = None,
        gamma: float = 2.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self._loss = smp.losses.FocalLoss(
            mode=mode,
            alpha=alpha,
            gamma=gamma,
            ignore_index=ignore_index,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self._loss(pred, target)


class BoundaryLoss(nn.Module):
    """
    Boundary refinement loss.
    Penalises differences at mask boundaries using Sobel edge operators.
    Encourages sharp T-zone boundaries.
    """

    def __init__(self) -> None:
        super().__init__()
        # Sobel kernels
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def _sobel_edge(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, H, W) → edge magnitude (B, 1, H, W)."""
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return (gx ** 2 + gy ** 2).sqrt()

    def forward(
        self, pred_logits: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred_logits: (B, C, H, W)
            target:      (B, H, W) class indices
        """
        pred_probs = torch.softmax(pred_logits, dim=1)
        pred_mask = pred_probs.argmax(dim=1, keepdim=True).float()
        gt_mask = target.unsqueeze(1).float()

        pred_edges = self._sobel_edge(pred_mask)
        gt_edges = self._sobel_edge(gt_mask)

        return F.l1_loss(pred_edges, gt_edges)


class CombinedSegmentationLoss(nn.Module):
    """
    Dice + Focal + optional Boundary loss for segmentation.

    Dice:     penalises global region mismatch
    Focal:    handles class imbalance pixel-by-pixel
    Boundary: penalises imprecise edges
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        boundary_weight: float = 0.1,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight

        self.dice = smp.losses.DiceLoss(mode="multiclass", smooth=1.0)
        self.focal = FocalLoss(mode="multiclass", gamma=2.0)
        self.boundary = BoundaryLoss()

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor,
        boundary_logits: Optional[torch.Tensor] = None,
        boundary_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        dice_loss = self.dice(pred_logits, target)
        focal_loss = self.focal(pred_logits, target)
        boundary_loss = self.boundary(pred_logits, target)

        total = (
            self.dice_weight * dice_loss
            + self.focal_weight * focal_loss
            + self.boundary_weight * boundary_loss
        )

        return {
            "total": total,
            "dice": dice_loss,
            "focal": focal_loss,
            "boundary": boundary_loss,
        }


# ---------------------------------------------------------------------------
# Age estimation loss
# ---------------------------------------------------------------------------

class DEXAgeLoss(nn.Module):
    """
    KL-divergence between predicted age distribution and soft Gaussian labels.

    Gaussian soft labels encode ordinal structure: age 30 should be closer
    to age 31 than to age 50, which plain MSE on expected value misses.
    """

    def __init__(self, sigma: float = 2.0, num_bins: int = 101) -> None:
        super().__init__()
        self.sigma = sigma
        self.num_bins = num_bins
        bins = torch.arange(num_bins).float()
        self.register_buffer("bins", bins)

    def _make_target_dist(self, ages: torch.Tensor) -> torch.Tensor:
        """Create (B, num_bins) Gaussian distributions centred at each age."""
        diffs = self.bins.unsqueeze(0) - ages.float().unsqueeze(1)
        gauss = torch.exp(-0.5 * (diffs / self.sigma) ** 2)
        return gauss / gauss.sum(dim=-1, keepdim=True)

    def forward(
        self, pred_probs: torch.Tensor, target_ages: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred_probs:   (B, num_bins) — output of softmax
            target_ages:  (B,) — integer ground-truth ages

        Returns:
            KL-divergence loss scalar
        """
        target_dist = self._make_target_dist(target_ages)
        kl = F.kl_div(
            (pred_probs + 1e-8).log(),
            target_dist,
            reduction="batchmean",
        )
        return kl


# ---------------------------------------------------------------------------
# Multi-task loss
# ---------------------------------------------------------------------------

class MultiTaskLoss(nn.Module):
    """
    Combines losses from all task heads with learnable uncertainty weights.

    Kendall & Gal (2018) — "Multi-Task Learning Using Uncertainty to Weigh
    Losses in Deep Neural Networks" — uses learned log-variances to balance
    tasks automatically, avoiding brittle manual weight tuning.
    """

    def __init__(self, task_names: List[str]) -> None:
        super().__init__()
        self.task_names = task_names
        # Learnable log-variance per task
        self.log_vars = nn.ParameterDict({
            t: nn.Parameter(torch.zeros(1)) for t in task_names
        })

    def forward(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        total = torch.tensor(0.0, device=next(iter(losses.values())).device)
        for task, loss in losses.items():
            if task not in self.log_vars:
                total = total + loss
                continue
            log_var = self.log_vars[task]
            # L / (2 * sigma²) + log(sigma)
            precision = torch.exp(-log_var)
            total = total + precision * loss + 0.5 * log_var
        return total

    def get_task_weights(self) -> Dict[str, float]:
        return {t: float(torch.exp(-lv).item()) for t, lv in self.log_vars.items()}


# ---------------------------------------------------------------------------
# Wrinkle loss
# ---------------------------------------------------------------------------

class OrdinalWrinkleLoss(nn.Module):
    """
    Ordinal cross-entropy for wrinkle severity (0–3).
    Penalises grade skips more heavily than adjacent errors.
    """

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.num_classes = num_classes
        # Cost matrix: cost[i,j] = |i-j|
        cost = torch.zeros(num_classes, num_classes)
        for i in range(num_classes):
            for j in range(num_classes):
                cost[i, j] = abs(i - j)
        self.register_buffer("cost", cost)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        # Expected cost under predicted distribution
        target_cost = self.cost[targets]  # (B, num_classes)
        loss = (probs * target_cost).sum(dim=-1).mean()
        return loss
