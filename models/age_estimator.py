"""
Age estimator using Deep EXpectation (DEX) with EfficientNet-B3 encoder.

DEX approach:
- Treat age estimation as a distribution over 101 discrete bins (0-100 years)
- Model outputs a probability distribution; expected value gives the final age
- Gaussian soft labels around the ground-truth age (sigma=2) reduce overconfidence
- KL-divergence loss between predicted and Gaussian-smoothed target distributions

References:
    Rothe et al. "Deep Expectation of Real and Apparent Age from a Single Image
    Without Facial Landmarks" (IJCV 2018)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Dict, Optional, Tuple
import numpy as np


class DEXAgeEstimator(nn.Module):
    """
    EfficientNet-B3 backbone + DEX ordinal probability head.

    Input:  (B, 3, 224, 224)  float32, ImageNet normalised
    Output: probability distribution over 101 age bins (0-100)
    """

    NUM_BINS = 101
    AGE_RANGE = torch.arange(0, 101).float()  # [0, 1, ..., 100]

    def __init__(
        self,
        encoder: str = "efficientnet_b3",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.backbone = timm.create_model(
            encoder,
            pretrained=pretrained,
            num_classes=0,          # strip classifier
            drop_rate=dropout,
        )
        feat_dim = self.backbone.num_features  # 1536 for EfficientNet-B3

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1) if self._is_conv_output() else nn.Identity(),
            nn.Flatten(),
            nn.Linear(feat_dim, 512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, self.NUM_BINS),
        )

        self._age_range: Optional[torch.Tensor] = None
        self._init_head()

    def _is_conv_output(self) -> bool:
        """EfficientNet returns (B, C, H, W); ViT returns (B, D)."""
        dummy = torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            out = self.backbone(dummy)
        return len(out.shape) == 4

    def _init_head(self) -> None:
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _get_age_range(self, device: torch.device) -> torch.Tensor:
        if self._age_range is None or self._age_range.device != device:
            self._age_range = self.AGE_RANGE.to(device)
        return self._age_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            age_probs: (B, 101) softmax probabilities over age bins
        """
        feat = self.backbone(x)
        if len(feat.shape) == 4:
            feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        logits = self.head(feat)
        return torch.softmax(logits, dim=-1)

    def predict_age(self, age_probs: torch.Tensor) -> torch.Tensor:
        """Compute expected value: sum(p_i * i) for i in 0..100."""
        age_range = self._get_age_range(age_probs.device)
        return (age_probs * age_range).sum(dim=-1)  # (B,)

    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> Dict:
        """
        Args:
            image: (1, 3, 224, 224) normalised float32

        Returns:
            Structured output with expected age, uncertainty, and age range.
        """
        self.eval()
        age_probs = self.forward(image)          # (1, 101)
        age_range = self._get_age_range(image.device)

        expected_age = (age_probs * age_range).sum(dim=-1)  # (1,)
        variance = (age_probs * (age_range - expected_age.unsqueeze(-1)) ** 2).sum(dim=-1)
        std = variance.sqrt()

        age_val = float(expected_age.item())
        std_val = float(std.item())

        # Credible interval (95% of probability mass)
        cumprob = age_probs[0].cumsum(0).cpu().numpy()
        lower = int(np.searchsorted(cumprob, 0.025))
        upper = int(np.searchsorted(cumprob, 0.975))

        # Peak bin (mode) as alternative to expected value
        mode_age = int(age_probs[0].argmax().item())

        return {
            "expected_age": round(age_val, 1),
            "age_range_95": [lower, upper],
            "mode_age": mode_age,
            "std": round(std_val, 2),
            "decade_group": self._decade_group(age_val),
            "probabilities": age_probs[0].cpu().numpy().tolist(),
            "confidence": float(age_probs[0].max().item()),
        }

    @staticmethod
    def _decade_group(age: float) -> str:
        if age < 20:
            return "teens"
        elif age < 30:
            return "20s"
        elif age < 40:
            return "30s"
        elif age < 50:
            return "40s"
        elif age < 60:
            return "50s"
        elif age < 70:
            return "60s"
        else:
            return "70+"

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "DEXAgeEstimator":
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        return model


def gaussian_age_label(
    target_age: torch.Tensor,
    num_bins: int = 101,
    sigma: float = 2.0,
) -> torch.Tensor:
    """
    Create soft Gaussian distribution over age bins centered at target_age.
    Used as the KL-divergence target during training.

    Args:
        target_age: (B,) integer ages
        num_bins:   number of bins (101 for ages 0-100)
        sigma:      Gaussian std dev in years

    Returns:
        (B, num_bins) normalised probability distributions
    """
    bins = torch.arange(num_bins, device=target_age.device).float()
    # (B, num_bins)
    diffs = bins.unsqueeze(0) - target_age.float().unsqueeze(1)
    gauss = torch.exp(-0.5 * (diffs / sigma) ** 2)
    return gauss / gauss.sum(dim=-1, keepdim=True)
