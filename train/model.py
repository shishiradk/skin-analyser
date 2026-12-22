"""
Backbone + ordinal head for a 0..K graded concern.

The backbone is the same DINOv2 ViT-B/14 the skin-type and acne models use. The head is a
cumulative-logit ordinal head (CORAL, Cao et al. 2020): one shared score and K-1 thresholds,
so "grade >= 2" can never be more likely than "grade >= 1". The prediction is the expected grade.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyBackbone(nn.Module):
    """A small CNN for tests and CPU smoke runs. Never for a real model."""
    def __init__(self, dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, dim, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.dim = dim

    def forward(self, x):
        return self.net(x)


class DinoBackbone(nn.Module):
    def __init__(self, name: str = "dinov2_vitb14"):
        super().__init__()
        self.m = torch.hub.load("facebookresearch/dinov2", name, pretrained=True, verbose=False,
                                trust_repo=True)
        self.dim = self.m.embed_dim * 2

    def forward(self, x):
        f = self.m.forward_features(x)
        cls = f["x_norm_clstoken"]
        patch = f["x_norm_patchtokens"].mean(1)
        return torch.cat([cls, patch], 1)


def build_backbone(name: str, init_from: str = "") -> Tuple[nn.Module, int]:
    """init_from: optional path to one of the app's own DINOv2 checkpoints (skin type or acne).
    Their backbones were already fine-tuned on faces, which may be a better start than stock
    DINOv2; try both on the pilot and keep the better one on validation."""
    if name == "tiny":
        b = TinyBackbone()
    else:
        b = DinoBackbone(name)
        if init_from:
            ck = torch.load(init_from, map_location="cpu", weights_only=False)
            sd = ck.get("model_state_dict") or ck.get("model_state") or ck.get("state_dict") or ck
            bb = {k[len("backbone."):]: v.float() for k, v in sd.items() if k.startswith("backbone.")}
            missing, unexpected = b.m.load_state_dict(bb, strict=False)
            print(f"init_from {init_from}: loaded {len(bb)} tensors, {len(missing)} missing")
    return b, b.dim


class OrdinalHead(nn.Module):
    def __init__(self, dim: int, n_grades: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, hidden),
                                   nn.GELU(), nn.Linear(hidden, 1))
        self.bias = nn.Parameter(torch.linspace(1.0, -1.0, n_grades - 1))
        self.n_grades = n_grades

    def forward(self, feats):
        return self.score(feats) + self.bias          # (B, K-1) logits of P(grade > k)


def ordinal_targets(grades: torch.Tensor, n_grades: int) -> torch.Tensor:
    """Mean grades (can be fractional, e.g. 1.67 from three raters) -> soft cumulative targets."""
    ks = torch.arange(n_grades - 1, device=grades.device, dtype=grades.dtype)
    return (grades[:, None] - ks[None, :]).clamp(0, 1)


def ordinal_loss(logits: torch.Tensor, grades: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, ordinal_targets(grades, logits.shape[1] + 1))


def expected_grade(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits).sum(1)


class ConcernModel(nn.Module):
    def __init__(self, backbone: nn.Module, dim: int, n_grades: int):
        super().__init__()
        self.backbone = backbone
        self.head = OrdinalHead(dim, n_grades)

    def forward(self, x):
        return self.head(self.backbone(x))
