"""
Wrinkle detector using DINOv2 dense features + multi-region severity head.

Why DINOv2 over HED + ResNet-34:
- DINOv2 patch features encode micro-texture at 14px resolution
- Dense feature maps capture fine-line geometry better than CNN activations
- No need for a separate edge detection stage — features implicitly encode edges
- Per-patch feature map can be interpreted regionally (forehead, crow's feet etc.)

Architecture:
    DINOv2-Base (ViT-B/14) → dense patch features (B, N, 768)
    → Reshape to spatial map (B, 768, H/14, W/14)
    → Lightweight FPN → (B, 256, H/4, W/4)
    → Global severity head   → 4 classes (none/fine/moderate/deep)
    → Regional severity heads → one per facial region

Regional analysis:
    Face is divided into 4 regions using fixed proportional crops:
    - Forehead (top 30% of face)
    - Crow's feet (outer 20% × middle 30% on each side)
    - Nasolabial (middle 60% × lower 40%)
    - Glabellar (center 20% × top 30%)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple


SEVERITY_LABELS = {0: "none", 1: "fine", 2: "moderate", 3: "deep"}

FACIAL_REGIONS = {
    "forehead":   (0.00, 0.30, 0.10, 0.90),  # (y_start, y_end, x_start, x_end) relative
    "crow_feet":  (0.25, 0.55, 0.00, 0.20),  # left side; mirrored for right
    "nasolabial": (0.45, 0.85, 0.20, 0.80),
    "glabellar":  (0.05, 0.35, 0.35, 0.65),
}


class DINOv2DenseExtractor(nn.Module):
    """
    Extracts dense patch features from DINOv2-Base.
    Returns spatial feature map (B, 768, H/14, W/14).
    """

    PATCH_SIZE = 14
    EMBED_DIM  = 768   # ViT-B/14

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        try:
            self.backbone = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vitb14",
                pretrained=pretrained, verbose=False,
            )
        except Exception:
            import timm
            self.backbone = timm.create_model(
                "vit_base_patch14_dinov2.lvd142m",
                pretrained=pretrained, num_classes=0,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) — H, W must be divisible by 14

        Returns:
            (B, 768, H//14, W//14) spatial feature map
        """
        B, _, H, W = x.shape
        h_patches = H // self.PATCH_SIZE
        w_patches = W // self.PATCH_SIZE

        if hasattr(self.backbone, "forward_features"):
            out = self.backbone.forward_features(x)
            if isinstance(out, dict):
                patch_tokens = out["x_norm_patchtokens"]   # (B, N, 768)
            else:
                patch_tokens = out[:, 1:]                  # skip CLS
        else:
            out = self.backbone(x)
            patch_tokens = out[:, 1:]

        # Reshape to spatial map
        return patch_tokens.permute(0, 2, 1).reshape(B, self.EMBED_DIM, h_patches, w_patches)


class WrinkleFPN(nn.Module):
    """Fuses DINOv2 features with a lightweight FPN → (B, 256, H//4, W//4)."""

    def __init__(self, in_channels: int = 768) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 512, 1),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(256, 256, 2, stride=2),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 2, stride=2),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(self.conv2(self.conv1(x)))


class RegionSeverityHead(nn.Module):
    """Classifies a region-pooled feature vector into 4 severity levels."""

    def __init__(self, in_channels: int = 256, num_classes: int = 4) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(x))


class DINOv2WrinkleDetector(nn.Module):
    """
    Full wrinkle detection pipeline using DINOv2 dense features.
    """

    SEVERITY_LABELS = SEVERITY_LABELS
    REGIONS = list(FACIAL_REGIONS.keys())

    def __init__(
        self,
        pretrained: bool = True,
        freeze_encoder: bool = True,
        unfreeze_top_blocks: int = 4,
    ) -> None:
        super().__init__()

        self.encoder = DINOv2DenseExtractor(pretrained=pretrained)

        if freeze_encoder:
            for p in self.encoder.backbone.parameters():
                p.requires_grad_(False)
            if hasattr(self.encoder.backbone, "blocks"):
                for block in list(self.encoder.backbone.blocks)[-unfreeze_top_blocks:]:
                    for p in block.parameters():
                        p.requires_grad_(True)

        self.fpn = WrinkleFPN(in_channels=768)

        # Global severity head
        self.global_head = RegionSeverityHead(256, 4)

        # Per-region severity heads (shared FPN features, region-pooled)
        self.region_heads = nn.ModuleDict({
            r: RegionSeverityHead(256, 4) for r in self.REGIONS
        })

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
            global_logits: (B, 4)
            region_logits: dict[region → (B, 4)]
        """
        feat_map = self.encoder(x)                  # (B, 768, H/14, W/14)
        fpn_feat = self.fpn(feat_map)               # (B, 256, H/4, W/4)

        global_logits = self.global_head(fpn_feat)

        region_logits = {}
        H, W = fpn_feat.shape[-2:]
        for region, (y0, y1, x0, x1) in FACIAL_REGIONS.items():
            ry0, ry1 = int(y0 * H), max(int(y1 * H), 1)
            rx0, rx1 = int(x0 * W), max(int(x1 * W), 1)
            region_crop = fpn_feat[:, :, ry0:ry1, rx0:rx1]
            if region_crop.numel() == 0:
                region_crop = fpn_feat
            region_logits[region] = self.region_heads[region](region_crop)

        return global_logits, region_logits

    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> Dict:
        self.eval()
        # Ensure input is divisible by 14
        B, C, H, W = image.shape
        new_h = (H // 14) * 14
        new_w = (W // 14) * 14
        if new_h != H or new_w != W:
            image = F.interpolate(image, size=(new_h, new_w), mode="bilinear", align_corners=False)

        global_logits, region_logits = self.forward(image)
        global_probs = torch.softmax(global_logits, -1)[0]
        global_cls   = int(global_probs.argmax().item())

        region_results = {}
        for region, logits in region_logits.items():
            probs = torch.softmax(logits, -1)[0]
            cls   = int(probs.argmax().item())
            region_results[region] = {
                "severity": SEVERITY_LABELS[cls],
                "severity_grade": cls,
                "confidence": round(float(probs.max().item()), 3),
                "probabilities": {SEVERITY_LABELS[i]: round(float(probs[i]), 3) for i in range(4)},
            }

        return {
            "global": {
                "severity": SEVERITY_LABELS[global_cls],
                "severity_grade": global_cls,
                "confidence": round(float(global_probs.max().item()), 3),
                "probabilities": {SEVERITY_LABELS[i]: round(float(global_probs[i]), 3) for i in range(4)},
            },
            "regions": region_results,
            "backbone": "dinov2_vitb14",
        }

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "DINOv2WrinkleDetector":
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        return model
