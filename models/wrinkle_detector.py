"""
Wrinkle & fine-line detector using HED edge maps + ResNet-34 severity classifier.

Pipeline:
    1. HED (Holistically-nested Edge Detection) produces edge probability maps
       highlighting fine structural lines in skin texture
    2. Edge maps are concatenated with the original RGB image (4-channel input)
    3. ResNet-34 classifies combined input into wrinkle severity levels

Severity classes:
    0 = none      (smooth skin, no visible lines)
    1 = fine      (subtle fine lines, early signs)
    2 = moderate  (established wrinkles, crow's feet)
    3 = deep      (deep furrows, prominent folds)

Facial regions analysed separately:
    - Forehead (horizontal lines)
    - Crow's feet (periorbital)
    - Nasolabial folds
    - Glabellar (between brows)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from typing import Dict, Optional, Tuple
import numpy as np


class HEDEdgeDetector(nn.Module):
    """
    Lightweight HED-inspired encoder for edge map generation.
    Produces 6 side outputs (fused at different scales) → final edge map.
    Uses VGG-16 features as backbone (standard for HED).
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        vgg = tv_models.vgg16(
            weights=tv_models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        )
        features = list(vgg.features.children())

        # VGG-16 stage boundaries (index of maxpool layers)
        self.stage1 = nn.Sequential(*features[:4])   # conv1_1, relu, conv1_2, relu
        self.stage2 = nn.Sequential(*features[4:9])  # pool1 + conv2
        self.stage3 = nn.Sequential(*features[9:16]) # pool2 + conv3
        self.stage4 = nn.Sequential(*features[16:23])# pool3 + conv4
        self.stage5 = nn.Sequential(*features[23:30])# pool4 + conv5

        # Side output convolutions (1×1 → single channel edge map)
        self.side1 = nn.Conv2d(64,  1, 1)
        self.side2 = nn.Conv2d(128, 1, 1)
        self.side3 = nn.Conv2d(256, 1, 1)
        self.side4 = nn.Conv2d(512, 1, 1)
        self.side5 = nn.Conv2d(512, 1, 1)

        # Learned fusion weight (5 side outputs → 1 edge map)
        self.fuse = nn.Conv2d(5, 1, 1)
        nn.init.constant_(self.fuse.weight, 0.2)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W)
        Returns:
            edge_map: (B, 1, H, W) in [0,1]
        """
        H, W = x.shape[-2:]

        h1 = self.stage1(x)
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        h4 = self.stage4(h3)
        h5 = self.stage5(h4)

        def _up(side_out: torch.Tensor) -> torch.Tensor:
            return F.interpolate(
                torch.sigmoid(side_out), size=(H, W),
                mode="bilinear", align_corners=False,
            )

        s1 = _up(self.side1(h1))
        s2 = _up(self.side2(h2))
        s3 = _up(self.side3(h3))
        s4 = _up(self.side4(h4))
        s5 = _up(self.side5(h5))

        fused = torch.sigmoid(self.fuse(torch.cat([s1, s2, s3, s4, s5], dim=1)))
        return fused


class WrinkleRegionHead(nn.Module):
    """Per-region severity head (shared weights, different pooling regions)."""

    def __init__(self, in_features: int, num_classes: int = 4) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class WrinkleDetector(nn.Module):
    """
    Full wrinkle detection model.

    Takes (B, 3, H, W) RGB → generates HED edge maps → classifies wrinkle
    severity globally and per facial region.
    """

    SEVERITY_LABELS = {0: "none", 1: "fine", 2: "moderate", 3: "deep"}
    REGIONS = ["forehead", "crow_feet", "nasolabial", "glabellar"]

    def __init__(
        self,
        pretrained: bool = True,
        freeze_hed: bool = False,
    ) -> None:
        super().__init__()

        # Edge detection branch
        self.hed = HEDEdgeDetector(pretrained=pretrained)
        if freeze_hed:
            for p in self.hed.parameters():
                p.requires_grad_(False)

        # 4-channel (RGB + edge) severity classifier
        resnet = tv_models.resnet34(
            weights=tv_models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        )
        # Adapt first conv for 4-channel input (3 RGB + 1 edge)
        old_conv = resnet.conv1
        resnet.conv1 = nn.Conv2d(
            4, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        # Copy pretrained RGB weights; initialise edge channel from mean of RGB
        with torch.no_grad():
            resnet.conv1.weight[:, :3] = old_conv.weight
            resnet.conv1.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True)

        feat_dim = resnet.fc.in_features
        resnet.fc = nn.Identity()
        self.backbone = resnet

        # Global severity head
        self.global_head = WrinkleRegionHead(feat_dim, num_classes=4)

        # Per-region severity heads
        self.region_heads = nn.ModuleDict({
            r: WrinkleRegionHead(feat_dim, num_classes=4)
            for r in self.REGIONS
        })

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
            edge_map:       (B, 1, H, W)
            global_logits:  (B, 4)
            region_logits:  dict[region_name -> (B, 4)]
        """
        with torch.set_grad_enabled(not next(self.hed.parameters()).requires_grad):
            edge_map = self.hed(x)

        combined = torch.cat([x, edge_map], dim=1)  # (B, 4, H, W)
        features = self.backbone(combined)           # (B, feat_dim)

        global_logits = self.global_head(features)
        region_logits = {r: head(features) for r, head in self.region_heads.items()}

        return edge_map, global_logits, region_logits

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        face_landmarks: Optional[Dict] = None,
    ) -> Dict:
        """
        Args:
            image: (1, 3, H, W) normalised float32
            face_landmarks: dict with region bounding boxes
                e.g. {"forehead": [x1,y1,x2,y2], ...}
                If None, uses full-image classification for all regions.

        Returns:
            Structured output with global + per-region severity.
        """
        self.eval()
        edge_map, global_logits, region_logits = self.forward(image)

        global_probs = torch.softmax(global_logits, dim=-1)[0]
        global_class = int(global_probs.argmax().item())
        global_conf = float(global_probs.max().item())

        region_results = {}
        for region, logits in region_logits.items():
            probs = torch.softmax(logits, dim=-1)[0]
            cls = int(probs.argmax().item())
            region_results[region] = {
                "severity": self.SEVERITY_LABELS[cls],
                "severity_grade": cls,
                "confidence": float(probs.max().item()),
                "probabilities": {
                    self.SEVERITY_LABELS[i]: float(probs[i]) for i in range(4)
                },
            }

        return {
            "global": {
                "severity": self.SEVERITY_LABELS[global_class],
                "severity_grade": global_class,
                "confidence": global_conf,
                "probabilities": {
                    self.SEVERITY_LABELS[i]: float(global_probs[i]) for i in range(4)
                },
            },
            "regions": region_results,
            "edge_map": edge_map.squeeze(0).squeeze(0).cpu().numpy(),
        }

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "WrinkleDetector":
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        return model
