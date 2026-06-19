"""
Skin type classifier using Vision Transformer (ViT-B/16).

Design choices:
- ViT-B/16 pretrained on ImageNet-21k: broader feature diversity for skin textures
- Layer-wise LR decay: top layers learn task-specific, bottom layers stay general
- Monte Carlo Dropout for predictive uncertainty (Gal & Ghahramani 2016)
- Label smoothing (0.1) prevents overconfident softmax collapse
- Multi-label auxiliary outputs for hydration/dullness proxy signals
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Dict, List, Optional, Tuple
import numpy as np


SKIN_TYPES = {0: "normal", 1: "dry", 2: "oily", 3: "combination"}


class MCDropout(nn.Dropout):
    """Dropout that stays active during eval() for MC sampling."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(x, self.p, training=True)


class SkinTypeClassifier(nn.Module):
    """
    ViT-B/16 multi-head classifier:
        - Primary:   skin type (4 classes)
        - Auxiliary: dark circle severity proxy (3 levels)
        - Auxiliary: wrinkle presence proxy (binary)
        - Auxiliary: dullness proxy score (regression, [0,1])

    All auxiliary outputs use lower-dimension heads with increased dropout
    and are flagged as proxy/uncertain in the final output.
    """

    def __init__(
        self,
        num_skin_types: int = 4,
        pretrained: bool = True,
        mc_samples: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_skin_types = num_skin_types
        self.mc_samples = mc_samples

        # Backbone
        self.backbone = timm.create_model(
            "vit_base_patch16_224.augreg2_in21k_ft_in1k",
            pretrained=pretrained,
            num_classes=0,          # strip default head
            drop_rate=dropout,
            proj_drop_rate=dropout,
        )
        embed_dim = self.backbone.embed_dim  # 768 for ViT-B

        # Primary classification head
        self.skin_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            MCDropout(p=0.1),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            MCDropout(p=0.1),
            nn.Linear(256, num_skin_types),
        )

        # Auxiliary heads (proxy-only, lower confidence)
        self.dark_circle_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            MCDropout(p=0.2),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),       # none / mild / moderate-severe
        )

        self.wrinkle_presence_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            MCDropout(p=0.2),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),       # logit for binary classification
        )

        self.dullness_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            MCDropout(p=0.2),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),       # regression score [0,1]
        )

        self._init_heads()

    def _init_heads(self) -> None:
        for head in [
            self.skin_head,
            self.dark_circle_head,
            self.wrinkle_presence_head,
            self.dullness_head,
        ]:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Returns dict with logits/scores for all heads.
        During training all heads are active; during eval use predict().
        """
        feat = self.backbone(x)  # (B, embed_dim)

        return {
            "skin_type_logits": self.skin_head(feat),
            "dark_circle_logits": self.dark_circle_head(feat),
            "wrinkle_presence_logit": self.wrinkle_presence_head(feat).squeeze(-1),
            "dullness_score": torch.sigmoid(self.dullness_head(feat)).squeeze(-1),
        }

    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> Dict:
        """
        Monte Carlo Dropout inference: run mc_samples passes, aggregate stats.

        Returns:
            Structured output with confidence intervals and uncertainty flags.
        """
        self.train()  # enable MC dropout

        all_skin_probs = []
        all_dc_probs = []
        all_wrinkle_probs = []
        all_dullness = []

        for _ in range(self.mc_samples):
            out = self.forward(image)
            all_skin_probs.append(
                torch.softmax(out["skin_type_logits"], dim=-1).cpu()
            )
            all_dc_probs.append(
                torch.softmax(out["dark_circle_logits"], dim=-1).cpu()
            )
            all_wrinkle_probs.append(
                torch.sigmoid(out["wrinkle_presence_logit"]).cpu()
            )
            all_dullness.append(out["dullness_score"].cpu())

        self.eval()

        # Aggregate: mean + std across MC samples
        skin_mean = torch.stack(all_skin_probs).mean(0)
        skin_std = torch.stack(all_skin_probs).std(0)

        dc_mean = torch.stack(all_dc_probs).mean(0)
        wrinkle_mean = torch.stack(all_wrinkle_probs).mean(0)
        dullness_mean = torch.stack(all_dullness).mean(0)
        dullness_std = torch.stack(all_dullness).std(0)

        skin_class = int(skin_mean.argmax(dim=-1).item())
        skin_conf = float(skin_mean.max().item())
        # Predictive entropy as uncertainty estimate
        entropy = float(-(skin_mean * (skin_mean + 1e-8).log()).sum().item())
        high_uncertainty = entropy > 0.8 or skin_conf < 0.6

        dc_class = int(dc_mean.argmax(dim=-1).item())
        dc_labels = ["none", "mild", "moderate_to_severe"]

        return {
            "skin_type": {
                "class": SKIN_TYPES[skin_class],
                "confidence": skin_conf,
                "probabilities": {
                    SKIN_TYPES[i]: float(skin_mean[0, i]) for i in range(4)
                },
                "uncertainty": {
                    "predictive_entropy": entropy,
                    "mean_std": float(skin_std.mean().item()),
                    "flag_uncertain": high_uncertainty,
                },
            },
            "dark_circles_proxy": {
                "severity": dc_labels[dc_class],
                "confidence": float(dc_mean.max().item()),
                "note": "Proxy classification — not a clinical measurement.",
                "confidence_level": "low",
            },
            "wrinkle_presence_proxy": {
                "present": float(wrinkle_mean.item()) > 0.5,
                "score": float(wrinkle_mean.item()),
                "note": "Coarse binary proxy — use WrinkleDetector for severity.",
                "confidence_level": "medium",
            },
            "dullness_proxy": {
                "score": float(dullness_mean.item()),
                "std": float(dullness_std.item()),
                "warning": (
                    "Dullness cannot be reliably estimated from RGB alone. "
                    "This score is a texture-based proxy only."
                ),
                "confidence_level": "very_low",
            },
        }

    def get_layer_groups(self) -> List[Dict]:
        """
        Return parameter groups for layer-wise LR decay.
        Deeper backbone blocks get higher LR multipliers.
        """
        backbone_params = list(self.backbone.named_parameters())
        n_blocks = len(self.backbone.blocks)

        groups = []
        # Patch embedding + pos embedding: very low LR
        groups.append({
            "params": [
                p for n, p in backbone_params
                if "patch_embed" in n or "pos_embed" in n or "cls_token" in n
            ],
            "lr_scale": 0.1,
        })
        # Transformer blocks: gradually increasing LR
        for i, block in enumerate(self.backbone.blocks):
            scale = 0.1 + 0.9 * (i / max(n_blocks - 1, 1))
            groups.append({
                "params": list(block.parameters()),
                "lr_scale": scale,
            })
        # Heads: full LR
        head_params = (
            list(self.skin_head.parameters())
            + list(self.dark_circle_head.parameters())
            + list(self.wrinkle_presence_head.parameters())
            + list(self.dullness_head.parameters())
        )
        groups.append({"params": head_params, "lr_scale": 1.0})
        return groups

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "SkinTypeClassifier":
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        return model
