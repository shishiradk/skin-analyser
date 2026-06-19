"""
Skin type classifier using DINOv2-Large (ViT-L/14).

Why DINOv2 over supervised ViT-B/16:
- Self-supervised training on 142M curated images (LVD-142M dataset)
- Outperforms supervised ImageNet-21k ViT on every fine-grained downstream task
- Dense local features — critical for texture discrimination in skin analysis
- ViT-L/14 (307M params) vs ViT-B/16 (86M) — significantly richer representations

Key DINOv2 properties that help skin analysis:
- Patch-level features capture pore texture, sebum distribution
- Spatial feature maps can be used for attention visualisation
- Strong few-shot generalisation — works well even with 500 labelled images

Model: facebook/dinov2-vitl14 (HuggingFace) or torch.hub dinov2_vitl14
Fine-tuning: 3-stage progressive unfreeze + layer-wise LR decay
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import numpy as np


SKIN_TYPES = {0: "normal", 1: "dry", 2: "oily", 3: "combination"}


class MCDropout(nn.Dropout):
    """Always-on dropout for Monte Carlo uncertainty estimation."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(x, self.p, training=True)


class AttentionPooling(nn.Module):
    """
    Learned attention pooling over patch tokens.
    Better than CLS token alone for spatial tasks like skin type.
    """
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.attn = nn.Linear(embed_dim, 1)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        # patch_tokens: (B, N, D)
        weights = torch.softmax(self.attn(patch_tokens), dim=1)  # (B, N, 1)
        return (weights * patch_tokens).sum(dim=1)               # (B, D)


class DINOv2SkinClassifier(nn.Module):
    """
    DINOv2-Large with multi-head classification for skin analysis.

    Primary head:   skin type (4 classes)
    Auxiliary heads: dark circle proxy, wrinkle proxy, dullness proxy

    Input:  (B, 3, 224, 224) or (B, 3, 518, 518) — DINOv2 native resolution
    Output: dict with logits for each head
    """

    EMBED_DIM = 1024   # ViT-L/14

    def __init__(
        self,
        num_skin_types: int = 4,
        use_hub: bool = True,           # torch.hub vs HuggingFace transformers
        mc_samples: int = 10,
        dropout: float = 0.1,
        freeze_encoder: bool = True,
        unfreeze_top_blocks: int = 6,   # unfreeze top N transformer blocks
    ) -> None:
        super().__init__()
        self.num_skin_types = num_skin_types
        self.mc_samples = mc_samples

        # Load DINOv2-Large backbone
        self.backbone, self.input_size = self._load_dinov2(use_hub)

        # Progressive unfreezing setup
        self._configure_freezing(freeze_encoder, unfreeze_top_blocks)

        # Attention pooling over patch tokens (better than CLS only)
        self.attn_pool = AttentionPooling(self.EMBED_DIM)

        # Combined feature: CLS token + attention-pooled patches
        feat_dim = self.EMBED_DIM * 2

        # Primary: skin type
        self.skin_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            MCDropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            MCDropout(dropout),
            nn.Linear(512, num_skin_types),
        )

        # Auxiliary proxy heads (lower confidence, lower capacity)
        self.dark_circle_head = nn.Sequential(
            nn.LayerNorm(feat_dim), MCDropout(0.2),
            nn.Linear(feat_dim, 128), nn.GELU(),
            nn.Linear(128, 3),   # none / mild / moderate-severe
        )
        self.wrinkle_head = nn.Sequential(
            nn.LayerNorm(feat_dim), MCDropout(0.2),
            nn.Linear(feat_dim, 128), nn.GELU(),
            nn.Linear(128, 1),   # binary logit
        )
        self.dullness_head = nn.Sequential(
            nn.LayerNorm(feat_dim), MCDropout(0.2),
            nn.Linear(feat_dim, 128), nn.GELU(),
            nn.Linear(128, 1),   # regression [0,1]
        )

        self._init_heads()

    # ------------------------------------------------------------------
    # Backbone loading
    # ------------------------------------------------------------------

    def _load_dinov2(self, use_hub: bool):
        if use_hub:
            try:
                backbone = torch.hub.load(
                    "facebookresearch/dinov2", "dinov2_vitl14",
                    pretrained=True, verbose=False,
                )
                return backbone, 518   # DINOv2 native: 37×37 patches at 14px each
            except Exception:
                pass

        # HuggingFace fallback
        try:
            from transformers import AutoModel
            backbone = AutoModel.from_pretrained("facebook/dinov2-large")
            return backbone, 224
        except Exception:
            pass

        # timm fallback (downloads same weights)
        import timm
        backbone = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m",
            pretrained=True, num_classes=0,
        )
        return backbone, 518

    def _configure_freezing(self, freeze: bool, unfreeze_top: int) -> None:
        if not freeze:
            return
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        # Unfreeze top N blocks
        blocks = None
        if hasattr(self.backbone, "blocks"):
            blocks = list(self.backbone.blocks)
        elif hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            blocks = list(self.backbone.encoder.layer)

        if blocks:
            for block in blocks[-unfreeze_top:]:
                for p in block.parameters():
                    p.requires_grad_(True)
            # Always unfreeze LayerNorm
            for m in self.backbone.modules():
                if isinstance(m, nn.LayerNorm):
                    for p in m.parameters():
                        p.requires_grad_(True)

    def _init_heads(self) -> None:
        for head in [self.skin_head, self.dark_circle_head,
                     self.wrinkle_head, self.dullness_head]:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract combined CLS + attention-pooled patch features."""
        # torch.hub DINOv2 API
        if hasattr(self.backbone, "forward_features"):
            out = self.backbone.forward_features(x)
            if isinstance(out, dict):
                cls_token     = out["x_norm_clstoken"]          # (B, D)
                patch_tokens  = out["x_norm_patchtokens"]        # (B, N, D)
            else:
                cls_token    = out[:, 0]
                patch_tokens = out[:, 1:]
        # HuggingFace API
        elif hasattr(self.backbone, "encoder"):
            outputs = self.backbone(pixel_values=x)
            cls_token    = outputs.last_hidden_state[:, 0]
            patch_tokens = outputs.last_hidden_state[:, 1:]
        # timm API
        else:
            out = self.backbone.forward_features(x)
            cls_token    = out[:, 0]
            patch_tokens = out[:, 1:]

        pooled = self.attn_pool(patch_tokens)           # (B, D)
        return torch.cat([cls_token, pooled], dim=-1)  # (B, 2D)

    # ------------------------------------------------------------------
    # Forward / predict
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self._extract_features(x)
        return {
            "skin_type_logits":         self.skin_head(feat),
            "dark_circle_logits":       self.dark_circle_head(feat),
            "wrinkle_presence_logit":   self.wrinkle_head(feat).squeeze(-1),
            "dullness_score":           torch.sigmoid(self.dullness_head(feat)).squeeze(-1),
            "features":                 feat,
        }

    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> Dict:
        """Monte Carlo Dropout inference — calibrated uncertainty."""
        self.train()  # enable MC dropout

        skin_probs_list, dc_list, wrinkle_list, dullness_list = [], [], [], []
        for _ in range(self.mc_samples):
            out = self.forward(image)
            skin_probs_list.append(torch.softmax(out["skin_type_logits"], -1).cpu())
            dc_list.append(torch.softmax(out["dark_circle_logits"], -1).cpu())
            wrinkle_list.append(torch.sigmoid(out["wrinkle_presence_logit"]).cpu())
            dullness_list.append(out["dullness_score"].cpu())

        self.eval()

        skin_mean = torch.stack(skin_probs_list).mean(0)
        skin_std  = torch.stack(skin_probs_list).std(0)
        dc_mean   = torch.stack(dc_list).mean(0)
        w_mean    = torch.stack(wrinkle_list).mean(0)
        dul_mean  = torch.stack(dullness_list).mean(0)
        dul_std   = torch.stack(dullness_list).std(0)

        cls = int(skin_mean.argmax(-1).item())
        conf = float(skin_mean.max().item())
        entropy = float(-(skin_mean * (skin_mean + 1e-8).log()).sum().item())

        dc_labels = ["none", "mild", "moderate_to_severe"]
        dc_cls = int(dc_mean.argmax(-1).item())

        return {
            "skin_type": {
                "class": SKIN_TYPES[cls],
                "confidence": conf,
                "probabilities": {SKIN_TYPES[i]: float(skin_mean[0, i]) for i in range(4)},
                "uncertainty": {
                    "predictive_entropy": round(entropy, 4),
                    "mean_std": round(float(skin_std.mean().item()), 4),
                    "flag_uncertain": entropy > 0.8 or conf < 0.6,
                },
            },
            "dark_circles_proxy": {
                "severity": dc_labels[dc_cls],
                "confidence": float(dc_mean.max().item()),
                "confidence_level": "low",
                "note": "Proxy — not a clinical measurement.",
            },
            "wrinkle_presence_proxy": {
                "present": float(w_mean.item()) > 0.5,
                "score": round(float(w_mean.item()), 4),
                "confidence_level": "medium",
            },
            "dullness_proxy": {
                "score": round(float(dul_mean.item()), 4),
                "std": round(float(dul_std.item()), 4),
                "confidence_level": "very_low",
                "warning": "Texture-based proxy only. Not a clinical measurement.",
            },
            "backbone": "dinov2_vitl14",
        }

    def get_layer_groups(self) -> List[Dict]:
        """Layer-wise LR groups: backbone decays 0.1→0.9, heads = 1.0."""
        groups = []
        if hasattr(self.backbone, "blocks"):
            n = len(self.backbone.blocks)
            for i, block in enumerate(self.backbone.blocks):
                scale = 0.1 + 0.9 * (i / max(n - 1, 1))
                groups.append({"params": list(block.parameters()), "lr_scale": scale})
        head_params = (list(self.skin_head.parameters()) +
                       list(self.dark_circle_head.parameters()) +
                       list(self.wrinkle_head.parameters()) +
                       list(self.dullness_head.parameters()) +
                       list(self.attn_pool.parameters()))
        groups.append({"params": head_params, "lr_scale": 1.0})
        return groups

    def unfreeze_stage(self, stage: int) -> None:
        """Progressive unfreezing: call with stage=1,2,3 during training."""
        if not hasattr(self.backbone, "blocks"):
            return
        blocks = list(self.backbone.blocks)
        n = len(blocks)
        if stage == 1:    unfreeze = blocks[-6:]
        elif stage == 2:  unfreeze = blocks[-12:]
        else:             unfreeze = blocks

        for block in unfreeze:
            for p in block.parameters():
                p.requires_grad_(True)

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "DINOv2SkinClassifier":
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        return model
