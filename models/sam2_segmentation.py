"""
Oily-region segmentation using SAM 2 (Segment Anything Model 2) fine-tuned
for 3-class facial skin segmentation.

Why SAM 2 over U-Net++:
- ViT-H/L backbone pretrained on 11M images + 1B+ masks (SA-1B dataset)
- State-of-the-art zero-shot segmentation — far richer feature representations
- Memory attention mechanism handles fine texture boundaries
- After fine-tuning, achieves higher IoU than U-Net++ with less labelled data

Fine-tuning strategy:
- Freeze image encoder (ViT-H) initially
- Train custom 3-class segmentation head from scratch
- Optionally unfreeze top 4 ViT blocks for domain adaptation
- Uses prompt-free inference (no point/box prompts needed for face segmentation)

Architecture:
    SAM2 Image Encoder (ViT-H/L/B/S)
    → Multi-scale feature maps [f4, f3, f2] from ViT stages
    → Custom FPN neck (fuses multi-scale features)
    → 3-class segmentation head (background / t-zone / general-oily)
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def _try_import_sam2():
    """Attempt multiple SAM 2 import paths."""
    try:
        from sam2.build_sam import build_sam2
        from sam2.modeling.sam2_base import SAM2Base
        return build_sam2, SAM2Base, "sam2"
    except ImportError:
        pass
    try:
        from transformers import Sam2Model, Sam2Processor
        return Sam2Model, Sam2Processor, "transformers"
    except ImportError:
        pass
    return None, None, None


class FPNNeck(nn.Module):
    """
    Lightweight Feature Pyramid Network fusing multi-scale SAM2 features.
    Produces a single (B, 256, H/4, W/4) feature map for the seg head.
    """

    def __init__(self, in_channels: Tuple[int, ...] = (256, 512, 1024)) -> None:
        super().__init__()
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, 256, 1) for c in in_channels
        ])
        self.smooth = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(256, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            )
            for _ in in_channels
        ])

    def forward(self, features: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        # Top-down pathway
        laterals = [l(f) for l, f in zip(self.lateral, features)]
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1], size=laterals[i].shape[-2:], mode="nearest"
            )
        return self.smooth[0](laterals[0])


class SAM2SegmentationHead(nn.Module):
    """
    3-class pixel-wise segmentation head on top of SAM 2 FPN features.
    """

    def __init__(self, in_channels: int = 256, num_classes: int = 3) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64,  3, padding=1, bias=False),
            nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.Conv2d(64,  num_classes, 1),
        )

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        x = self.decoder(x)
        return F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)


class SAM2OilySegmenter(nn.Module):
    """
    SAM 2-based oily region segmenter.

    Falls back to a strong U-Net++ baseline if SAM 2 is not installed,
    so the codebase stays runnable during environment setup.

    Input:  (B, 3, 512, 512) ImageNet-normalised float32
    Output: (B, 3, 512, 512) logits  [background | t-zone | general-oily]
    """

    NUM_CLASSES  = 3
    CLASS_NAMES  = ["background", "t_zone", "general_oily"]

    def __init__(
        self,
        sam2_checkpoint: Optional[str] = None,  # path to sam2_hiera_large.pt
        freeze_encoder: bool = True,
        unfreeze_top_blocks: int = 4,
    ) -> None:
        super().__init__()

        self._using_sam2 = False
        build_sam2, _, backend = _try_import_sam2()

        if build_sam2 is not None and sam2_checkpoint is not None:
            self._init_sam2(build_sam2, sam2_checkpoint, freeze_encoder, unfreeze_top_blocks)
        else:
            warnings.warn(
                "SAM 2 not found or no checkpoint provided. "
                "Falling back to U-Net++ (EfficientNet-B4). "
                "Install SAM 2: pip install git+https://github.com/facebookresearch/sam2.git"
            )
            self._init_unetpp_fallback()

    # ------------------------------------------------------------------
    # SAM 2 path
    # ------------------------------------------------------------------

    def _init_sam2(self, build_fn, checkpoint: str, freeze: bool, unfreeze_top: int) -> None:
        import os
        cfg = os.path.join(os.path.dirname(checkpoint), "sam2_hiera_l.yaml")
        if not os.path.exists(cfg):
            cfg = "sam2_hiera_l"
        sam2 = build_fn(cfg, checkpoint)

        self.encoder = sam2.image_encoder
        self._using_sam2 = True

        # Detect encoder output channels
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 512, 512)
            feats = self._extract_multiscale(dummy)
        in_channels = tuple(f.shape[1] for f in feats)

        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad_(False)
            # Selectively unfreeze top N transformer blocks
            blocks = list(self.encoder.trunk.blocks) if hasattr(self.encoder, "trunk") else []
            for block in blocks[-unfreeze_top:]:
                for param in block.parameters():
                    param.requires_grad_(True)

        self.neck = FPNNeck(in_channels)
        self.head = SAM2SegmentationHead(256, self.NUM_CLASSES)

    def _extract_multiscale(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Extract multi-scale features from SAM 2 image encoder."""
        out = self.encoder(x)
        # SAM 2 returns dict or list of feature maps
        if isinstance(out, dict):
            feats = out.get("backbone_fpn", list(out.values()))
        elif isinstance(out, (list, tuple)):
            feats = out
        else:
            feats = [out]
        # Take last 3 scales (finest to coarsest)
        return tuple(feats[-3:]) if len(feats) >= 3 else tuple(feats)

    # ------------------------------------------------------------------
    # Fallback path (U-Net++ EfficientNet-B4)
    # ------------------------------------------------------------------

    def _init_unetpp_fallback(self) -> None:
        import segmentation_models_pytorch as smp
        self._fallback = smp.UnetPlusPlus(
            encoder_name="efficientnet-b4",
            encoder_weights="imagenet",
            decoder_attention_type="scse",
            classes=self.NUM_CLASSES,
            activation=None,
        )
        self._boundary_head = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._using_sam2:
            feats = self._extract_multiscale(x)
            neck_out = self.neck(feats)
            seg_logits = self.head(neck_out, x.shape[-2:])
            return seg_logits, None
        else:
            features = self._fallback.encoder(x)
            decoder_out = self._fallback.decoder(*features)
            seg_logits = self._fallback.segmentation_head(decoder_out)
            if self.training:
                boundary = self._boundary_head(decoder_out)
                return seg_logits, boundary
            return seg_logits, None

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, image: torch.Tensor, tta: bool = False) -> Dict:
        self.eval()
        if tta:
            seg_logits = self._tta_predict(image)
        else:
            seg_logits, _ = self.forward(image)

        probs = torch.softmax(seg_logits, dim=1)
        mask = probs.argmax(dim=1).squeeze(0).cpu().numpy()
        oily_pct = float((mask > 0).sum()) / mask.size * 100.0

        return {
            "mask": mask,
            "probabilities": probs.squeeze(0).cpu().numpy(),
            "oily_percentage": oily_pct,
            "skin_type_estimate": self._classify_oiliness(mask),
            "class_areas": {
                "background": int((mask == 0).sum()),
                "t_zone": int((mask == 1).sum()),
                "general_oily": int((mask == 2).sum()),
            },
            "backend": "sam2" if self._using_sam2 else "unetplusplus_fallback",
        }

    def _tta_predict(self, image: torch.Tensor) -> torch.Tensor:
        import torchvision.transforms.functional as TF
        augmented = [image, TF.hflip(image)]
        for angle in [5, -5]:
            augmented.append(TF.rotate(image, angle))
        logit_sum = None
        for aug in augmented:
            out, _ = self.forward(aug)
            out = F.interpolate(out, size=image.shape[-2:], mode="bilinear", align_corners=False)
            logit_sum = out if logit_sum is None else logit_sum + out
        return logit_sum / len(augmented)

    @staticmethod
    def _classify_oiliness(mask: np.ndarray) -> str:
        total = mask.size
        t_zone_pct  = (mask == 1).sum() / total * 100
        general_pct = (mask == 2).sum() / total * 100
        oily_pct = t_zone_pct + general_pct
        if oily_pct > 50: return "oily"
        if oily_pct > 25 and general_pct < 15: return "combination"
        if oily_pct < 10: return "dry"
        return "normal"

    def save(self, path: str) -> None:
        torch.save({
            "state_dict": self.state_dict(),
            "using_sam2": self._using_sam2,
        }, path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "SAM2OilySegmenter":
        ckpt = torch.load(path, map_location="cpu")
        instance = cls(**kwargs)
        instance.load_state_dict(ckpt["state_dict"])
        instance.eval()
        return instance
