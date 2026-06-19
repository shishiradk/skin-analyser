"""
Oily-region segmentation using U-Net++ with EfficientNet-B4 encoder.

Architecture choices:
- U-Net++ (nested skip connections) over plain U-Net for better feature reuse
- EfficientNet-B4 encoder: strong ImageNet features, compound scaling
- SCSE attention (Spatial + Channel Squeeze-and-Excitation) in every decoder block
- Combined Dice + Focal loss avoids class-imbalance collapse on background
- Boundary refinement head for crisp T-zone edges
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Dict, Tuple, Optional


class BoundaryRefinementHead(nn.Module):
    """Auxiliary head that predicts binary edge maps for sharper boundaries."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class OilyRegionSegmenter(nn.Module):
    """
    Three-class segmentation model for facial oiliness:
        0 = background / normal skin
        1 = T-zone (forehead + nose)
        2 = general oily region (cheeks, chin)

    Input:  (B, 3, 512, 512)  float32, ImageNet normalised
    Output: (B, 3, 512, 512)  logits  (apply softmax for probabilities)
    """

    NUM_CLASSES = 3
    CLASS_NAMES = ["background", "t_zone", "general_oily"]

    def __init__(
        self,
        encoder: str = "efficientnet-b4",
        encoder_weights: str = "imagenet",
        decoder_attention: str = "scse",
        decoder_channels: Tuple[int, ...] = (256, 128, 64, 32, 16),
    ) -> None:
        super().__init__()

        self.backbone = smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            decoder_attention_type=decoder_attention,
            decoder_channels=decoder_channels,
            classes=self.NUM_CLASSES,
            activation=None,  # raw logits; apply softmax externally
        )

        # Boundary head attached to the highest-res decoder feature (16 ch)
        self.boundary_head = BoundaryRefinementHead(decoder_channels[-1])

        self._init_boundary_head()

    def _init_boundary_head(self) -> None:
        for m in self.boundary_head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
            seg_logits:    (B, 3, H, W)
            boundary_logits: (B, 1, H, W)  or None during eval
        """
        features = self.backbone.encoder(x)
        decoder_out = self.backbone.decoder(*features)
        seg_logits = self.backbone.segmentation_head(decoder_out)

        if self.training:
            boundary_logits = self.boundary_head(decoder_out)
            return seg_logits, boundary_logits
        return seg_logits, None

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        tta: bool = False,
    ) -> Dict:
        """
        Args:
            image: (1, 3, H, W) normalised
            tta:   apply 5-augmentation TTA

        Returns:
            dict with mask, per-class probabilities, oily_percentage, classification
        """
        self.eval()
        if tta:
            seg_logits = self._tta_predict(image)
        else:
            seg_logits, _ = self.forward(image)

        probs = torch.softmax(seg_logits, dim=1)          # (1, 3, H, W)
        mask = probs.argmax(dim=1).squeeze(0).cpu().numpy()  # (H, W)

        oily_mask = (mask > 0)
        oily_pct = float(oily_mask.sum()) / oily_mask.size * 100.0

        skin_type = self._classify_oiliness(mask)

        return {
            "mask": mask,
            "probabilities": probs.squeeze(0).cpu().numpy(),
            "oily_percentage": oily_pct,
            "skin_type_estimate": skin_type,
            "class_areas": {
                "background": float((mask == 0).sum()),
                "t_zone": float((mask == 1).sum()),
                "general_oily": float((mask == 2).sum()),
            },
        }

    def _tta_predict(self, image: torch.Tensor) -> torch.Tensor:
        """Horizontal flip + 4 rotation TTA, averaged in logit space."""
        import torchvision.transforms.functional as TF

        augmented = [image]
        augmented.append(TF.hflip(image))
        for angle in [5, -5]:
            augmented.append(TF.rotate(image, angle))
        augmented.append(
            F.interpolate(image, scale_factor=0.9, mode="bilinear", align_corners=False)
        )

        logit_sum = None
        for aug in augmented:
            # Ensure all maps are the same spatial size
            out, _ = self.forward(aug)
            out_resized = F.interpolate(
                out, size=image.shape[-2:], mode="bilinear", align_corners=False
            )
            if logit_sum is None:
                logit_sum = out_resized
            else:
                logit_sum = logit_sum + out_resized

        return logit_sum / len(augmented)

    @staticmethod
    def _classify_oiliness(mask) -> str:
        import numpy as np
        total = mask.size
        t_zone_pct = float((mask == 1).sum()) / total * 100
        general_pct = float((mask == 2).sum()) / total * 100
        oily_pct = t_zone_pct + general_pct

        if oily_pct > 50:
            return "oily"
        if oily_pct > 25 and general_pct < 15:
            return "combination"
        if oily_pct < 10:
            return "dry"
        return "normal"

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, **kwargs) -> "OilyRegionSegmenter":
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model
