# ── Best-performing models (recommended) ──────────────────────────────
from .rtdetr_acne        import RTDETRAcneDetector       # RT-DETR-L  (replaces YOLOv8)
from .sam2_segmentation  import SAM2OilySegmenter        # SAM 2      (replaces U-Net++)
from .dinov2_classifier  import DINOv2SkinClassifier     # DINOv2-L   (replaces ViT-B/16)
from .mivolo_age         import MiVOLOAgeEstimator       # MiVOLO     (replaces DEX)
from .dinov2_wrinkle     import DINOv2WrinkleDetector    # DINOv2-B   (replaces HED+ResNet34)

# ── Baseline models (kept for ablation / lighter deployments) ─────────
from .yolov8_acne        import AcneDetector
from .unet_segmentation  import OilyRegionSegmenter
from .vit_classifier     import SkinTypeClassifier
from .age_estimator      import DEXAgeEstimator
from .wrinkle_detector   import WrinkleDetector

__all__ = [
    # Best-performing (use these)
    "RTDETRAcneDetector",
    "SAM2OilySegmenter",
    "DINOv2SkinClassifier",
    "MiVOLOAgeEstimator",
    "DINOv2WrinkleDetector",
    # Baselines (ablation / fallback)
    "AcneDetector",
    "OilyRegionSegmenter",
    "SkinTypeClassifier",
    "DEXAgeEstimator",
    "WrinkleDetector",
]
