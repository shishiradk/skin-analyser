"""
Skin-aware augmentation pipeline using Albumentations.

Key design decisions:
- Hue/saturation limits are tighter than ImageNet defaults to preserve skin tone
  authenticity (extreme hue shifts create unrealistic skin colours)
- GaussNoise + ISONoise simulate real camera noise on skin
- RandomToneCurve simulates different lighting/monitor curves
- Perspective + ElasticTransform cover different shooting angles
- CutMix / Mosaic are handled at the batch level in trainer.py
"""

from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from typing import Callable, Optional, Tuple


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(
    image_size: int = 512,
    extra_augment: bool = True,
) -> A.Compose:
    """Full training augmentation pipeline for detection/segmentation tasks."""
    transforms = [
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT),

        # Geometric
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.2, rotate_limit=20,
            border_mode=cv2.BORDER_CONSTANT, p=0.7,
        ),
        A.HorizontalFlip(p=0.5),
        A.Perspective(scale=(0.02, 0.05), p=0.3),

        # Colour — skin-tone-aware limits
        A.OneOf([
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=1.0
            ),
            A.RGBShift(r_shift_limit=12, g_shift_limit=12, b_shift_limit=12, p=1.0),
            A.RandomBrightnessContrast(
                brightness_limit=0.3, contrast_limit=0.3, p=1.0
            ),
        ], p=0.9),

        A.RandomGamma(gamma_limit=(70, 130), p=0.4),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        A.RandomToneCurve(scale=0.1, p=0.3),

        # Lighting / quality degradation
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            A.MultiplicativeNoise(multiplier=(0.9, 1.1), elementwise=True, p=1.0),
        ], p=0.35),

        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.15),
    ]

    if extra_augment:
        transforms += [
            A.CoarseDropout(
                max_holes=4, max_height=32, max_width=32,
                fill_value=0, p=0.2,
            ),
            A.GridDropout(ratio=0.3, p=0.1),
        ]

    transforms += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format="coco", label_fields=["labels"], min_visibility=0.3
        ),
    )


def get_val_transforms(image_size: int = 512) -> A.Compose:
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="coco", label_fields=["labels"], min_visibility=0.3
        ),
    )


def get_classification_train_transforms(image_size: int = 224) -> A.Compose:
    """Augmentation for classification tasks (no bbox params needed)."""
    return A.Compose([
        A.RandomResizedCrop(image_size, image_size, scale=(0.7, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=1.0
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.25, contrast_limit=0.25, p=1.0
            ),
        ], p=0.85),
        A.RandomGamma(gamma_limit=(75, 125), p=0.4),
        A.GaussNoise(var_limit=(5.0, 30.0), p=0.25),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_classification_val_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose([
        A.Resize(int(image_size * 1.14), int(image_size * 1.14)),
        A.CenterCrop(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_segmentation_train_transforms(image_size: int = 512) -> A.Compose:
    """Augmentation for segmentation — bbox_params replaced by mask-aware params."""
    return A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.15, rotate_limit=15,
            border_mode=cv2.BORDER_CONSTANT, p=0.6,
        ),
        A.HorizontalFlip(p=0.5),
        A.ElasticTransform(alpha=80, sigma=80, alpha_affine=80, p=0.25),
        A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.15),
        A.OneOf([
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=15, p=1.0
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.25, contrast_limit=0.25, p=1.0
            ),
        ], p=0.8),
        A.GaussNoise(var_limit=(5.0, 30.0), p=0.25),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class SkinAwareAugmentation:
    """
    Stateful augmentation wrapper that tracks and logs augmentation statistics
    (useful for debugging imbalanced augmentation effects on rare skin tones).
    """

    def __init__(self, transform: A.Compose) -> None:
        self.transform = transform
        self._call_count = 0

    def __call__(self, image: np.ndarray, **kwargs) -> dict:
        self._call_count += 1
        result = self.transform(image=image, **kwargs)
        return result

    @property
    def call_count(self) -> int:
        return self._call_count
