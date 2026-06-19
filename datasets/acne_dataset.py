"""
COCO-format dataset for acne/lesion detection.

Supports:
- ACNE04 dataset (direct COCO JSON)
- Custom annotated datasets
- On-the-fly class rebalancing via weighted sampling
- Hard-negative mining integration
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

LESION_CLASS_IDS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}  # COCO id → internal id
SEVERITY_WEIGHTS = {0: 1.0, 1: 1.2, 2: 1.5, 3: 2.5, 4: 3.0}  # rare = higher weight


class AcneDataset(Dataset):
    """
    Dataset for acne lesion detection in COCO annotation format.

    Directory layout expected:
        root/
          images/     *.jpg
          annotations/instances.json   (COCO format)
    """

    def __init__(
        self,
        root: str,
        split: str = "train",          # train | val | test
        transform: Optional[Callable] = None,
        max_images: Optional[int] = None,
        filter_empty: bool = False,    # remove images with no annotations
        min_bbox_area: int = 25,       # pixels² — drop tiny noise boxes
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.min_bbox_area = min_bbox_area

        ann_file = self.root / "annotations" / f"instances_{split}.json"
        if not ann_file.exists():
            # Fallback: single annotation file
            ann_file = self.root / "annotations" / "instances.json"

        with open(ann_file) as f:
            coco = json.load(f)

        self.images = coco["images"]
        if filter_empty:
            ann_img_ids = {a["image_id"] for a in coco["annotations"]}
            self.images = [img for img in self.images if img["id"] in ann_img_ids]

        if max_images:
            self.images = self.images[:max_images]

        # Build image_id → annotations index
        self._ann_index: Dict[int, List[Dict]] = {}
        for ann in coco["annotations"]:
            self._ann_index.setdefault(ann["image_id"], []).append(ann)

        self.img_dir = self.root / "images" / split
        if not self.img_dir.exists():
            self.img_dir = self.root / "images"

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        img_info = self.images[idx]
        img_path = self.img_dir / img_info["file_name"]

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        anns = self._ann_index.get(img_info["id"], [])
        bboxes, labels = self._parse_annotations(anns, image.shape)

        if self.transform:
            result = self.transform(image=image, bboxes=bboxes, labels=labels)
            image = result["image"]
            bboxes = result["bboxes"]
            labels = result["labels"]

        target = {
            "boxes": torch.tensor(bboxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
            "image_id": torch.tensor([img_info["id"]]),
        }
        return image, target

    def _parse_annotations(
        self, anns: List[Dict], img_shape: Tuple
    ) -> Tuple[List, List]:
        H, W = img_shape[:2]
        bboxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w * h < self.min_bbox_area:
                continue
            # Clip to image bounds
            x = max(0.0, float(x))
            y = max(0.0, float(y))
            w = min(float(w), W - x)
            h = min(float(h), H - y)
            if w <= 0 or h <= 0:
                continue
            cat_id = ann["category_id"]
            internal_id = LESION_CLASS_IDS.get(cat_id, cat_id - 1)
            bboxes.append([x, y, w, h])  # COCO format (x,y,w,h)
            labels.append(internal_id)
        return bboxes, labels

    def get_weighted_sampler(self) -> WeightedRandomSampler:
        """
        Build a sampler that upweights images containing rare lesion types
        (nodules, cysts) to address class imbalance.
        """
        sample_weights = []
        for img_info in self.images:
            anns = self._ann_index.get(img_info["id"], [])
            if not anns:
                sample_weights.append(0.5)
                continue
            weight = max(
                SEVERITY_WEIGHTS.get(
                    LESION_CLASS_IDS.get(a["category_id"], 0), 1.0
                )
                for a in anns
            )
            sample_weights.append(weight)

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

    def class_statistics(self) -> Dict[str, int]:
        """Count annotations per class for imbalance analysis."""
        counts: Dict[int, int] = {}
        for anns in self._ann_index.values():
            for ann in anns:
                cid = LESION_CLASS_IDS.get(ann["category_id"], 0)
                counts[cid] = counts.get(cid, 0) + 1
        class_names = ["comedone", "papule", "pustule", "nodule", "cyst"]
        return {class_names[k]: v for k, v in sorted(counts.items())}

    @staticmethod
    def collate_fn(
        batch: List[Tuple[torch.Tensor, Dict]]
    ) -> Tuple[torch.Tensor, List[Dict]]:
        """Custom collate to handle variable-length annotation lists."""
        images, targets = zip(*batch)
        return torch.stack(images, 0), list(targets)
