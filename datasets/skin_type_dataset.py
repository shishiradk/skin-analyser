"""
Datasets for skin type classification, age estimation, and segmentation.

Supported source datasets:
- Fitzpatrick17k     → skin type / condition classification
- UTKFace / MORPH    → age estimation
- CelebAMask-HQ      → segmentation ground truth
- Custom collected   → all tasks
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


SKIN_TYPE_TO_IDX = {"normal": 0, "dry": 1, "oily": 2, "combination": 3}
IDX_TO_SKIN_TYPE = {v: k for k, v in SKIN_TYPE_TO_IDX.items()}


class SkinTypeDataset(Dataset):
    """
    Classification dataset for skin type labels.

    Expects a CSV with columns:
        image_path, skin_type, fitzpatrick_type (optional)

    Or a directory structure:
        root/normal/  root/dry/  root/oily/  root/combination/
    """

    def __init__(
        self,
        source: str,                      # path to CSV or directory
        transform: Optional[Callable] = None,
        use_fitzpatrick_weight: bool = True,
    ) -> None:
        self.transform = transform
        self.samples: List[Dict] = []

        source_path = Path(source)
        if source_path.is_file() and source_path.suffix == ".csv":
            self._load_from_csv(source_path)
        elif source_path.is_dir():
            self._load_from_directory(source_path)
        else:
            raise ValueError(f"Source must be a CSV file or directory: {source}")

        self.use_fitzpatrick_weight = use_fitzpatrick_weight

    def _load_from_csv(self, csv_path: Path) -> None:
        df = pd.read_csv(csv_path)
        required = {"image_path", "skin_type"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV must contain columns: {required}")

        for _, row in df.iterrows():
            label = SKIN_TYPE_TO_IDX.get(str(row["skin_type"]).lower())
            if label is None:
                continue
            self.samples.append({
                "image_path": str(row["image_path"]),
                "label": label,
                "fitzpatrick": int(row.get("fitzpatrick_type", 0)),
            })

    def _load_from_directory(self, root: Path) -> None:
        for class_name, class_idx in SKIN_TYPE_TO_IDX.items():
            class_dir = root / class_name
            if not class_dir.exists():
                continue
            for img_file in class_dir.glob("*.jpg"):
                self.samples.append({
                    "image_path": str(img_file),
                    "label": class_idx,
                    "fitzpatrick": 0,
                })
            for img_file in class_dir.glob("*.png"):
                self.samples.append({
                    "image_path": str(img_file),
                    "label": class_idx,
                    "fitzpatrick": 0,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        image = cv2.imread(sample["image_path"])
        if image is None:
            raise FileNotFoundError(sample["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, sample["label"]

    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for s in self.samples:
            name = IDX_TO_SKIN_TYPE[s["label"]]
            counts[name] = counts.get(name, 0) + 1
        return counts

    def compute_class_weights(self) -> torch.Tensor:
        """Inverse-frequency class weights for CrossEntropyLoss."""
        counts = [0] * len(SKIN_TYPE_TO_IDX)
        for s in self.samples:
            counts[s["label"]] += 1
        total = sum(counts)
        weights = [total / (len(counts) * max(c, 1)) for c in counts]
        return torch.tensor(weights, dtype=torch.float32)

    def fitzpatrick_distribution(self) -> Dict[int, int]:
        dist: Dict[int, int] = {}
        for s in self.samples:
            fitz = s["fitzpatrick"]
            dist[fitz] = dist.get(fitz, 0) + 1
        return dict(sorted(dist.items()))


class AgeDataset(Dataset):
    """
    Age estimation dataset.

    Supports UTKFace filename convention: [age]_[gender]_[race]_[datetime].jpg
    Or a CSV with columns: image_path, age
    """

    MIN_AGE = 18
    MAX_AGE = 100

    def __init__(
        self,
        source: str,
        transform: Optional[Callable] = None,
        utk_format: bool = False,
    ) -> None:
        self.transform = transform
        self.samples: List[Dict] = []

        source_path = Path(source)
        if source_path.is_file() and source_path.suffix == ".csv":
            self._load_from_csv(source_path)
        elif source_path.is_dir() and utk_format:
            self._load_utk_format(source_path)
        elif source_path.is_dir():
            self._load_from_directory(source_path)
        else:
            raise ValueError(f"Unknown source format: {source}")

    def _load_from_csv(self, csv_path: Path) -> None:
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            age = int(row["age"])
            if not (self.MIN_AGE <= age <= self.MAX_AGE):
                continue
            self.samples.append({
                "image_path": str(row["image_path"]),
                "age": age,
            })

    def _load_utk_format(self, directory: Path) -> None:
        """UTKFace: [age]_[gender]_[race]_*.jpg"""
        for img_path in directory.glob("*.jpg"):
            parts = img_path.stem.split("_")
            if len(parts) < 1:
                continue
            try:
                age = int(parts[0])
            except ValueError:
                continue
            if not (self.MIN_AGE <= age <= self.MAX_AGE):
                continue
            self.samples.append({
                "image_path": str(img_path),
                "age": age,
            })

    def _load_from_directory(self, directory: Path) -> None:
        ann_file = directory / "annotations.json"
        if ann_file.exists():
            with open(ann_file) as f:
                data = json.load(f)
            for entry in data:
                age = int(entry["age"])
                if self.MIN_AGE <= age <= self.MAX_AGE:
                    self.samples.append({
                        "image_path": str(directory / entry["filename"]),
                        "age": age,
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        image = cv2.imread(sample["image_path"])
        if image is None:
            raise FileNotFoundError(sample["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, sample["age"]

    def age_distribution(self) -> Dict[str, int]:
        bins = {"18-24": 0, "25-34": 0, "35-44": 0, "45-54": 0,
                "55-64": 0, "65+": 0}
        for s in self.samples:
            age = s["age"]
            if age < 25:
                bins["18-24"] += 1
            elif age < 35:
                bins["25-34"] += 1
            elif age < 45:
                bins["35-44"] += 1
            elif age < 55:
                bins["45-54"] += 1
            elif age < 65:
                bins["55-64"] += 1
            else:
                bins["65+"] += 1
        return bins


class SegmentationDataset(Dataset):
    """
    Binary/multi-class segmentation dataset for oily region masks.

    Expected structure:
        root/images/  *.jpg
        root/masks/   *_mask.png   (uint8, class indices 0-2)
    """

    NUM_CLASSES = 3

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        mask_suffix: str = "_mask.png",
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.mask_suffix = mask_suffix

        img_dir = self.root / "images" / split
        if not img_dir.exists():
            img_dir = self.root / "images"

        mask_dir = self.root / "masks" / split
        if not mask_dir.exists():
            mask_dir = self.root / "masks"

        self.samples = []
        for img_path in sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            mask_path = mask_dir / f"{stem}{mask_suffix}"
            if mask_path.exists():
                self.samples.append({
                    "image": str(img_path),
                    "mask": str(mask_path),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        image = cv2.imread(s["image"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(s["mask"], cv2.IMREAD_GRAYSCALE)  # class indices

        if self.transform:
            result = self.transform(image=image, mask=mask)
            image = result["image"]
            mask = result["mask"]

        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()

        return image, mask

    def pixel_class_frequencies(self) -> Dict[int, float]:
        """Compute pixel-level class frequencies for loss weighting."""
        counts = np.zeros(self.NUM_CLASSES, dtype=np.float64)
        for s in self.samples:
            mask = cv2.imread(s["mask"], cv2.IMREAD_GRAYSCALE)
            for c in range(self.NUM_CLASSES):
                counts[c] += (mask == c).sum()
        total = counts.sum()
        return {c: float(counts[c] / total) for c in range(self.NUM_CLASSES)}
