"""
Evaluate all trained models on their respective test sets.

Usage:
    python scripts/evaluate_all.py --checkpoint-dir checkpoints/ --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader

from models import AcneDetector, OilyRegionSegmenter, SkinTypeClassifier, DEXAgeEstimator
from datasets import (
    AcneDataset, SegmentationDataset, SkinTypeDataset, AgeDataset,
    get_val_transforms, get_classification_val_transforms,
)
from evaluation import Evaluator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints/")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-dir", default="results/eval/")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    evaluator = Evaluator(device=device, save_dir=args.save_dir)
    all_results = {}

    # --- Acne detection ---
    try:
        det_model = AcneDetector.load(f"{args.checkpoint_dir}/acne_detector.pth")
        test_ds = AcneDataset("data/acne", split="test", transform=get_val_transforms(640))
        loader = DataLoader(test_ds, batch_size=8, collate_fn=AcneDataset.collate_fn)
        all_results["detection"] = evaluator.evaluate_detection(det_model, loader)
        print("Detection evaluation complete.")
    except Exception as e:
        print(f"Detection eval failed: {e}")

    # --- Segmentation ---
    try:
        seg_model = OilyRegionSegmenter.load(f"{args.checkpoint_dir}/segmentation.pth")
        test_ds = SegmentationDataset("data/segmentation", split="test",
                                       transform=get_val_transforms(512))
        loader = DataLoader(test_ds, batch_size=4)
        all_results["segmentation"] = evaluator.evaluate_segmentation(seg_model, loader)
        print("Segmentation evaluation complete.")
    except Exception as e:
        print(f"Segmentation eval failed: {e}")

    # --- Classification ---
    try:
        cls_model = SkinTypeClassifier.load(f"{args.checkpoint_dir}/skin_classifier.pth")
        test_ds = SkinTypeDataset("data/classification/test",
                                   transform=get_classification_val_transforms(224))
        loader = DataLoader(test_ds, batch_size=32)
        all_results["classification"] = evaluator.evaluate_classification(
            cls_model, loader,
            class_names=["normal", "dry", "oily", "combination"]
        )
        print("Classification evaluation complete.")
    except Exception as e:
        print(f"Classification eval failed: {e}")

    # --- Age estimation ---
    try:
        age_model = DEXAgeEstimator.load(f"{args.checkpoint_dir}/age_estimator.pth")
        test_ds = AgeDataset("data/age/test",
                              transform=get_classification_val_transforms(224))
        loader = DataLoader(test_ds, batch_size=32)
        all_results["age"] = evaluator.evaluate_age(age_model, loader)
        print("Age evaluation complete.")
    except Exception as e:
        print(f"Age eval failed: {e}")

    # Print full report
    print("\n" + evaluator.full_report(all_results))

    # Save combined
    import pathlib
    pathlib.Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{args.save_dir}/all_metrics.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll metrics saved to {args.save_dir}/all_metrics.json")


if __name__ == "__main__":
    main()
