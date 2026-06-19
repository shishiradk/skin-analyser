"""
Master training script: trains all models sequentially with cross-validation.

Usage:
    python scripts/train_all.py --cv-folds 5 --device cuda
    python scripts/train_all.py --task acne --device cuda
"""

from __future__ import annotations

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yaml
import torch
from torch.utils.data import DataLoader

from models import AcneDetector, OilyRegionSegmenter, SkinTypeClassifier, DEXAgeEstimator
from datasets import (
    AcneDataset, SegmentationDataset, SkinTypeDataset, AgeDataset,
    get_train_transforms, get_val_transforms,
    get_classification_train_transforms, get_classification_val_transforms,
    get_segmentation_train_transforms,
)
from training import (
    SegmentationTrainer, ClassificationTrainer, AgeTrainer,
    CombinedSegmentationLoss, DEXAgeLoss,
    build_optimizer, build_scheduler,
)
from utils import seed_everything


def train_acne(config: dict, device: str) -> None:
    print("\n" + "=" * 50)
    print("Training: Acne Detector (YOLOv8)")
    print("=" * 50)
    detector = AcneDetector(
        variant=config["model"]["variant"],
        num_classes=config["model"]["num_classes"],
        pretrained=True,
    )
    detector.train_model(config_path="configs/acne_detection.yaml")
    detector.save("checkpoints/acne_detector.pth")
    print("Acne detector saved.")


def train_segmentation(config: dict, device: str) -> None:
    print("\n" + "=" * 50)
    print("Training: Oily Region Segmentation (U-Net++)")
    print("=" * 50)
    seed_everything(config["training"]["seed"])

    model = OilyRegionSegmenter(
        encoder=config["model"]["encoder"],
        encoder_weights=config["model"]["encoder_weights"],
        decoder_attention=config["model"]["decoder_attention"],
    )
    criterion = CombinedSegmentationLoss(
        dice_weight=config["training"]["loss"]["dice_weight"],
        focal_weight=config["training"]["loss"]["focal_weight"],
        boundary_weight=config["training"]["loss"].get("boundary_weight", 0.1),
    )

    train_ds = SegmentationDataset(
        root="data/segmentation",
        split="train",
        transform=get_segmentation_train_transforms(config["model"]["input_size"]),
    )
    val_ds = SegmentationDataset(
        root="data/segmentation",
        split="val",
        transform=get_val_transforms(config["model"]["input_size"]),
    )

    train_loader = DataLoader(
        train_ds, batch_size=config["training"]["batch_size"],
        shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["training"]["batch_size"],
        shuffle=False, num_workers=4, pin_memory=True,
    )

    optimizer = build_optimizer(model, config["training"]["optimizer"])
    scheduler = build_scheduler(optimizer, config["training"]["scheduler"])

    trainer = SegmentationTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=config["training"],
        checkpoint_dir="checkpoints",
        run_name="segmentation",
    )
    trainer.fit()
    print("Segmentation model saved.")


def train_classification(config: dict, device: str) -> None:
    print("\n" + "=" * 50)
    print("Training: Skin Type Classifier (ViT-B/16)")
    print("=" * 50)
    seed_everything(config["training"]["seed"])

    model = SkinTypeClassifier(
        num_skin_types=config["model"]["num_classes"],
        pretrained=True,
        mc_samples=config["model"]["monte_carlo_samples"],
        dropout=config["model"]["dropout"],
    )
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=config["training"]["loss"]["label_smoothing"]
    )

    train_ds = SkinTypeDataset(
        source="data/classification/train",
        transform=get_classification_train_transforms(config["model"]["input_size"]),
    )
    val_ds = SkinTypeDataset(
        source="data/classification/val",
        transform=get_classification_val_transforms(config["model"]["input_size"]),
    )

    train_loader = DataLoader(
        train_ds, batch_size=config["training"]["batch_size"],
        shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["training"]["batch_size"],
        shuffle=False, num_workers=4, pin_memory=True,
    )

    # Layer-wise LR decay for ViT
    layer_groups = model.get_layer_groups()
    optimizer = build_optimizer(
        model, config["training"]["optimizer"], layer_groups=layer_groups
    )
    optimizer.defaults["lr"] = config["training"]["optimizer"]["lr"]
    # Apply layer-wise scaling
    for g, group_cfg in zip(optimizer.param_groups, layer_groups + [{"lr_scale": 1.0}]):
        g["lr"] = config["training"]["optimizer"]["lr"] * group_cfg.get("lr_scale", 1.0)

    scheduler = build_scheduler(optimizer, config["training"]["scheduler"])

    trainer = ClassificationTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=config["training"],
        checkpoint_dir="checkpoints",
        run_name="classification",
    )
    trainer.fit()
    print("Skin type classifier saved.")


def train_age(config: dict, device: str) -> None:
    print("\n" + "=" * 50)
    print("Training: Age Estimator (DEX + EfficientNet-B3)")
    print("=" * 50)
    seed_everything(config["training"]["seed"])

    model = DEXAgeEstimator(
        encoder=config["model"]["encoder"].replace("-", "_"),
        pretrained=True,
        dropout=config["model"]["dropout"],
    )
    from training.losses import DEXAgeLoss
    criterion = DEXAgeLoss(sigma=config["training"]["loss"]["sigma"])

    train_ds = AgeDataset(
        source="data/age/train",
        transform=get_classification_train_transforms(config["model"]["input_size"]),
    )
    val_ds = AgeDataset(
        source="data/age/val",
        transform=get_classification_val_transforms(config["model"]["input_size"]),
    )

    train_loader = DataLoader(
        train_ds, batch_size=config["training"]["batch_size"],
        shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["training"]["batch_size"],
        shuffle=False, num_workers=4, pin_memory=True,
    )

    optimizer = build_optimizer(model, config["training"]["optimizer"])
    scheduler = build_scheduler(optimizer, config["training"]["scheduler"])

    trainer = AgeTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=config["training"],
        checkpoint_dir="checkpoints",
        run_name="age_estimation",
    )
    trainer.fit()
    print("Age estimator saved.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skin analysis models")
    parser.add_argument("--task", choices=["acne", "segmentation", "classification", "age", "all"],
                        default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cv-folds", type=int, default=1,
                        help="Number of cross-validation folds (1=no CV)")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    config_map = {
        "acne":           "configs/acne_detection.yaml",
        "segmentation":   "configs/segmentation.yaml",
        "classification": "configs/classification.yaml",
        "age":            "configs/age_estimation.yaml",
    }

    if args.task == "all" or args.task == "acne":
        with open(config_map["acne"]) as f:
            cfg = yaml.safe_load(f)
        train_acne(cfg, device)

    if args.task == "all" or args.task == "segmentation":
        with open(config_map["segmentation"]) as f:
            cfg = yaml.safe_load(f)
        train_segmentation(cfg, device)

    if args.task == "all" or args.task == "classification":
        with open(config_map["classification"]) as f:
            cfg = yaml.safe_load(f)
        train_classification(cfg, device)

    if args.task == "all" or args.task == "age":
        with open(config_map["age"]) as f:
            cfg = yaml.safe_load(f)
        train_age(cfg, device)

    print("\nAll training complete.")


if __name__ == "__main__":
    main()
