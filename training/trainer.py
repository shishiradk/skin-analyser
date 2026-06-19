"""
Generic trainer and task-specific subclasses.

Features:
- Mixed-precision training (torch.cuda.amp)
- Gradient accumulation + gradient clipping
- Exponential Moving Average (EMA) for stable late-training predictions
- Early stopping with patience on primary metric
- Checkpoint saving (best + last)
- WandB integration (disabled if not installed)
- Reproducible seeding
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EMA:
    """Exponential Moving Average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.9998) -> None:
        self.decay = decay
        self.shadow = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                self.shadow[name].mul_(self.decay).add_(
                    param.data, alpha=1.0 - self.decay
                )

    def apply(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module, original_params: Dict) -> None:
        for name, param in model.named_parameters():
            if name in original_params:
                param.data.copy_(original_params[name])


class EarlyStopping:
    def __init__(
        self,
        patience: int = 15,
        mode: str = "max",
        min_delta: float = 1e-5,
    ) -> None:
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = -math.inf if mode == "max" else math.inf
        self.counter = 0
        self.should_stop = False

    def __call__(self, metric: float) -> bool:
        improved = (
            (self.mode == "max" and metric > self.best + self.min_delta)
            or (self.mode == "min" and metric < self.best - self.min_delta)
        )
        if improved:
            self.best = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class Trainer:
    """
    Generic training loop.

    Subclasses override:
        - train_step(batch) → Dict[str, float]  (loss components)
        - val_step(batch)   → Dict[str, float]
        - compute_metric(outputs, targets) → float  (primary metric)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cuda",
        config: Optional[Dict] = None,
        checkpoint_dir: str = "checkpoints",
        use_wandb: bool = False,
        run_name: Optional[str] = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(device)
        self.config = config or {}
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training hyper-params from config
        self.epochs = self.config.get("epochs", 100)
        self.grad_accum = self.config.get("gradient_accumulation", 1)
        self.grad_clip = self.config.get("gradient_clipping", 1.0)
        self.mixed_precision = self.config.get("mixed_precision", True)
        self.seed = self.config.get("seed", 42)

        seed_everything(self.seed)

        self.scaler = GradScaler(enabled=self.mixed_precision)

        # EMA
        ema_cfg = self.config.get("ema", {})
        if ema_cfg.get("enabled", False):
            self.ema = EMA(model, decay=ema_cfg.get("decay", 0.9998))
        else:
            self.ema = None

        # Early stopping
        es_cfg = self.config.get("early_stopping", {})
        self.early_stopper = EarlyStopping(
            patience=es_cfg.get("patience", 15),
            mode=es_cfg.get("mode", "max"),
        )
        self.primary_metric = es_cfg.get("metric", "val_loss")

        self.history: Dict[str, List] = {
            "train_loss": [], "val_loss": [], "lr": []
        }

        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(project="skin-analyser", name=run_name, config=config)

    # ------------------------------------------------------------------
    # Override these in subclasses
    # ------------------------------------------------------------------

    def train_step(self, batch: Any) -> Dict[str, float]:
        raise NotImplementedError

    def val_step(self, batch: Any) -> Dict[str, float]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    def fit(self) -> Dict[str, List]:
        best_metric = -math.inf
        best_weights_path = self.checkpoint_dir / "best_model.pth"

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            train_metrics = self._run_epoch(epoch, phase="train")
            val_metrics = self._run_epoch(epoch, phase="val")

            elapsed = time.time() - t0
            lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_metrics.get("loss", 0.0))
            self.history["val_loss"].append(val_metrics.get("loss", 0.0))
            self.history["lr"].append(lr)

            primary = val_metrics.get(self.primary_metric, val_metrics.get("loss", 0.0))

            # Save checkpoint
            if primary > best_metric:
                best_metric = primary
                self._save_checkpoint(best_weights_path, epoch, val_metrics)

            self._save_checkpoint(
                self.checkpoint_dir / "last_model.pth", epoch, val_metrics
            )

            # Logging
            log_str = (
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"train_loss={train_metrics.get('loss', 0.0):.4f} | "
                f"val_loss={val_metrics.get('loss', 0.0):.4f} | "
                f"lr={lr:.2e} | {elapsed:.1f}s"
            )
            print(log_str)

            if self.use_wandb:
                wandb.log({
                    "epoch": epoch,
                    **{f"train/{k}": v for k, v in train_metrics.items()},
                    **{f"val/{k}": v for k, v in val_metrics.items()},
                    "lr": lr,
                })

            # LR scheduler step
            if hasattr(self.scheduler, "step"):
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    self.scheduler.step(primary)
                else:
                    self.scheduler.step()

            # Early stopping
            if self.early_stopper(primary):
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        if self.use_wandb:
            wandb.finish()

        return self.history

    def _run_epoch(self, epoch: int, phase: str) -> Dict[str, float]:
        loader = self.train_loader if phase == "train" else self.val_loader
        self.model.train(phase == "train")

        total_metrics: Dict[str, float] = {}
        self.optimizer.zero_grad()

        pbar = tqdm(loader, desc=f"{phase.capitalize()} {epoch}", leave=False)
        for step, batch in enumerate(pbar):
            if phase == "train":
                with autocast(enabled=self.mixed_precision):
                    metrics = self.train_step(batch)

                loss = torch.tensor(metrics["loss"])
                self.scaler.scale(loss / self.grad_accum).backward()

                if (step + 1) % self.grad_accum == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    if self.ema:
                        self.ema.update(self.model)
            else:
                with torch.no_grad():
                    metrics = self.val_step(batch)

            for k, v in metrics.items():
                total_metrics[k] = total_metrics.get(k, 0.0) + float(v)

            pbar.set_postfix({k: f"{v / (step + 1):.4f}" for k, v in total_metrics.items()})

        n = len(loader)
        return {k: v / n for k, v in total_metrics.items()}

    def _save_checkpoint(
        self, path: Path, epoch: int, metrics: Dict
    ) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }
        if self.ema:
            state["ema_shadow"] = self.ema.shadow
        torch.save(state, path)

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.ema and "ema_shadow" in ckpt:
            self.ema.shadow = ckpt["ema_shadow"]
        return ckpt["epoch"]


# ---------------------------------------------------------------------------
# Task-specific trainers
# ---------------------------------------------------------------------------

class SegmentationTrainer(Trainer):
    """Trainer for U-Net++ segmentation model."""

    def train_step(self, batch: Tuple) -> Dict[str, float]:
        images, masks = batch
        images = images.to(self.device)
        masks = masks.to(self.device)

        seg_logits, boundary_logits = self.model(images)
        loss_dict = self.criterion(seg_logits, masks, boundary_logits, None)

        return {
            "loss": loss_dict["total"].item(),
            "dice": loss_dict["dice"].item(),
            "focal": loss_dict["focal"].item(),
            "boundary": loss_dict["boundary"].item(),
        }

    def val_step(self, batch: Tuple) -> Dict[str, float]:
        images, masks = batch
        images = images.to(self.device)
        masks = masks.to(self.device)

        seg_logits, _ = self.model(images)
        loss_dict = self.criterion(seg_logits, masks)

        # Inline IoU for monitoring
        preds = seg_logits.argmax(dim=1)
        iou = self._compute_iou(preds, masks)

        return {
            "loss": loss_dict["total"].item(),
            "IoU": iou,
        }

    @staticmethod
    def _compute_iou(preds: torch.Tensor, targets: torch.Tensor) -> float:
        num_classes = 3
        iou_list = []
        for c in range(num_classes):
            pred_c = (preds == c)
            gt_c = (targets == c)
            intersection = (pred_c & gt_c).sum().item()
            union = (pred_c | gt_c).sum().item()
            if union == 0:
                continue
            iou_list.append(intersection / union)
        return float(np.mean(iou_list)) if iou_list else 0.0


class ClassificationTrainer(Trainer):
    """Trainer for ViT skin-type classifier."""

    def train_step(self, batch: Tuple) -> Dict[str, float]:
        images, labels = batch
        images = images.to(self.device)
        labels = labels.to(self.device)

        outputs = self.model(images)
        loss = self.criterion(outputs["skin_type_logits"], labels)

        acc = (outputs["skin_type_logits"].argmax(dim=1) == labels).float().mean()
        return {"loss": loss.item(), "accuracy": acc.item()}

    def val_step(self, batch: Tuple) -> Dict[str, float]:
        images, labels = batch
        images = images.to(self.device)
        labels = labels.to(self.device)

        outputs = self.model(images)
        loss = self.criterion(outputs["skin_type_logits"], labels)
        acc = (outputs["skin_type_logits"].argmax(dim=1) == labels).float().mean()
        return {"loss": loss.item(), "accuracy": acc.item()}


class AgeTrainer(Trainer):
    """Trainer for DEX age estimator."""

    def train_step(self, batch: Tuple) -> Dict[str, float]:
        images, ages = batch
        images = images.to(self.device)
        ages = ages.to(self.device)

        age_probs = self.model(images)
        loss = self.criterion(age_probs, ages)

        age_range = torch.arange(101, device=self.device).float()
        pred_ages = (age_probs * age_range).sum(dim=-1)
        mae = (pred_ages - ages.float()).abs().mean()

        return {"loss": loss.item(), "MAE": mae.item()}

    def val_step(self, batch: Tuple) -> Dict[str, float]:
        images, ages = batch
        images = images.to(self.device)
        ages = ages.to(self.device)

        age_probs = self.model(images)
        loss = self.criterion(age_probs, ages)

        age_range = torch.arange(101, device=self.device).float()
        pred_ages = (age_probs * age_range).sum(dim=-1)
        mae = (pred_ages - ages.float()).abs().mean()
        cs5 = ((pred_ages - ages.float()).abs() <= 5).float().mean()

        return {"loss": loss.item(), "MAE": mae.item(), "CS@5": cs5.item()}
