"""
Optimizer and scheduler factory.

Supports layer-wise LR decay (critical for ViT fine-tuning) and warmup
schedulers that are not available natively in PyTorch.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.optim import AdamW, SGD, Adam
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    ReduceLROnPlateau,
    OneCycleLR,
)
from typing import Any, Dict, List, Optional


def build_optimizer(
    model: nn.Module,
    config: Dict[str, Any],
    layer_groups: Optional[List[Dict]] = None,
) -> torch.optim.Optimizer:
    """
    Build an optimizer from a config dict.

    Args:
        model: model whose parameters to optimise
        config: dict with keys: name, lr, weight_decay, [betas], [momentum]
        layer_groups: optional list of dicts {params, lr_scale} for layer-wise decay.
                      If provided, base LR is scaled per group.

    Returns:
        Configured optimizer
    """
    base_lr = float(config.get("lr", 1e-4))
    wd = float(config.get("weight_decay", 1e-4))
    name = config.get("name", "AdamW").lower()

    if layer_groups is not None:
        # Layer-wise LR decay (for ViT fine-tuning)
        param_groups = []
        for group in layer_groups:
            lr = base_lr * group.get("lr_scale", 1.0)
            param_groups.append({
                "params": [p for p in group["params"] if p.requires_grad],
                "lr": lr,
                "weight_decay": wd,
            })
    else:
        # Standard: separate decay / no-decay groups (bias + LN → no decay)
        decay_params, no_decay_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "bias" in n or "norm" in n.lower() or "bn" in n.lower():
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        param_groups = [
            {"params": decay_params,    "weight_decay": wd,  "lr": base_lr},
            {"params": no_decay_params, "weight_decay": 0.0, "lr": base_lr},
        ]

    if name == "adamw":
        betas = tuple(config.get("betas", [0.9, 0.999]))
        optimizer = AdamW(param_groups, lr=base_lr, betas=betas)
    elif name == "adam":
        optimizer = Adam(param_groups, lr=base_lr)
    elif name == "sgd":
        momentum = float(config.get("momentum", 0.9))
        optimizer = SGD(param_groups, lr=base_lr, momentum=momentum, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {name}")

    return optimizer


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Dict[str, Any],
    num_training_steps: Optional[int] = None,
) -> Any:
    """
    Build a learning-rate scheduler.

    Args:
        optimizer: the optimizer to wrap
        config: dict with 'name' and scheduler-specific kwargs
        num_training_steps: required for OneCycleLR

    Returns:
        scheduler instance
    """
    name = config.get("name", "CosineAnnealingLR").lower().replace(" ", "").replace("-", "")

    if name == "cosineannealinglr":
        return CosineAnnealingLR(
            optimizer,
            T_max=config.get("T_max", 100),
            eta_min=float(config.get("eta_min", 1e-7)),
        )
    elif name == "cosineannealingwarmrestarts":
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.get("T_0", 10),
            T_mult=config.get("T_mult", 2),
            eta_min=float(config.get("eta_min", 1e-7)),
        )
    elif name == "reducelronplateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=config.get("mode", "min"),
            patience=config.get("patience", 10),
            factor=float(config.get("factor", 0.5)),
            min_lr=float(config.get("min_lr", 1e-7)),
        )
    elif name == "onecyclelr":
        assert num_training_steps is not None, "OneCycleLR needs num_training_steps"
        return OneCycleLR(
            optimizer,
            max_lr=[g["lr"] for g in optimizer.param_groups],
            total_steps=num_training_steps,
            pct_start=config.get("pct_start", 0.1),
            anneal_strategy="cos",
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")


class LinearWarmupWrapper:
    """
    Wraps any scheduler and applies linear LR warmup for the first `warmup_steps`.
    Compatible with PyTorch schedulers via step() convention.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler,
        warmup_steps: int,
        base_lrs: Optional[List[float]] = None,
    ) -> None:
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_steps = warmup_steps
        self.current_step = 0
        self.base_lrs = base_lrs or [g["lr"] for g in optimizer.param_groups]

    def step(self, metrics=None) -> None:
        self.current_step += 1
        if self.current_step <= self.warmup_steps:
            scale = self.current_step / max(self.warmup_steps, 1)
            for g, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                g["lr"] = base_lr * scale
        else:
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(metrics)
            else:
                self.scheduler.step()

    def get_last_lr(self) -> List[float]:
        return [g["lr"] for g in self.optimizer.param_groups]
