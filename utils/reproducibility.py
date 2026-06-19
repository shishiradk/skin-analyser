"""Reproducibility utilities."""

from __future__ import annotations

import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set all RNG seeds for full reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_deterministic(benchmark: bool = False) -> None:
    """
    Force deterministic CUDA operations.
    benchmark=False: slower but bit-exact results across runs.
    benchmark=True:  faster for fixed input sizes (non-deterministic).
    """
    torch.backends.cudnn.deterministic = not benchmark
    torch.backends.cudnn.benchmark = benchmark
    torch.use_deterministic_algorithms(True, warn_only=True)
