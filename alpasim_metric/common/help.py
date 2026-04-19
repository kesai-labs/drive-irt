"""Miscellaneous helpers for alpasim_metric."""

from __future__ import annotations

import os
import random

import numpy as np
import pyro
import torch
from beartype import beartype


@beartype
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed all RNGs and configure torch for maximum determinism.

    Seeds Python's ``random``, NumPy, PyTorch (CPU + CUDA), and Pyro so that
    downstream training runs are reproducible. When ``deterministic`` is True,
    also forces cuDNN into deterministic mode, disables its benchmark
    autotuner, sets ``CUBLAS_WORKSPACE_CONFIG`` for deterministic cuBLAS GEMMs,
    and enables PyTorch's deterministic algorithms — at the cost of some
    performance.

    Args:
        seed: Random seed shared across all RNGs.
        deterministic: Enable cuDNN and PyTorch deterministic algorithms.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pyro.set_rng_seed(seed)

    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
