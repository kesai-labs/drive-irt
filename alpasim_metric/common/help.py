"""Miscellaneous helpers for alpasim_metric."""

from __future__ import annotations

import os
import random

import matplotlib as mpl
import numpy as np
import pyro
import seaborn as sns
import torch
from beartype import beartype


@beartype
def setup_plot_style() -> None:
    """Apply the project's matplotlib + seaborn plotting style.

    Configures seaborn (light grid, no top/right spines, gentle labels) and
    matplotlib rcParams (DPI, savefig defaults, TrueType embedding so PDFs are
    editable in Illustrator, font fallback chain). Call once at the top of any
    plotting notebook before drawing.
    """
    sns.set_theme(
        style="whitegrid",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Inter",
                "IBM Plex Sans",
                "Source Sans Pro",
                "DejaVu Sans",
            ],
            "font.monospace": [
                "JetBrains Mono",
                "IBM Plex Mono",
                "Fira Code",
                "DejaVu Sans Mono",
            ],
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "medium",
            "axes.titlesize": 12,
            "axes.titlepad": 14,
            "axes.titlecolor": "#1a1a1a",
            "axes.labelcolor": "#333333",
            "axes.labelsize": 10,
            "axes.labelpad": 8,
            "grid.color": "#ececec",
            "grid.linewidth": 0.7,
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "figure.titlesize": 13.5,
            "figure.titleweight": "medium",
        },
    )
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
        }
    )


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
    # torch.manual_seed already seeds CUDA generators lazily on all devices;
    # calling torch.cuda.manual_seed_all here would eagerly create a CUDA
    # context on every visible GPU, even for CPU-only runs.
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)

    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
