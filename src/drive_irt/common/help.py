from __future__ import annotations

import os
import random

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch; optionally force torch into deterministic mode.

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

    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def binarize_response_matrix(
    response_matrix: jt.Float[npt.NDArray, "S N"],
    threshold: float | None = None,
    n_candidates: int = 101,
) -> jt.Float[npt.NDArray, "S N"]:
    """Binarize a continuous response matrix at a pass/fail threshold.

    Cells with ``score >= threshold`` become ``1`` and the rest ``0``. When
    ``threshold`` is ``None`` it is auto-selected as the cut maximizing the mean
    per-item Bernoulli entropy (the most informative pass/fail split for IRT),
    swept over ``n_candidates`` cuts across the observed score range. ``NaN``
    (missing) cells pass through.

    Args:
        response_matrix: Continuous scores in ``[0, 1]``, shape ``(S, N)``; ``NaN`` is missing.
        threshold: Cut applied as ``score >= threshold``; ``None`` auto-selects it.
        n_candidates: Number of candidate cuts in the auto-selection sweep.

    Returns:
        A ``float32`` matrix in ``{0, 1}``, ``NaN`` where the input was ``NaN``.
    """
    observed = ~np.isnan(response_matrix)
    finite = response_matrix[observed]
    assert ((finite >= 0.0) & (finite <= 1.0)).all(), (
        "response_matrix entries must lie in [0, 1] or be NaN (missing)"
    )

    if threshold is None:
        # Auto-select the cut maximizing the mean per-item Bernoulli entropy:
        # p_n is the item pass rate over observed cells, and 0 log 0 := 0.
        taus = np.linspace(
            float(finite.min()), float(finite.max()), n_candidates, dtype=np.float32
        )
        threshold, best_entropy = float(taus[0]), -np.inf
        for tau in taus:
            p = np.nanmean(np.where(observed, response_matrix >= tau, np.nan), axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
            entropy = float(np.nan_to_num(h, nan=0.0).mean())
            if entropy > best_entropy:
                threshold, best_entropy = float(tau), entropy

    return np.where(observed, response_matrix >= threshold, np.nan).astype(np.float32)
