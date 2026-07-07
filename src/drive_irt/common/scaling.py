"""Least-squares affine alignment of IRT fits onto one common scale.

Independent fits (different seeds or resamples) land on arbitrary, shifted and
scaled versions of the same ranking, so their raw values aren't comparable. Each
fit is fit onto a single reference fit's scale before any spread is read off.
"""

from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd


def fit_affine(
    x: jt.Float[npt.NDArray, " K"],
    y: jt.Float[npt.NDArray, " K"],
) -> tuple[float, float]:
    """LSQ-fit y = a * x + b; returns (a, b)."""
    a, b = np.polyfit(x, y, deg=1)
    return float(a), float(b)


def anchor_affine(
    theta_low: float, theta_high: float, elo_low: float, elo_high: float
) -> tuple[float, float]:
    """Affine sending theta_low → elo_low and theta_high → elo_high."""
    a = (elo_high - elo_low) / (theta_high - theta_low)
    b = elo_low - a * theta_low
    return a, b


def apply_affine(
    values: jt.Float[npt.NDArray, " K"],
    affine: tuple[float, float],
) -> jt.Float[npt.NDArray, " K"]:
    """Apply an affine (a, b) elementwise: a * values + b."""
    a, b = affine
    return a * np.asarray(values, dtype=float) + b


def align_to_reference(
    frames: list[pd.DataFrame],
    id_col: str,
    value_col: str,
    reference_affine: tuple[float, float] = (1.0, 0.0),
) -> list[tuple[float, float]]:
    """Per-frame affine mapping each frame onto frames[0]'s scale.

    frames[0] is the reference (its affine is reference_affine); each
    other frame is LSQ-fit on its >= 2 ids shared with the reference. Returns one
    (a, b) per frame in order, result[0] == reference_affine.
    """
    a0, b0 = reference_affine
    affines: list[tuple[float, float]] = [(a0, b0)]
    reference = frames[0]
    ref_ids = reference[id_col].astype(str).to_numpy()
    ref_scaled = apply_affine(reference[value_col].to_numpy(dtype=float), (a0, b0))
    ref_lookup = dict(zip(ref_ids, ref_scaled))
    for k in range(1, len(frames)):
        df = frames[k]
        ids_k = df[id_col].astype(str).to_numpy()
        vals_k = df[value_col].to_numpy(dtype=float)
        common_mask = np.array([sid in ref_lookup for sid in ids_k])
        if common_mask.sum() < 2:
            raise ValueError(
                f"Frame {k}: fewer than 2 ids in common with the reference "
                f"frame; affine alignment needs at least two points",
            )
        target = np.array(
            [ref_lookup[sid] for sid in ids_k[common_mask]],
            dtype=float,
        )
        a_k, b_k = fit_affine(vals_k[common_mask], target)
        affines.append((a_k, b_k))
    return affines
