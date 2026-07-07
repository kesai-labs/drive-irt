"""Ensemble-only helpers: seed-dir discovery, variance decomposition, rank bands."""

from __future__ import annotations

import warnings
from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd


def find_seed_dirs(directory: Path) -> list[Path]:
    """Subdirs of directory holding ranking.csv + item_params.csv, seed-sorted."""
    candidates = [
        d
        for d in directory.iterdir()
        if d.is_dir()
        and (d / "ranking.csv").exists()
        and (d / "item_params.csv").exists()
    ]
    try:
        candidates.sort(key=lambda d: int(d.name))
    except ValueError:
        candidates.sort(key=lambda d: d.name)
    return candidates


def rank_stats_monte_carlo(
    mean_value: jt.Float[npt.NDArray, " N"],
    std: jt.Float[npt.NDArray, " N"],
    n_samples: int,
    rank_lo_quantile: float,
    rank_hi_quantile: float,
    seed: int = 0,
) -> tuple[jt.Float[npt.NDArray, " N"], jt.Float[npt.NDArray, " N"]]:
    """Per-id (rank_lo, rank_hi) band from N(mean, std**2) draws (1 = best)."""
    rng = np.random.default_rng(seed)
    n = len(mean_value)
    samples = rng.normal(
        loc=mean_value[:, None], scale=std[:, None], size=(n, n_samples)
    )
    ranks = np.argsort(np.argsort(-samples, axis=0), axis=0) + 1
    rank_lo = np.quantile(ranks, rank_lo_quantile, axis=1)
    rank_hi = np.quantile(ranks, rank_hi_quantile, axis=1)
    return rank_lo, rank_hi


def _per_seed_ranks(
    value_matrix: jt.Float[npt.NDArray, "N K"],
) -> jt.Float[npt.NDArray, "N K"]:
    """Rank of each id within each seed column (1 = best), NaN where absent."""
    order = np.argsort(
        np.argsort(-np.nan_to_num(value_matrix, nan=-np.inf), axis=0), axis=0
    )
    ranks = (order + 1).astype(float)
    ranks[np.isnan(value_matrix)] = np.nan
    return ranks


def aggregate(
    frames: list[pd.DataFrame],
    id_col: str,
    value_col: str,
    std_col: str,
    per_seed_affines: list[tuple[float, float]],
    rank_lo_quantile: float,
    rank_hi_quantile: float,
    uncertainty: str,
    rank_spread_n_samples: int,
) -> pd.DataFrame:
    """Align seeds, aggregate per id, return the table sorted best-first.

    Columns: id, value, value_std, rank, rank_lo, rank_hi, and rank_spread —
    the observed max-minus-min rank of each id across the seeds.
    """
    if len(per_seed_affines) != len(frames):
        raise ValueError(
            f"per_seed_affines must have one entry per frame; got "
            f"{len(per_seed_affines)} affines for {len(frames)} frames",
        )

    scaled: pd.DataFrame | None = None
    post_std: pd.DataFrame | None = None
    for k, (df, (a_k, b_k)) in enumerate(zip(frames, per_seed_affines)):
        ids_k = df[id_col].astype(str).to_numpy()
        vals_k = df[value_col].to_numpy(dtype=float)
        seed_scaled = pd.DataFrame({id_col: ids_k, f"_seed_{k}": vals_k * a_k + b_k})
        seed_std = (
            df[std_col].to_numpy(dtype=float) * abs(a_k)
            if std_col in df.columns
            else np.full(len(df), np.nan)
        )
        seed_std_df = pd.DataFrame({id_col: ids_k, f"_seed_{k}": seed_std})
        if scaled is None:
            scaled = seed_scaled
            post_std = seed_std_df
        else:
            scaled = scaled.merge(seed_scaled, on=id_col, how="outer")
            post_std = post_std.merge(seed_std_df, on=id_col, how="outer")

    seed_cols = [c for c in scaled.columns if c.startswith("_seed_")]
    value_matrix = scaled[seed_cols].to_numpy(dtype=float)
    std_matrix = post_std[seed_cols].to_numpy(dtype=float)

    mean_value = np.nanmean(value_matrix, axis=1)
    between_var = np.nanvar(value_matrix, axis=1, ddof=0)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_post_var = np.nanmean(std_matrix**2, axis=1)
    # Baselines without a posterior std (e.g. Average) leave only the seed term.
    mean_post_var = np.where(np.isnan(mean_post_var), 0.0, mean_post_var)
    if uncertainty == "posterior":
        std = np.sqrt(mean_post_var)
    elif uncertainty == "seed":
        std = np.sqrt(between_var)
    elif uncertainty == "total":
        std = np.sqrt(mean_post_var + between_var)
    else:
        raise ValueError(
            f"uncertainty={uncertainty!r} must be 'posterior', 'seed', or 'total'",
        )

    seed_ranks = _per_seed_ranks(value_matrix)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rank_spread = np.nanmax(seed_ranks, axis=1) - np.nanmin(seed_ranks, axis=1)

    rank_lo, rank_hi = rank_stats_monte_carlo(
        mean_value=mean_value,
        std=std,
        n_samples=rank_spread_n_samples,
        rank_lo_quantile=rank_lo_quantile,
        rank_hi_quantile=rank_hi_quantile,
    )
    point_rank = np.argsort(np.argsort(-mean_value)) + 1

    return (
        pd.DataFrame(
            {
                id_col: scaled[id_col].to_numpy(),
                value_col: mean_value,
                f"{value_col}_std": std,
                "rank": point_rank,
                "rank_lo": rank_lo,
                "rank_hi": rank_hi,
                "rank_spread": rank_spread,
            }
        )
        .sort_values("rank")
        .reset_index(drop=True)
    )
