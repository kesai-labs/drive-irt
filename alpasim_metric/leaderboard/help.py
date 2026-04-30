"""Helpers for the leaderboard module."""

from __future__ import annotations

from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype
from scipy.stats import norm


@beartype
def fit_affine(
    x: jt.Float[npt.NDArray, " K"],
    y: jt.Float[npt.NDArray, " K"],
) -> tuple[float, float]:
    """LSQ-fit y = a * x + b; returns (a, b)."""
    a, b = np.polyfit(x, y, deg=1)
    return float(a), float(b)


@beartype
def anchor_affine(
    theta_low: float, theta_high: float, elo_low: float, elo_high: float
) -> tuple[float, float]:
    """Affine sending theta_low → elo_low and theta_high → elo_high."""
    a = (elo_high - elo_low) / (theta_high - theta_low)
    b = elo_low - a * theta_low
    return a, b


@beartype
def find_seed_dirs(directory: Path) -> list[Path]:
    """Subdirectories of directory containing ranking.csv + item_params.csv.

    Sorted by integer name when every dir parses as int (Hydra job ids), else
    lexicographic.
    """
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


@beartype
def rank_stats_monte_carlo(
    mean_value: jt.Float[npt.NDArray, " N"],
    std: jt.Float[npt.NDArray, " N"],
    n_samples: int,
    rank_lo_quantile: float,
    rank_hi_quantile: float,
    seed: int = 0,
) -> tuple[jt.Float[npt.NDArray, " N"], jt.Float[npt.NDArray, " N"]]:
    """Per-id rank band via MC sampling from N(mean, std**2).

    For each MC draw, every id is ranked descending (1 = best). Returns
    (rank_lo, rank_hi): the rank_lo_quantile / rank_hi_quantile of each
    id's rank distribution across samples. rank_lo is the best position
    the id plausibly holds; rank_hi is the worst.
    """
    rng = np.random.default_rng(seed)
    n = len(mean_value)
    samples = rng.normal(
        loc=mean_value[:, None], scale=std[:, None], size=(n, n_samples)
    )
    ranks = np.argsort(np.argsort(-samples, axis=0), axis=0) + 1
    rank_lo = np.quantile(ranks, rank_lo_quantile, axis=1)
    rank_hi = np.quantile(ranks, rank_hi_quantile, axis=1)
    return rank_lo, rank_hi


@beartype
def rank_stats_analytic(
    mean_value: jt.Float[npt.NDArray, " N"],
    std: jt.Float[npt.NDArray, " N"],
    rank_lo_quantile: float,
    rank_hi_quantile: float,
) -> tuple[jt.Float[npt.NDArray, " N"], jt.Float[npt.NDArray, " N"]]:
    """Gaussian-CDF rank band under independence.

    Treats each id's score as N(mean, std**2). Pairwise win probability
    P(theta_j > theta_i) = Phi((mu_j - mu_i) / sqrt(sigma_i^2 + sigma_j^2)).
    Rank of i = 1 + sum_{j != i} Bernoulli(p_ij), so under independence
    expected_rank_i = 1 + sum p_ij and var_i = sum p_ij * (1 - p_ij). The
    rank lo/hi is read off a Gaussian with that mean and std.
    """
    diff = mean_value[None, :] - mean_value[:, None]
    var_sum = std[:, None] ** 2 + std[None, :] ** 2
    se = np.sqrt(var_sum)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(se > 0, norm.cdf(diff / se), (diff > 0).astype(float))
    np.fill_diagonal(p, 0.0)
    expected_rank = 1.0 + p.sum(axis=1)
    rank_std = np.sqrt((p * (1.0 - p)).sum(axis=1))
    z_lo = norm.ppf(rank_lo_quantile)
    z_hi = norm.ppf(rank_hi_quantile)
    rank_lo = expected_rank + z_lo * rank_std
    rank_hi = expected_rank + z_hi * rank_std
    return rank_lo, rank_hi


@beartype
def aggregate(
    frames: list[pd.DataFrame],
    id_col: str,
    value_col: str,
    std_col: str,
    anchor_affine: tuple[float, float],
    rank_lo_quantile: float,
    rank_hi_quantile: float,
    uncertainty: str,
    rank_spread_method: str,
    rank_spread_n_samples: int,
) -> pd.DataFrame:
    """Align each seed onto the anchor seed's scale and aggregate per id.

    Anchor seed uses anchor_affine; other seeds LSQ-fit value_col onto the
    anchor's scaled values. Output std depends on `uncertainty`: "posterior"
    = sqrt(mean posterior variance), "seed" = sqrt(between-seed variance),
    "total" = sqrt(both). Rank lo/hi/std/spread are derived from the
    aggregated (mean, std) via the chosen `rank_spread_method`
    ("monte_carlo" or "analytic"). Output is sorted highest-first.
    """
    a0, b0 = anchor_affine
    anchor = frames[0]
    anchor_ids = anchor[id_col].astype(str)
    has_std_anchor = std_col in anchor.columns

    scaled = pd.DataFrame(
        {
            id_col: anchor_ids,
            "_seed_0": anchor[value_col].to_numpy(dtype=float) * a0 + b0,
        }
    )
    post_std = pd.DataFrame(
        {
            id_col: anchor_ids,
            "_seed_0": (
                anchor[std_col].to_numpy(dtype=float) * abs(a0)
                if has_std_anchor
                else np.full(len(anchor), np.nan)
            ),
        }
    )

    anchor_lookup = dict(zip(anchor_ids, scaled["_seed_0"].to_numpy()))
    for k in range(1, len(frames)):
        df = frames[k]
        ids_k = df[id_col].astype(str).to_numpy()
        vals_k = df[value_col].to_numpy(dtype=float)
        common_mask = np.array([sid in anchor_lookup for sid in ids_k])
        if common_mask.sum() < 2:
            raise ValueError(
                f"Seed {k}: fewer than 2 ids in common with the anchor seed; "
                f"affine alignment needs at least two points",
            )
        target = np.array(
            [anchor_lookup[sid] for sid in ids_k[common_mask]],
            dtype=float,
        )
        a_k, b_k = fit_affine(vals_k[common_mask], target)
        scaled = scaled.merge(
            pd.DataFrame({id_col: ids_k, f"_seed_{k}": vals_k * a_k + b_k}),
            on=id_col,
            how="outer",
        )
        seed_std = (
            df[std_col].to_numpy(dtype=float) * abs(a_k)
            if std_col in df.columns
            else np.full(len(df), np.nan)
        )
        post_std = post_std.merge(
            pd.DataFrame({id_col: ids_k, f"_seed_{k}": seed_std}),
            on=id_col,
            how="outer",
        )

    seed_cols = [c for c in scaled.columns if c.startswith("_seed_")]
    value_matrix = scaled[seed_cols].to_numpy(dtype=float)
    std_matrix = post_std[seed_cols].to_numpy(dtype=float)

    mean_value = np.nanmean(value_matrix, axis=1)
    between_var = np.nanvar(value_matrix, axis=1, ddof=0)
    with np.errstate(invalid="ignore"):
        mean_post_var = np.nanmean(std_matrix**2, axis=1)
    # Algorithms without posterior std contribute zero to the total: the
    # between-seed term still carries seed-induced uncertainty.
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

    if rank_spread_method == "monte_carlo":
        rank_lo, rank_hi = rank_stats_monte_carlo(
            mean_value=mean_value,
            std=std,
            n_samples=rank_spread_n_samples,
            rank_lo_quantile=rank_lo_quantile,
            rank_hi_quantile=rank_hi_quantile,
        )
    elif rank_spread_method == "analytic":
        rank_lo, rank_hi = rank_stats_analytic(
            mean_value=mean_value,
            std=std,
            rank_lo_quantile=rank_lo_quantile,
            rank_hi_quantile=rank_hi_quantile,
        )
    else:
        raise ValueError(
            f"rank_spread_method={rank_spread_method!r} must be "
            f"'monte_carlo' or 'analytic'",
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
            }
        )
        .sort_values("rank")
        .reset_index(drop=True)
    )
