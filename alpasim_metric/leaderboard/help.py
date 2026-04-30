"""Helpers for the leaderboard module."""

from __future__ import annotations

from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype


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
def aggregate(
    frames: list[pd.DataFrame],
    id_col: str,
    value_col: str,
    std_col: str,
    anchor_affine: tuple[float, float],
    rank_lo_quantile: float,
    rank_hi_quantile: float,
    uncertainty: str,
) -> pd.DataFrame:
    """Align each seed onto the anchor seed's scale and aggregate per id.

    Anchor seed uses anchor_affine; other seeds LSQ-fit value_col onto the
    anchor's scaled values. Output std depends on `uncertainty`: "posterior"
    = sqrt(mean posterior variance), "seed" = sqrt(between-seed variance),
    "total" = sqrt(both). Output is sorted highest-first.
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

    rank_matrix = np.full_like(value_matrix, np.nan)
    for j in range(value_matrix.shape[1]):
        col = value_matrix[:, j]
        present = ~np.isnan(col)
        if present.sum() == 0:
            continue
        rank_matrix[present, j] = np.argsort(np.argsort(-col[present])) + 1

    rank_lo = np.nanquantile(rank_matrix, rank_lo_quantile, axis=1)
    rank_hi = np.nanquantile(rank_matrix, rank_hi_quantile, axis=1)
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
