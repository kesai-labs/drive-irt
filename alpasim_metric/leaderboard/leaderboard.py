"""Aggregate per-seed ranking runs onto a chess-Elo scale."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import pandas as pd
from beartype import beartype

from alpasim_metric.leaderboard.help import (
    aggregate,
    anchor_affine,
    find_seed_dirs,
)


class Uncertainty(str, Enum):
    """Which variance components feed the std column."""

    POSTERIOR = "posterior"
    SEED = "seed"
    TOTAL = "total"


class RankSpreadMethod(str, Enum):
    """How rank_lo / rank_hi / rank_std are derived from (score, score_std)."""

    MONTE_CARLO = "monte_carlo"
    ANALYTIC = "analytic"


class Leaderboard:
    """Per-seed ranking runs aggregated onto a chess-Elo scale.

    The anchor seed (first sorted subdirectory of directory) pins
    anchor_low to elo_low and anchor_high to elo_high; every other seed
    is LSQ-aligned to it. Items are LSQ-aligned to the anchor seed's
    difficulties without chess pinning. `rank_lo` / `rank_hi` (the best
    and worst plausible position) are derived from each row's (mean,
    std) under `rank_spread_method`. The constructor stores the
    aggregated tables as `subjects` (subject_id, score, score_std, rank,
    rank_lo, rank_hi; best-first), `items` (item_id, difficulty,
    difficulty_std, rank, rank_lo, rank_hi; hardest-first), `n_seeds`,
    `anchor_low`, and `anchor_high`.
    """

    @beartype
    def __init__(
        self,
        directory: str | Path,
        anchor_low: str,
        anchor_high: str,
        elo_low: float,
        elo_high: float,
        rank_lo_quantile: float,
        rank_hi_quantile: float,
        uncertainty: Uncertainty | str,
        rank_spread_method: RankSpreadMethod | str,
        rank_spread_n_samples: int,
    ) -> None:
        """Build the leaderboard.

        Args:
            directory: Path containing per-seed subdirectories, each with
                ranking.csv and item_params.csv.
            anchor_low: subject_id whose anchor-seed score maps to elo_low.
            anchor_high: subject_id whose anchor-seed score maps to elo_high.
            elo_low: Anchor low value on the chess-Elo scale.
            elo_high: Anchor high value on the chess-Elo scale.
            rank_lo_quantile: Lower quantile for the rank CI.
            rank_hi_quantile: Upper quantile for the rank CI.
            uncertainty: Which variance feeds the std column. One of
                "posterior" (mean posterior variance), "seed" (between-seed
                variance), or "total" (both, via law of total variance).
            rank_spread_method: How rank_lo / rank_hi are derived from
                each row's (mean, std). "monte_carlo" samples
                N(mean, std**2) and ranks within draws; "analytic" uses
                the Gaussian-CDF pairwise win formula under independence.
            rank_spread_n_samples: MC draws per id (ignored when method
                is "analytic").
        """
        directory = Path(directory)
        uncertainty = Uncertainty(uncertainty).value
        rank_spread_method = RankSpreadMethod(rank_spread_method).value
        seed_dirs = find_seed_dirs(directory)
        if len(seed_dirs) == 0:
            raise FileNotFoundError(
                f"No subdirectories with ranking.csv + item_params.csv found "
                f"under {directory}",
            )

        subj_frames = [pd.read_csv(d / "ranking.csv") for d in seed_dirs]
        item_frames = [pd.read_csv(d / "item_params.csv") for d in seed_dirs]

        anchor_subj = subj_frames[0]
        sids = anchor_subj["subject_id"].astype(str)
        if anchor_low not in sids.values:
            raise KeyError(f"anchor_low={anchor_low!r} not in anchor seed ranking.csv")
        if anchor_high not in sids.values:
            raise KeyError(
                f"anchor_high={anchor_high!r} not in anchor seed ranking.csv"
            )
        theta_low = float(anchor_subj.loc[sids == anchor_low, "score"].iloc[0])
        theta_high = float(anchor_subj.loc[sids == anchor_high, "score"].iloc[0])
        theta_delta = theta_high - theta_low
        elo_delta = elo_high - elo_low
        if theta_delta == 0:
            raise ValueError(
                "anchor_low and anchor_high have identical scores in anchor seed",
            )
        if elo_delta == 0:
            raise ValueError(
                "elo_low and elo_high must be different to define a non-degenerate scale",
            )
        if theta_delta * elo_delta < 0:
            raise ValueError(
                "anchor mapping must be monotone: "
                f"theta_high - theta_low ({theta_delta}) and "
                f"elo_high - elo_low ({elo_delta}) must have the same sign"
            )
        a0_subj, b0_subj = anchor_affine(theta_low, theta_high, elo_low, elo_high)

        self.subjects = aggregate(
            frames=subj_frames,
            id_col="subject_id",
            value_col="score",
            std_col="score_std",
            anchor_affine=(a0_subj, b0_subj),
            rank_lo_quantile=rank_lo_quantile,
            rank_hi_quantile=rank_hi_quantile,
            uncertainty=uncertainty,
            rank_spread_method=rank_spread_method,
            rank_spread_n_samples=rank_spread_n_samples,
        )
        self.items = aggregate(
            frames=item_frames,
            id_col="item_id",
            value_col="difficulty",
            std_col="difficulty_std",
            anchor_affine=(1.0, 0.0),
            rank_lo_quantile=rank_lo_quantile,
            rank_hi_quantile=rank_hi_quantile,
            uncertainty=uncertainty,
            rank_spread_method=rank_spread_method,
            rank_spread_n_samples=rank_spread_n_samples,
        )
        self.n_seeds = len(seed_dirs)
        self.anchor_low = anchor_low
        self.anchor_high = anchor_high
