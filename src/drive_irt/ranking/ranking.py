from __future__ import annotations

from enum import Enum
from pathlib import Path

import pandas as pd

from drive_irt.ranking.help import (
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


class Ranking:
    """Per-seed ranking runs aggregated onto a chess-Elo scale.

    The anchor seed pins anchor_low/anchor_high to elo_low/elo_high and every other seed
    is LSQ-aligned to it. Exposes `subjects` (best-first) and `items` (hardest-first)
    tables plus `n_seeds`, `anchor_low`, and `anchor_high`.
    """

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
        """Build the ranking.

        Args:
            directory: Path with per-seed subdirs, each holding ranking.csv and item_params.csv.
            anchor_low: subject_id whose anchor-seed score maps to elo_low.
            anchor_high: subject_id whose anchor-seed score maps to elo_high.
            elo_low: Anchor low value on the chess-Elo scale.
            elo_high: Anchor high value on the chess-Elo scale.
            rank_lo_quantile: Lower quantile for the rank CI.
            rank_hi_quantile: Upper quantile for the rank CI.
            uncertainty: Variance feeding the std column: "posterior", "seed", or "total".
            rank_spread_method: rank_lo/rank_hi method: "monte_carlo" or "analytic".
            rank_spread_n_samples: MC draws per id (ignored for "analytic").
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
