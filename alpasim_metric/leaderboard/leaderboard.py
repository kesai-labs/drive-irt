"""Aggregate per-seed ranking runs onto a chess-Elo scale."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype

_ELO_LOW = 1000.0
_ELO_HIGH = 1600.0
_RANK_LO_QUANTILE = 0.025
_RANK_HI_QUANTILE = 0.975


@beartype
def _fit_affine(
    x: jt.Float[npt.NDArray, " K"],
    y: jt.Float[npt.NDArray, " K"],
) -> tuple[float, float]:
    """LSQ-fit ``y ≈ a * x + b``; returns ``(a, b)``."""
    a, b = np.polyfit(x, y, deg=1)
    return float(a), float(b)


@beartype
def _anchor_affine(
    theta_low: float, theta_high: float, elo_low: float, elo_high: float
) -> tuple[float, float]:
    """Affine sending ``theta_low → elo_low`` and ``theta_high → elo_high``."""
    a = (elo_high - elo_low) / (theta_high - theta_low)
    b = elo_low - a * theta_low
    return a, b


@beartype
def _find_seed_dirs(directory: Path) -> list[Path]:
    """Subdirectories of ``directory`` containing ranking.csv + item_params.csv.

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
def _aggregate(
    frames: list[pd.DataFrame],
    id_col: str,
    value_col: str,
    std_col: str,
    anchor_affine: tuple[float, float],
) -> pd.DataFrame:
    """Map each seed onto the anchor seed's scale, then aggregate per id.

    Per-seed affine: anchor seed uses the supplied ``anchor_affine`` directly;
    every other seed is LSQ-fit so its ``value_col`` aligns with the anchor's
    scaled values on the common ids. Posterior std (when present) scales by
    ``|a|``. Total std combines mean posterior variance with between-seed
    variance via the law of total variance. Per-seed ranks (1 = highest
    value) feed a 2.5 / 97.5 percentile rank CI, and the point rank is read
    off the mean. The output is sorted highest-value-first, which means
    best-first for subject scores and hardest-first for item difficulties.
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
        a_k, b_k = _fit_affine(vals_k[common_mask], target)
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
    total_std = np.sqrt(mean_post_var + between_var)

    rank_matrix = np.full_like(value_matrix, np.nan)
    for j in range(value_matrix.shape[1]):
        col = value_matrix[:, j]
        present = ~np.isnan(col)
        if present.sum() == 0:
            continue
        rank_matrix[present, j] = np.argsort(np.argsort(-col[present])) + 1

    rank_lo = np.nanquantile(rank_matrix, _RANK_LO_QUANTILE, axis=1)
    rank_hi = np.nanquantile(rank_matrix, _RANK_HI_QUANTILE, axis=1)
    point_rank = np.argsort(np.argsort(-mean_value)) + 1

    return (
        pd.DataFrame(
            {
                id_col: scaled[id_col].to_numpy(),
                value_col: mean_value,
                f"{value_col}_std": total_std,
                "rank": point_rank,
                "rank_lo_95": rank_lo,
                "rank_hi_95": rank_hi,
            }
        )
        .sort_values("rank")
        .reset_index(drop=True)
    )


@dataclass
class Leaderboard:
    """Per-seed ability/difficulty estimates aligned to a single scale.

    Subjects sit on a chess-Elo scale: two anchor subjects in the first seed
    pin the range to ``(1000, 1600)``; every other seed is LSQ-aligned to the
    anchor seed. Items are LSQ-aligned to the anchor seed's difficulty scale
    without chess pinning. Both tables report mean, std (posterior plus
    between-seed combined via the law of total variance), point rank, and a
    rank percentile CI taken from per-seed ranks (`docs/preliminary/
    07_ranking_uncertainty_quantification.md`, "Seeds as rank replicates").

    Attributes:
        subjects: ``subject_id, score, score_std, rank, rank_lo_95,
            rank_hi_95``; sorted best-first.
        items: ``item_id, difficulty, difficulty_std, rank, rank_lo_95,
            rank_hi_95``; sorted hardest-first.
        n_seeds: Number of seed runs aggregated.
        anchor_low: subject_id pinned to 1000 in the anchor seed.
        anchor_high: subject_id pinned to 1600 in the anchor seed.
    """

    subjects: pd.DataFrame
    items: pd.DataFrame
    n_seeds: int
    anchor_low: str
    anchor_high: str

    @classmethod
    @beartype
    def from_directory(
        cls,
        directory: str | Path,
        anchor_low: str,
        anchor_high: str,
    ) -> Leaderboard:
        """Build a Leaderboard from a directory of per-seed Hydra runs.

        Each immediate subdirectory of ``directory`` must hold ``ranking.csv``
        and ``item_params.csv`` written by ``RankingResult.save``. Subdirs are
        sorted by integer name when possible (Hydra job ids are integer-like)
        and otherwise lexicographically; the first becomes the anchor seed.

        Args:
            directory: Path containing per-seed subdirectories.
            anchor_low: subject_id whose anchor-seed score maps to 1000.
            anchor_high: subject_id whose anchor-seed score maps to 1600.

        Returns:
            Aggregated Leaderboard.
        """
        directory = Path(directory)
        seed_dirs = _find_seed_dirs(directory)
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
        if theta_high == theta_low:
            raise ValueError(
                "anchor_low and anchor_high have identical scores in anchor seed",
            )
        a0_subj, b0_subj = _anchor_affine(theta_low, theta_high, _ELO_LOW, _ELO_HIGH)

        subjects = _aggregate(
            frames=subj_frames,
            id_col="subject_id",
            value_col="score",
            std_col="score_std",
            anchor_affine=(a0_subj, b0_subj),
        )
        items = _aggregate(
            frames=item_frames,
            id_col="item_id",
            value_col="difficulty",
            std_col="difficulty_std",
            anchor_affine=(1.0, 0.0),
        )

        return cls(
            subjects=subjects,
            items=items,
            n_seeds=len(seed_dirs),
            anchor_low=anchor_low,
            anchor_high=anchor_high,
        )


@beartype
def help() -> None:
    """Print a short usage guide for the leaderboard module."""
    print(
        """alpasim_metric.leaderboard
==========================

Aggregate a directory of per-seed ranking runs into a single leaderboard
on a chess-Elo scale.

Inputs
------
A directory whose immediate subdirectories each contain:
  - ranking.csv      (subject_id, score, score_std?)
  - item_params.csv  (item_id, difficulty, difficulty_std?)
written by RankingResult.save (alpasim_metric/ranking_algorithms/
abstract_ranking_algorithm.py).

Pipeline
--------
1. Sort seed subdirectories (by integer name when possible). The first is
   the anchor seed.
2. Subjects: build an affine sending the anchor seed's anchor_low score to
   1000 and anchor_high score to 1600. Every other seed is LSQ-fit so its
   per-subject score aligns with the anchor seed's elo on common subjects.
3. Items: anchor seed passes through (identity); other seeds are LSQ-fit
   to the anchor seed's difficulties on common items. No chess pinning.
4. Posterior std scales by |a|. Total std =
   sqrt(mean posterior variance over seeds + between-seed variance).
5. Per-seed ranks feed a 95% rank CI; the point rank is taken from the
   mean. Subjects are returned best-first; items hardest-first.

Usage
-----
    from alpasim_metric.leaderboard import Leaderboard

    board = Leaderboard.from_directory(
        "outputs/experiments/01_1pl_prototype/seed_stability/seed_sweep",
        anchor_low="<subject_id mapped to 1000>",
        anchor_high="<subject_id mapped to 1600>",
    )
    board.subjects   # subject_id, score, score_std, rank, rank_lo_95, rank_hi_95
    board.items      # item_id, difficulty, difficulty_std, rank, rank_lo_95, rank_hi_95

Hydra
-----
    cfg = OmegaConf.load("alpasim_metric/configs/leaderboard.yaml")
    cfg.directory = "..."
    cfg.anchor_low = "..."
    cfg.anchor_high = "..."
    board = instantiate(cfg)
"""
    )
