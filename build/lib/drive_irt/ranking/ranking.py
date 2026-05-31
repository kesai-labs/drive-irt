from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

import pandas as pd

from drive_irt.irt import PosteriorSummary
from drive_irt.ranking.help import (
    aggregate,
    anchor_affine,
    find_seed_dirs,
    fit_per_seed_affines,
)


class Uncertainty(str, Enum):
    """Which variance components feed the std column."""

    POSTERIOR = "posterior"
    SEED = "seed"
    TOTAL = "total"


def _subject_frame(result: PosteriorSummary) -> pd.DataFrame:
    """Subject scores (+ optional std) as the frame `aggregate` consumes."""
    cols: dict[str, object] = {
        "subject_id": result.subject_ids,
        "score": result.scores,
    }
    if result.score_uncertainty is not None:
        cols["score_std"] = result.score_uncertainty
    return pd.DataFrame(cols)


def _item_frame(result: PosteriorSummary) -> pd.DataFrame:
    """Item difficulties (+ optional std) as the frame `aggregate` consumes."""
    cols: dict[str, object] = {
        "item_id": result.item_ids,
        "difficulty": result.difficulties,
    }
    if result.difficulty_uncertainty is not None:
        cols["difficulty_std"] = result.difficulty_uncertainty
    return pd.DataFrame(cols)


class Ranking:
    """Aggregate multiple IRT-fit results into a unified ELO scale.

    Ranks both subjects (by ability) and items (by difficulty): each gets a
    point estimate, a std column, and a rank band (rank / rank_lo / rank_hi).
    """

    def __init__(
        self,
        results: list[PosteriorSummary],
        anchor_low: str,
        anchor_high: str,
        elo_low: float = 1000.0,
        elo_high: float = 1600.0,
        rank_lo_quantile: float = 0.025,
        rank_hi_quantile: float = 0.975,
        uncertainty: Uncertainty | str = Uncertainty.TOTAL,
        rank_spread_n_samples: int = 1000,
    ) -> None:
        """Build the ranking.

        Args:
            results: One PosteriorSummary per seed. results[0] is the anchor seed,
                whose scale every other seed is affine-aligned onto. Must be
                non-empty.
            anchor_low: subject_id whose anchor-seed score maps to elo_low.
            anchor_high: subject_id whose anchor-seed score maps to elo_high.
            elo_low: Anchor low value on the chess-Elo scale.
            elo_high: Anchor high value on the chess-Elo scale.
            rank_lo_quantile: Lower quantile for the rank CI.
            rank_hi_quantile: Upper quantile for the rank CI.
            uncertainty: Variance feeding the std column: "posterior", "seed", or "total".
            rank_spread_n_samples: Monte-Carlo draws per id for the rank band.
        """
        uncertainty = Uncertainty(uncertainty).value
        if len(results) == 0:
            raise ValueError("results must contain at least one PosteriorSummary")

        subj_frames = [_subject_frame(r) for r in results]
        item_frames = [_item_frame(r) for r in results]

        anchor_subj = subj_frames[0]
        sids = anchor_subj["subject_id"].astype(str)
        if anchor_low not in sids.values:
            raise KeyError(f"anchor_low={anchor_low!r} not in anchor seed subjects")
        if anchor_high not in sids.values:
            raise KeyError(f"anchor_high={anchor_high!r} not in anchor seed subjects")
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

        # Abilities and difficulties live in the same logit space (P = σ(α·(θ-b))),
        # so the same per-seed affine that maps abilities onto the anchor scale
        # also maps difficulties. Fit once from subjects and reuse for items.
        per_seed_affines = fit_per_seed_affines(
            frames=subj_frames,
            id_col="subject_id",
            value_col="score",
            anchor_affine=(a0_subj, b0_subj),
        )

        self.subjects = aggregate(
            frames=subj_frames,
            id_col="subject_id",
            value_col="score",
            std_col="score_std",
            per_seed_affines=per_seed_affines,
            rank_lo_quantile=rank_lo_quantile,
            rank_hi_quantile=rank_hi_quantile,
            uncertainty=uncertainty,
            rank_spread_n_samples=rank_spread_n_samples,
        )
        self.items = aggregate(
            frames=item_frames,
            id_col="item_id",
            value_col="difficulty",
            std_col="difficulty_std",
            per_seed_affines=per_seed_affines,
            rank_lo_quantile=rank_lo_quantile,
            rank_hi_quantile=rank_hi_quantile,
            uncertainty=uncertainty,
            rank_spread_n_samples=rank_spread_n_samples,
        )
        self.n_seeds = len(results)
        self.anchor_low = anchor_low
        self.anchor_high = anchor_high

    def to_dict(self) -> dict:
        """Ranking as JSON-ready dicts: anchors plus subject and item tables.

        Subjects and items are lists of records with the aggregate columns
        (id, value, value_std, rank, rank_lo, rank_hi); NaNs become null.
        """
        return {
            "anchor_low": self.anchor_low,
            "anchor_high": self.anchor_high,
            "n_seeds": int(self.n_seeds),
            "subjects": json.loads(self.subjects.to_json(orient="records")),
            "items": json.loads(self.items.to_json(orient="records")),
        }

    def write(self, path: str | Path, meta: dict | None = None) -> Path:
        """Write the ranking to a JSON file.

        Args:
            path: Destination ``.json`` path; parent directories are created.
            meta: Optional dict merged at the top level (e.g. run settings,
                timestamps) alongside the ranking tables.

        Returns:
            The path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**(meta or {}), **self.to_dict()}
        path.write_text(json.dumps(payload, indent=2))
        return path

    @classmethod
    def from_directory(cls, directory: str | Path, **kwargs: object) -> Ranking:
        """Build a Ranking from a directory of per-seed PosteriorSummary subdirs.

        Each subdir must hold ranking.csv + item_params.csv (as written by
        PosteriorSummary.save); they are loaded in seed order via PosteriorSummary.load and
        passed to __init__. All other arguments are forwarded unchanged.

        Args:
            directory: Path with per-seed subdirs, each holding ranking.csv and
                item_params.csv.
            **kwargs: The remaining __init__ arguments (anchor_low, anchor_high,
                elo_low, elo_high, ...).

        Returns:
            The Ranking built from the loaded per-seed results.
        """
        seed_dirs = find_seed_dirs(Path(directory))
        if len(seed_dirs) == 0:
            raise FileNotFoundError(
                f"No subdirectories with ranking.csv + item_params.csv found "
                f"under {directory}",
            )
        results = [PosteriorSummary.load(d) for d in seed_dirs]
        return cls(results, **kwargs)  # type: ignore[arg-type]
