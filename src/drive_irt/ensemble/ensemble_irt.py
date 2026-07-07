"""Unify many IRT fits onto one Elo scale and report cross-seed rank stability."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pandas as pd

from drive_irt.common.scaling import align_to_reference
from drive_irt.common.self_test import BaseSelfTestReport
from drive_irt.elo_scale import EloScale
from drive_irt.ensemble.help import aggregate, find_seed_dirs
from drive_irt.irt import PosteriorSummary


class Uncertainty(str, Enum):
    """Which variance components feed the std column."""

    POSTERIOR = "posterior"
    SEED = "seed"
    TOTAL = "total"


@dataclass
class AxisStability:
    """Cross-seed rank stability for one axis (subjects or items).

    Attributes:
        n: total ids on the axis.
        n_stable: ids whose rank never changes across seeds (rank_spread == 0).
        mean_spread: average max-minus-min rank across seeds.
        max_spread: worst max-minus-min rank across seeds.
        movers: (id, rank, rank_spread) for the least stable ids, worst first.
    """

    n: int
    n_stable: int
    mean_spread: float
    max_spread: int
    movers: list[tuple[str, int, int]] = field(default_factory=list)


@dataclass
class EnsembleReport(BaseSelfTestReport):
    """Cross-seed rank-stability report; str renders a readable block."""

    n_seeds: int
    subjects: AxisStability
    items: AxisStability

    def verdict(self) -> str:
        """One-line read of how stable the ranking is across seeds."""
        frac_stable = (self.subjects.n_stable + self.items.n_stable) / max(
            self.subjects.n + self.items.n, 1
        )
        if frac_stable >= 0.95:
            return "strong — ranks barely move across seeds"
        if frac_stable >= 0.8:
            return "adequate — a few ids shift rank between seeds"
        return "weak — many ids change rank across seeds"

    def __str__(self) -> str:
        lines = [f"Rank spread across {self.n_seeds} seeds (max - min rank)"]
        for label, axis in (("subjects", self.subjects), ("items", self.items)):
            lines.append(
                f"  {label}: mean {axis.mean_spread:.2f}, max {axis.max_spread}, "
                f"stable (spread=0) {axis.n_stable}/{axis.n}"
            )
            for sid, rank, spread in axis.movers:
                lines.append(f"    {sid}: rank {rank} (±{spread} across seeds)")
        lines.append(f"  Verdict: {self.verdict()}")
        return "\n".join(lines)


def _subject_frame(result: PosteriorSummary) -> pd.DataFrame:
    cols: dict[str, object] = {
        "subject_id": result.subject_ids,
        "score": result.scores,
    }
    if result.score_uncertainty is not None:
        cols["score_std"] = result.score_uncertainty
    return pd.DataFrame(cols)


def _item_frame(result: PosteriorSummary) -> pd.DataFrame:
    cols: dict[str, object] = {
        "item_id": result.item_ids,
        "difficulty": result.difficulties,
    }
    if result.difficulty_uncertainty is not None:
        cols["difficulty_std"] = result.difficulty_uncertainty
    return pd.DataFrame(cols)


class EnsembleIRT:
    """Unify many per-seed IRT fits onto one scale and rank them.

    Takes a list of PosteriorSummary (one per seed). Every seed is LSQ-aligned
    onto the first seed's scale, then subjects and items are ranked. Each table
    carries a rank_spread column — how many positions the id moves across seeds —
    and self_test summarises the least stable ids. Pass an optional EloScale to
    publish on the Elo scale instead of the first seed's raw scale.
    """

    def __init__(
        self,
        results: list[PosteriorSummary],
        scale: EloScale | None = None,
        rank_lo_quantile: float = 0.025,
        rank_hi_quantile: float = 0.975,
        uncertainty: Uncertainty | str = Uncertainty.TOTAL,
        rank_spread_n_samples: int = 1000,
    ) -> None:
        uncertainty = Uncertainty(uncertainty).value
        if len(results) == 0:
            raise ValueError("results must contain at least one PosteriorSummary")

        subj_frames = [_subject_frame(r) for r in results]
        item_frames = [_item_frame(r) for r in results]

        # Without a scale, seeds align onto the first seed's raw scale (identity);
        # a scale additionally pins that reference to the Elo endpoints.
        reference_affine = (
            scale.reference_affine(subj_frames[0], "subject_id", "score")
            if scale is not None
            else (1.0, 0.0)
        )

        # Abilities and difficulties share the same scale, so the subject-fit
        # affine also maps difficulties; fit once and reuse.
        per_seed_affines = align_to_reference(
            frames=subj_frames,
            id_col="subject_id",
            value_col="score",
            reference_affine=reference_affine,
        )

        agg = dict(
            per_seed_affines=per_seed_affines,
            rank_lo_quantile=rank_lo_quantile,
            rank_hi_quantile=rank_hi_quantile,
            uncertainty=uncertainty,
            rank_spread_n_samples=rank_spread_n_samples,
        )
        self.subjects = aggregate(
            subj_frames, "subject_id", "score", "score_std", **agg
        )
        self.items = aggregate(
            item_frames, "item_id", "difficulty", "difficulty_std", **agg
        )
        self.n_seeds = len(results)
        self.scale = scale

    def self_test(self, top: int = 10) -> EnsembleReport:
        """Cross-seed rank-stability report (the ensemble's goodness-of-fit check).

        A stable ranking barely moves across seeds. Returns an EnsembleReport;
        print it for the readable block.
        """
        return EnsembleReport(
            n_seeds=self.n_seeds,
            subjects=self._axis_stability(self.subjects, "subject_id", top),
            items=self._axis_stability(self.items, "item_id", top),
        )

    @staticmethod
    def _axis_stability(table: pd.DataFrame, id_col: str, top: int) -> AxisStability:
        spread = table["rank_spread"]
        worst = table.sort_values("rank_spread", ascending=False).head(top)
        movers = [
            (str(row[id_col]), int(row["rank"]), int(row["rank_spread"]))
            for _, row in worst[worst["rank_spread"] > 0].iterrows()
        ]
        return AxisStability(
            n=len(spread),
            n_stable=int((spread == 0).sum()),
            mean_spread=float(spread.mean()),
            max_spread=int(spread.max()),
            movers=movers,
        )

    def __str__(self) -> str:
        return str(self.self_test())

    def to_dict(self) -> dict:
        """JSON-ready dicts: anchors, n_seeds, and the subject/item tables."""
        return {
            "anchor_low": self.scale.anchor_low if self.scale else None,
            "anchor_high": self.scale.anchor_high if self.scale else None,
            "n_seeds": int(self.n_seeds),
            "subjects": json.loads(self.subjects.to_json(orient="records")),
            "items": json.loads(self.items.to_json(orient="records")),
        }

    def write(self, path: str | Path, meta: dict | None = None) -> Path:
        """Write the ensemble to a JSON file; meta is merged at top level."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**(meta or {}), **self.to_dict()}
        path.write_text(json.dumps(payload, indent=2))
        return path

    @classmethod
    def from_directory(
        cls, directory: str | Path, scale: EloScale | None = None, **kwargs: object
    ) -> EnsembleIRT:
        """Load one PosteriorSummary per seed subdir and build the ensemble."""
        seed_dirs = find_seed_dirs(Path(directory))
        if len(seed_dirs) == 0:
            raise FileNotFoundError(
                f"No subdirectories with ranking.csv + item_params.csv found "
                f"under {directory}",
            )
        results = [PosteriorSummary.load(d) for d in seed_dirs]
        return cls(results, scale=scale, **kwargs)  # type: ignore[arg-type]
