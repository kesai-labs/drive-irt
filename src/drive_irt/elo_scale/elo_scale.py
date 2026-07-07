"""The published Elo scale, pinned by two anchor subjects."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pandas as pd

from drive_irt.common.scaling import anchor_affine, apply_affine

if TYPE_CHECKING:
    from drive_irt.irt import PosteriorSummary


class EloScale:
    """Two anchor subjects pinned to two Elo endpoints.

    anchor_low maps to elo_low and anchor_high to elo_high; the
    affine through those points is the reference every fit aligns onto.
    """

    def __init__(
        self,
        anchor_low: str,
        anchor_high: str,
        elo_low: float = 1000.0,
        elo_high: float = 1600.0,
    ) -> None:
        if elo_high - elo_low == 0:
            raise ValueError(
                "elo_low and elo_high must differ to define a non-degenerate scale"
            )
        self.anchor_low = anchor_low
        self.anchor_high = anchor_high
        self.elo_low = elo_low
        self.elo_high = elo_high

    def reference_affine(
        self,
        reference: pd.DataFrame,
        id_col: str,
        value_col: str,
    ) -> tuple[float, float]:
        """Affine mapping the reference fit's scores onto the Elo scale."""
        ids = reference[id_col].astype(str)
        if self.anchor_low not in ids.values:
            raise KeyError(f"anchor_low={self.anchor_low!r} not in reference subjects")
        if self.anchor_high not in ids.values:
            raise KeyError(
                f"anchor_high={self.anchor_high!r} not in reference subjects"
            )
        theta_low = float(reference.loc[ids == self.anchor_low, value_col].iloc[0])
        theta_high = float(reference.loc[ids == self.anchor_high, value_col].iloc[0])
        theta_delta = theta_high - theta_low
        elo_delta = self.elo_high - self.elo_low
        if theta_delta == 0:
            raise ValueError(
                "anchor_low and anchor_high have identical scores in the reference fit"
            )
        if theta_delta * elo_delta < 0:
            raise ValueError(
                "anchor mapping must be monotone: "
                f"theta_high - theta_low ({theta_delta}) and "
                f"elo_high - elo_low ({elo_delta}) must share sign"
            )
        return anchor_affine(theta_low, theta_high, self.elo_low, self.elo_high)

    def apply(self, summary: PosteriorSummary) -> PosteriorSummary:
        """Rescale a single fit onto the Elo scale, using its own anchors.

        Scores and difficulties share the same scale, so the anchor affine fit on
        the subjects also maps the items; their stds scale by |a|. Returns a new
        PosteriorSummary; the original is untouched.
        """
        subjects = pd.DataFrame(
            {"subject_id": summary.subject_ids, "score": summary.scores}
        )
        a, b = self.reference_affine(subjects, id_col="subject_id", value_col="score")
        changes: dict[str, object] = {
            "scores": apply_affine(summary.scores, (a, b)),
            "difficulties": apply_affine(summary.difficulties, (a, b)),
        }
        if summary.score_uncertainty is not None:
            changes["score_uncertainty"] = summary.score_uncertainty * abs(a)
        if summary.difficulty_uncertainty is not None:
            changes["difficulty_uncertainty"] = summary.difficulty_uncertainty * abs(a)
        return replace(summary, **changes)
