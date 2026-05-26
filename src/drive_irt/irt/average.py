from __future__ import annotations

from dataclasses import dataclass

import jaxtyping as jt
import numpy as np
import numpy.typing as npt

from drive_irt.irt.abstract_irt import (
    IRTAlgorithm,
    PosteriorSummary,
)


@dataclass
class AveragePosteriorSummary(PosteriorSummary):
    """Posterior summary for the Average baseline.

    No latent model: every subject is summarised by their mean score across
    items, so the predictive mean for every item is just that subject mean.
    """

    def posterior_predictive(self) -> jt.Float[npt.NDArray, "S N"]:
        """Predicted response = subject's mean score, broadcast across items."""
        S = len(self.subject_ids)
        N = len(self.item_ids)
        return np.broadcast_to(self.scores[:, None], (S, N)).astype(np.float32).copy()


class Average(IRTAlgorithm):
    """Rank subjects by their mean score across all items."""

    POSTERIOR_CLS = AveragePosteriorSummary

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> AveragePosteriorSummary:
        """Rank subjects by mean per-item score, best first.

        Per-item difficulty is 1 - mean pass rate (0 = everyone solves, 1 = nobody does).
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1]"
        )

        # Subject score = mean across items; sort best-first.
        mean_scores = response_matrix.mean(axis=1)
        order = np.argsort(-mean_scores)

        # Item difficulty = 1 - mean pass rate across subjects.
        item_means = response_matrix.mean(axis=0)
        difficulties = 1.0 - item_means

        return AveragePosteriorSummary(
            subject_ids=[subject_ids[i] for i in order],
            scores=mean_scores[order],
            item_ids=list(item_ids),
            difficulties=difficulties.astype(np.float32),
        )
