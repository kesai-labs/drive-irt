"""Baseline ranking: average EPDMS score across all items."""

from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from beartype import beartype

from alpasim_metric.common.help import set_seed
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)


class AvgEpdms(RankingAlgorithm):
    """Rank subjects by their mean score across all items.

    Args:
        seed: Random seed for reproducibility (no randomness here; kept for
            interface consistency with stochastic ranking algorithms).
    """

    @beartype
    def __init__(self, seed: int) -> None:
        self.seed = seed

    @jt.jaxtyped(typechecker=beartype)
    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> RankingResult:
        """Compute mean score per subject and rank descending.

        Args:
            response_matrix: Per-subject per-item float32 scores.
            subject_ids: Subject identifiers.
            item_ids: Item identifiers.

        Returns:
            Ranking ordered by mean score (best first).
        """
        set_seed(self.seed)

        mean_scores = response_matrix.mean(axis=1)
        order = np.argsort(-mean_scores)

        # Average EPDMS per item across all subjects (higher = easier).
        item_means = response_matrix.mean(axis=0)
        difficulty = 1.0 - item_means

        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=mean_scores[order],
            item_ids=list(item_ids),
            difficulties=difficulty.astype(np.float32),
        )
