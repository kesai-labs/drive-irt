"""Baseline ranking: average EPDMS score across all scenes."""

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
    """Rank submissions by their mean score across all scenes.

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
        submission_ids: list[str],
        scene_tokens: list[str],
    ) -> RankingResult:
        """Compute mean score per submission and rank descending.

        Args:
            response_matrix: Per-submission per-scene float32 scores.
            submission_ids: Submission directory names.
            scene_tokens: Scene token strings.

        Returns:
            Ranking ordered by mean score (best first).
        """
        set_seed(self.seed)

        mean_scores = response_matrix.mean(axis=1)
        order = np.argsort(-mean_scores)

        # Average EPDMS per scene across all submissions (higher = easier).
        scene_means = response_matrix.mean(axis=0)
        difficulty = 1.0 - scene_means

        return RankingResult(
            submission_ids=[submission_ids[i] for i in order],
            scores=mean_scores[order],
            item_params={"difficulty": difficulty.astype(np.float32)},
        )
