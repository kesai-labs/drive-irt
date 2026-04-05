"""Baseline ranking: average EPDMS score across all scenes."""

from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt

from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)


class AvgEpdms(RankingAlgorithm):
    """Rank submissions by their mean score across all scenes."""

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        submission_ids: list[str],
        scene_tokens: list[str],
    ) -> RankingResult:
        """Compute mean score per submission and rank descending.

        Args:
            response_matrix: Shape (n_submissions, n_scenes), float32 scores.
            submission_ids: Length-N list of submission directory names.
            scene_tokens: Length-M list of scene token strings.

        Returns:
            Ranking result with submissions ordered by mean score (best first).
        """
        mean_scores = response_matrix.mean(axis=1)
        order = np.argsort(-mean_scores)

        return RankingResult(
            submission_ids=[submission_ids[i] for i in order],
            scores=mean_scores[order],
            item_params={},
        )
