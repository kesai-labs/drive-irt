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

    seed has no effect here (the computation is deterministic) but is
    accepted to match the interface of stochastic ranking algorithms.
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
        """Rank subjects by mean per-item score, best first.

        Per-item difficulty is reported as 1 - mean_score, so an item
        that everyone solves has difficulty 0 and an item that nobody
        solves has difficulty 1.
        """
        assert response_matrix.shape == (len(subject_ids), len(item_ids)), (
            f"response_matrix shape {response_matrix.shape} does not match "
            f"({len(subject_ids)}, {len(item_ids)})"
        )
        assert ((response_matrix >= 0.0) & (response_matrix <= 1.0)).all(), (
            "response_matrix entries must lie in [0, 1]"
        )

        # set_seed is a no-op for the math here, but we still call it so
        # any side-channel randomness (numpy, torch global RNG) stays
        # reproducible across algorithms in a benchmark sweep.
        set_seed(self.seed)

        # Subject score = mean across items. argsort with negated scores
        # gives descending order (best first).
        mean_scores = response_matrix.mean(axis=1)
        order = np.argsort(-mean_scores)

        # Item difficulty = 1 - mean pass rate across subjects.
        item_means = response_matrix.mean(axis=0)
        difficulty = 1.0 - item_means

        return RankingResult(
            subject_ids=[subject_ids[i] for i in order],
            scores=mean_scores[order],
            item_ids=list(item_ids),
            difficulties=difficulty.astype(np.float32),
        )
