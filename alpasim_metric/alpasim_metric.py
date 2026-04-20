"""
alpasim_metric.py — Rank submissions using a configurable dataset + ranking algorithm.
"""

from __future__ import annotations

import logging

from beartype import beartype

from alpasim_metric.common.logging import setup_logging
from alpasim_metric.datasets.abstract_dataset import Dataset
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

setup_logging()
log = logging.getLogger(__name__)


class AlpasimMetric:
    """Rank subjects from a dataset's response matrix.

    Args:
        ranking_algorithm: Strategy used to rank subjects from the
            response matrix.
        dataset: Source of the response matrix and associated IDs.
    """

    @beartype
    def __init__(
        self,
        ranking_algorithm: RankingAlgorithm,
        dataset: Dataset,
    ) -> None:
        self.ranking_algorithm = ranking_algorithm
        self.dataset = dataset

    def rank(self) -> RankingResult:
        """Lazy-load the dataset (if needed) and run the ranking algorithm.

        Returns:
            Ranking result with subjects ordered best-first.
        """
        if self.dataset.response_matrix is None:
            self.dataset.load()
        assert self.dataset.response_matrix is not None
        assert self.dataset.subject_ids is not None
        assert self.dataset.task_ids is not None

        log.info(f"Ranking with {type(self.ranking_algorithm).__name__}")
        return self.ranking_algorithm.fit(
            self.dataset.response_matrix,
            [str(s) for s in self.dataset.subject_ids],
            [str(t) for t in self.dataset.task_ids],
        )
