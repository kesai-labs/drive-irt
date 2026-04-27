"""Rank submissions using a configurable dataset and ranking algorithm."""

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
        """Run the ranking algorithm on the dataset's response matrix.

        The caller is responsible for calling dataset.load() beforehand.

        Returns:
            Ranking result with subjects ordered best-first.
        """
        log.info(f"Ranking with {type(self.ranking_algorithm).__name__}")
        return self.ranking_algorithm.fit(
            self.dataset.response_matrix,
            self.dataset.subject_ids,
            self.dataset.item_ids,
        )
