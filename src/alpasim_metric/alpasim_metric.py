"""Rank submissions using a configurable dataset and IRT algorithm."""

from __future__ import annotations

import logging

from alpasim_metric.common.logging import setup_logging
from alpasim_metric.datasets.abstract_dataset import Dataset
from alpasim_metric.irt.abstract_irt import (
    IRTAlgorithm,
    IRTResult,
)

setup_logging()
log = logging.getLogger(__name__)


class AlpasimMetric:
    """Fit subject abilities from a dataset's response matrix.

    Args:
        irt: IRT algorithm used to fit abilities and difficulties from
            the response matrix.
        dataset: Source of the response matrix and associated IDs.
    """

    def __init__(
        self,
        irt: IRTAlgorithm,
        dataset: Dataset,
    ) -> None:
        self.irt = irt
        self.dataset = dataset

    def fit(self) -> IRTResult:
        """Run the IRT algorithm on the dataset's response matrix.

        The caller is responsible for calling dataset.load() beforehand.

        Returns:
            IRT result with subjects ordered best-first.
        """
        log.info(f"Fitting with {type(self.irt).__name__}")
        return self.irt.fit(
            self.dataset.response_matrix,
            self.dataset.subject_ids,
            self.dataset.item_ids,
        )
