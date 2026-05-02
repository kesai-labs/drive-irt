"""Beta3-IRT base draw with an i.i.d. Bernoulli zero-spike layered on top.

Stress-test for ZIB-flavor likelihoods: the underlying continuous
distribution is the Beta3 generator (with its boundary-hugging shape),
but a chosen fraction of cells is stamped to exactly 0 to simulate
catastrophic-failure noise.
"""

from __future__ import annotations

import numpy as np
from beartype import beartype

from alpasim_metric.datasets.synthetic.help import (
    SyntheticDatasetBase,
    draw_beta3,
)


class ZeroInflatedSyntheticDataset(SyntheticDatasetBase):
    @beartype
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        zero_inflation_rate: float,
    ) -> None:
        """Beta3-IRT base draw with i.i.d. Bernoulli zero-spike on top.

        After the base ``Beta(theta/beta, (1-theta)/(1-beta))`` draw,
        each cell is independently stamped to exactly 0 with probability
        ``zero_inflation_rate``. Used to stress-test models on
        catastrophic-failure noise without changing the shape of the
        non-zero distribution.

        Ground truth lives at ``metas_dict["ground_truth"]["theta"]``
        and ``["beta"]`` (the pre-stamping latents).
        """
        if not 0.0 <= zero_inflation_rate < 1.0:
            raise ValueError(
                f"zero_inflation_rate must be in [0, 1), got {zero_inflation_rate!r}"
            )
        super().__init__(n_subjects, n_items, seed)
        self.zero_inflation_rate = zero_inflation_rate

    def load(self) -> None:
        rng = np.random.default_rng(self.seed)
        rm, theta, beta = draw_beta3(rng, self.n_subjects, self.n_items)
        if self.zero_inflation_rate > 0.0:
            mask = rng.random(rm.shape) < self.zero_inflation_rate
            rm[mask] = 0.0
        self._response_matrix = rm
        self._metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}
