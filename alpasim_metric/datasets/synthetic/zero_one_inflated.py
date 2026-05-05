"""Beta3-IRT base draw with i.i.d. Bernoulli zero- and one-spikes layered on top.

Stress-test for ZOIB-flavor likelihoods: the underlying continuous
distribution is the Beta3 generator (with its boundary-hugging shape),
but a chosen fraction of cells is stamped to exactly 0 to simulate
catastrophic-failure noise and a (typically smaller) fraction to exactly
1 to simulate clean-run noise.
"""

from __future__ import annotations

import numpy as np
from beartype import beartype

from alpasim_metric.datasets.synthetic.help import (
    SyntheticDatasetBase,
    draw_beta3,
)


class ZeroOneInflatedSyntheticDataset(SyntheticDatasetBase):
    @beartype
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        zero_inflation_rate: float,
        one_inflation_rate: float,
    ) -> None:
        """Beta3-IRT base draw with i.i.d. Bernoulli zero- and one-spikes on top.

        After the base ``Beta(theta/beta, (1-theta)/(1-beta))`` draw,
        each cell is independently stamped to exactly 0 with marginal
        probability ``zero_inflation_rate`` or to exactly 1 with marginal
        probability ``one_inflation_rate``. The two stamps are mutually
        exclusive: a single uniform draw per cell partitions the sample
        space into a zero stripe of width ``zero_inflation_rate``, a one
        stripe of width ``one_inflation_rate``, and a "keep the Beta3
        draw" remainder. Used to stress-test models on catastrophic-
        failure noise and clean-run noise without changing the shape of
        the interior distribution.

        Ground truth lives at ``metas_dict["ground_truth"]["theta"]``
        and ``["beta"]`` (the pre-stamping latents).
        """
        if not 0.0 <= zero_inflation_rate < 1.0:
            raise ValueError(
                f"zero_inflation_rate must be in [0, 1), got {zero_inflation_rate!r}"
            )
        if not 0.0 <= one_inflation_rate < 1.0:
            raise ValueError(
                f"one_inflation_rate must be in [0, 1), got {one_inflation_rate!r}"
            )
        if zero_inflation_rate + one_inflation_rate >= 1.0:
            raise ValueError(
                "zero_inflation_rate + one_inflation_rate must be < 1, got "
                f"{zero_inflation_rate + one_inflation_rate!r}"
            )
        super().__init__(n_subjects, n_items, seed)
        self.zero_inflation_rate = zero_inflation_rate
        self.one_inflation_rate = one_inflation_rate

    def load(self) -> None:
        rng = np.random.default_rng(self.seed)
        rm, theta, beta = draw_beta3(rng, self.n_subjects, self.n_items)
        if self.zero_inflation_rate > 0.0 or self.one_inflation_rate > 0.0:
            u = rng.random(rm.shape)
            zero_mask = u < self.zero_inflation_rate
            one_mask = (u >= self.zero_inflation_rate) & (
                u < self.zero_inflation_rate + self.one_inflation_rate
            )
            rm[zero_mask] = 0.0
            rm[one_mask] = 1.0
        self._response_matrix = rm
        self._metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}
