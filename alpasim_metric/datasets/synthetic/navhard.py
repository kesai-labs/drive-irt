"""Beta-1PL synthetic generator tuned to mimic NavHard's response shape.

Realistic stress test that the IRT models will actually see in
production: interior-concentrated unimodal mass with a small zero
spike, in contrast to the boundary-hugging Beta3 generator that
``ZeroInflatedSyntheticDataset`` uses.
"""

from __future__ import annotations

import numpy as np
from beartype import beartype
from scipy.special import expit

from alpasim_metric.datasets.synthetic.help import SyntheticDatasetBase


class NavhardSyntheticDataset(SyntheticDatasetBase):
    @beartype
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        phi: float = 10.0,
        zero_inflation_rate: float = 0.0,
    ) -> None:
        """Beta-1PL generator tuned to mimic NavHard's response shape.

        Latent ability ``theta_s ~ Normal(0, 1)`` and difficulty ``b_n ~
        Normal(0, 1)`` on the real line. Cell mean is ``mu = sigmoid(
        theta - b)`` and the response is drawn from ``Beta(mu * phi,
        (1 - mu) * phi)``. With moderate ``phi`` (default 10) the result
        is the interior-concentrated unimodal shape seen on NavHard.
        Optional ``zero_inflation_rate`` stamps the catastrophic-failure
        spike on top.

        Ground truth lives at ``metas_dict["ground_truth"]["theta"]``
        and ``["beta"]`` (with ``"beta"`` being the real-line difficulty
        ``b_n``, despite the misleading dict key kept for API parity
        with ``IRTSyntheticDataset``).
        """
        if phi <= 0.0:
            raise ValueError(f"phi must be > 0, got {phi!r}")
        if not 0.0 <= zero_inflation_rate < 1.0:
            raise ValueError(
                f"zero_inflation_rate must be in [0, 1), got {zero_inflation_rate!r}"
            )
        super().__init__(n_subjects, n_items, seed)
        self.phi = phi
        self.zero_inflation_rate = zero_inflation_rate

    def load(self) -> None:
        rng = np.random.default_rng(self.seed)
        theta = rng.standard_normal(self.n_subjects).astype(np.float32)
        beta = rng.standard_normal(self.n_items).astype(np.float32)
        mu = expit(theta[:, None] - beta[None, :])
        rm = rng.beta(mu * self.phi, (1.0 - mu) * self.phi).astype(np.float32)
        if self.zero_inflation_rate > 0.0:
            mask = rng.random(rm.shape) < self.zero_inflation_rate
            rm[mask] = 0.0
        self._response_matrix = rm
        self._metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}
