"""Canonical 1PL Beta-IRT and Poisson-IRT synthetic datasets.

The first thing to reach for when sanity-checking an IRT-flavor model
on data it was theoretically designed to fit. ``mode="beta"`` draws
strictly inside (0, 1) so the Beta likelihood is finite at every cell
(no boundary spikes from gamma-ratio underflow). For the boundary-
hugging Beta3 stress test with zero / one inflation, use
``ZeroOneInflatedSyntheticDataset``.
"""

from __future__ import annotations

import numpy as np
from beartype import beartype

from alpasim_metric.datasets.synthetic.help import (
    SyntheticDatasetBase,
    draw_beta,
    draw_poisson,
)

_IRT_MODES = ("beta", "poisson")


class IRTSyntheticDataset(SyntheticDatasetBase):
    @beartype
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        mode: str = "beta",
    ) -> None:
        """Canonical 1PL Beta-IRT or Poisson-IRT synthetic dataset.

        - ``"beta"`` (default): Uniform(-2, 2) abilities and difficulties,
          ``mu = sigmoid(theta - b)``, response ``Beta(mu * phi,
          (1 - mu) * phi)`` at ``phi = 10``. Cells stay strictly in
          (0, 1).
        - ``"poisson"``: Normal(0, 1) abilities and difficulties, count
          response ``Poisson(exp(beta - theta))`` ("more = worse").

        Ground truth lives at ``metas_dict["ground_truth"]["theta"]``
        and ``["beta"]`` after ``load()`` (the ``"beta"`` key holds
        ``b`` under ``mode="beta"``; same name for both modes so
        downstream notebooks read it uniformly).
        """
        if mode not in _IRT_MODES:
            raise ValueError(f"mode must be one of {_IRT_MODES}, got {mode!r}")
        super().__init__(n_subjects, n_items, seed)
        self.mode = mode

    def load(self) -> None:
        rng = np.random.default_rng(self.seed)
        if self.mode == "beta":
            rm, theta, beta = draw_beta(rng, self.n_subjects, self.n_items)
        else:
            rm, theta, beta = draw_poisson(rng, self.n_subjects, self.n_items)
        self._response_matrix = rm
        self._metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}
