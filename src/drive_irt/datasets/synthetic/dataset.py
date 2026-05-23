"""Synthetic IRT datasets: the clean 1PL draw and its inflated stress test.

Two generators share the SyntheticDatasetBase boilerplate and the
base-draw helpers in help.py, so they live together here. They keep
separate Hydra configs (synthetic.yaml / synthetic_zero_one_inflated.yaml).

IRTSyntheticDataset -- the first thing to reach for when sanity-checking
an IRT-flavor model on data it was theoretically designed to fit.
mode="beta" draws strictly inside (0, 1) so the Beta likelihood is finite
at every cell (no boundary spikes from gamma-ratio underflow); mode="poisson"
draws integer counts.

ZeroOneInflatedSyntheticDataset -- the boundary-hugging Beta3 stress test:
the same continuous base draw with i.i.d. Bernoulli zero- and one-spikes
layered on top to simulate catastrophic-failure and clean-run noise.
"""

from __future__ import annotations

import numpy as np

from drive_irt.datasets.synthetic.help import (
    SyntheticDatasetBase,
    draw_beta,
    draw_poisson,
)

_IRT_MODES = ("beta", "poisson")


class IRTSyntheticDataset(SyntheticDatasetBase):
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        mode: str = "beta",
    ) -> None:
        """Canonical 1PL Beta-IRT or Poisson-IRT synthetic dataset.

        - "beta" (default): Uniform(-2, 2) abilities and difficulties,
          mu = sigmoid(theta - b), response Beta(mu * phi,
          (1 - mu) * phi) at phi = 10. Cells stay strictly in
          (0, 1).
        - "poisson": Normal(0, 1) abilities and difficulties, count
          response Poisson(exp(beta - theta)) ("more = worse").

        Ground truth lives at metas_dict["ground_truth"]["theta"]
        and ["beta"] after load() (the "beta" key holds
        b under mode="beta"; same name for both modes so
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


class ZeroOneInflatedSyntheticDataset(SyntheticDatasetBase):
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        zero_inflation_rate: float,
        one_inflation_rate: float,
    ) -> None:
        """Beta3-IRT base draw with i.i.d. Bernoulli zero- and one-spikes on top.

        After the base Beta(theta/beta, (1-theta)/(1-beta)) draw,
        each cell is independently stamped to exactly 0 with marginal
        probability zero_inflation_rate or to exactly 1 with marginal
        probability one_inflation_rate. The two stamps are mutually
        exclusive: a single uniform draw per cell partitions the sample
        space into a zero stripe of width zero_inflation_rate, a one
        stripe of width one_inflation_rate, and a "keep the Beta3
        draw" remainder. Used to stress-test models on catastrophic-
        failure noise and clean-run noise without changing the shape of
        the interior distribution.

        Ground truth lives at metas_dict["ground_truth"]["theta"]
        and ["beta"] (the pre-stamping latents).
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
        rm, theta, beta = draw_beta(rng, self.n_subjects, self.n_items)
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
