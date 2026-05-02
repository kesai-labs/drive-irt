"""Synthetic IRT dataset for parameter recovery experiments."""

from __future__ import annotations

from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from beartype import beartype

from alpasim_metric.datasets.abstract_dataset import Dataset

_MODES = ("beta", "poisson")


class SyntheticDataset(Dataset):
    @beartype
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        seed: int,
        mode: str = "beta",
    ) -> None:
        """Synthetic IRT response matrix drawn from known latent parameters.

        Two generative modes are supported:

        - ``"beta"`` (default): Beta3-IRT-style continuous responses in
          (0, 1). Abilities and difficulties are drawn i.i.d. from
          Uniform(0, 1). Responses are Beta-distributed with shape
          parameters ``(theta/beta, (1-theta)/(1-beta))`` and
          discrimination pinned at 1. Higher ability = higher score.
        - ``"poisson"``: Poisson IRT count responses (e.g. infractions
          per scene). Abilities and difficulties are drawn i.i.d. from
          Normal(0, 1). The rate is ``lambda = exp(beta - theta)``, and
          counts are sampled from ``Poisson(lambda)``. Higher ability =
          fewer infractions, so under this mode "more = worse".

        Ground truth is stored in ``metas_dict["ground_truth"]`` as a
        dict with keys ``"theta"`` (abilities, shape S) and ``"beta"``
        (difficulties, shape N) after calling ``load()``.

        Args:
            n_subjects: Number of subjects S.
            n_items: Number of items N.
            seed: Random seed for reproducibility.
            mode: ``"beta"`` for continuous (0, 1) Beta responses, or
                ``"poisson"`` for non-negative integer counts.
        """
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        self.n_subjects = n_subjects
        self.n_items = n_items
        self.seed = seed
        self.mode = mode
        self._subject_ids: list[str] = [f"subject_{i}" for i in range(n_subjects)]
        self._item_ids: list[str] = [f"item_{i}" for i in range(n_items)]
        self._response_matrix: npt.NDArray | None = None
        self._metas_dict: dict[str, Any] | None = None

    def load(self) -> None:
        """Generate the synthetic response matrix and ground truth."""
        rng = np.random.default_rng(self.seed)
        if self.mode == "beta":
            self._load_beta(rng)
        else:
            self._load_poisson(rng)

    def _load_beta(self, rng: np.random.Generator) -> None:
        theta = rng.uniform(0.0, 1.0, self.n_subjects).astype(np.float32)
        beta = rng.uniform(0.0, 1.0, self.n_items).astype(np.float32)

        eps = 1e-6
        t = np.clip(theta[:, None], eps, 1.0 - eps)  # (S, 1)
        b = np.clip(beta[None, :], eps, 1.0 - eps)  # (1, N)
        self._response_matrix = rng.beta(t / b, (1.0 - t) / (1.0 - b)).astype(
            np.float32
        )
        self._metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}

    def _load_poisson(self, rng: np.random.Generator) -> None:
        # Standard Normal latents give a moderate count regime: with theta
        # and beta both ~ N(0, 1), E[exp(beta - theta)] = exp(1) ~= 2.7
        # infractions per cell on average, well within Poisson's stable
        # range and varied enough to discriminate planners.
        theta = rng.standard_normal(self.n_subjects).astype(np.float32)
        beta = rng.standard_normal(self.n_items).astype(np.float32)

        # log lambda = beta_n - theta_s. Higher theta -> lower rate.
        log_lam = beta[None, :] - theta[:, None]  # (S, N)
        lam = np.exp(log_lam)
        self._response_matrix = rng.poisson(lam).astype(np.float32)
        self._metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}

    @property
    @jt.jaxtyped(typechecker=beartype)
    def response_matrix(self) -> jt.Float[npt.NDArray, "S N"]:
        if self._response_matrix is None:
            raise ValueError("Call load() before accessing.")
        return self._response_matrix

    @property
    @beartype
    def subject_ids(self) -> list[str]:
        return self._subject_ids

    @property
    @beartype
    def item_ids(self) -> list[str]:
        return self._item_ids

    @property
    @beartype
    def metas_dict(self) -> dict[str, Any]:
        if self._metas_dict is None:
            raise ValueError("Call load() before accessing.")
        return self._metas_dict
