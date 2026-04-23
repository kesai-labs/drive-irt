"""Synthetic IRT dataset for parameter recovery experiments."""

from __future__ import annotations

from typing import Literal

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from beartype import beartype
from scipy.special import expit

from alpasim_metric.datasets.abstract_dataset import Dataset


class SyntheticDataset(Dataset):
    @beartype
    def __init__(
        self,
        n_subjects: int,
        n_items: int,
        model: Literal["beta3", "1pl"],
        seed: int,
    ) -> None:
        """Synthetic response matrix drawn from a known IRT generative model.

        Abilities and difficulties are drawn i.i.d. from Uniform(0, 1).
        Ground truth is stored in ``metas_dict["ground_truth"]`` as a dict
        with keys ``"theta"`` (abilities) and ``"beta"`` (difficulties).

        For ``"beta3"``: responses are Beta-distributed with shape parameters
        ``(theta/beta, (1-theta)/(1-beta))`` (fixed discrimination = 1).
        For ``"1pl"``: abilities and difficulties are logit-transformed before
        computing ``P = sigmoid(logit(theta) - logit(beta))``, then responses
        are Bernoulli-sampled and stored as float32 0/1.

        Args:
            n_subjects: Number of subjects S.
            n_items: Number of items N.
            model: Generative model, either ``"beta3"`` for continuous
                responses or ``"1pl"`` for binary responses.
            seed: Random seed for reproducibility.
        """
        self.n_subjects = n_subjects
        self.n_items = n_items
        self.model = model
        self.seed = seed

    def load(self) -> None:
        """Generate the synthetic response matrix and populate all attributes."""
        rng = np.random.default_rng(self.seed)

        theta: jt.Float[npt.NDArray, " S"] = rng.uniform(
            0.0, 1.0, self.n_subjects
        ).astype(np.float32)
        beta: jt.Float[npt.NDArray, " N"] = rng.uniform(0.0, 1.0, self.n_items).astype(
            np.float32
        )

        if self.model == "beta3":
            eps = 1e-6
            t = np.clip(theta[:, None], eps, 1.0 - eps)  # (S, 1)
            b = np.clip(beta[None, :], eps, 1.0 - eps)  # (1, N)
            alpha_shape = t / b
            beta_shape = (1.0 - t) / (1.0 - b)
            response_matrix: jt.Float[npt.NDArray, "S N"] = rng.beta(
                alpha_shape, beta_shape
            ).astype(np.float32)
        else:
            eps = 1e-6
            t = np.clip(theta, eps, 1.0 - eps)
            b = np.clip(beta, eps, 1.0 - eps)
            logit_theta = np.log(t / (1.0 - t))
            logit_beta = np.log(b / (1.0 - b))
            prob = expit(logit_theta[:, None] - logit_beta[None, :])  # (S, N)
            response_matrix = rng.binomial(1, prob).astype(np.float32)

        self.response_matrix = response_matrix
        self.subject_ids = [f"subject_{i}" for i in range(self.n_subjects)]
        self.item_ids = [f"item_{i}" for i in range(self.n_items)]
        self.metas_dict = {
            "ground_truth": {
                "theta": theta,
                "beta": beta,
            }
        }
