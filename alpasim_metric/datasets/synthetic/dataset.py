"""Synthetic IRT dataset for parameter recovery experiments."""

from __future__ import annotations

import numpy as np
from beartype import beartype

from alpasim_metric.datasets.abstract_dataset import Dataset


class SyntheticDataset(Dataset):
    @beartype
    def __init__(self, n_subjects: int, n_items: int, seed: int) -> None:
        """Synthetic Beta3-IRT response matrix drawn from known latent parameters.

        Abilities and difficulties are drawn i.i.d. from Uniform(0, 1).
        Responses are Beta-distributed with shape parameters
        ``(theta/beta, (1-theta)/(1-beta))`` (fixed discrimination = 1).
        Ground truth is stored in ``metas_dict["ground_truth"]`` as a dict
        with keys ``"theta"`` (abilities, shape S) and ``"beta"``
        (difficulties, shape N) after calling ``load()``.

        Args:
            n_subjects: Number of subjects S.
            n_items: Number of items N.
            seed: Random seed for reproducibility.
        """
        self.n_subjects = n_subjects
        self.n_items = n_items
        self.seed = seed
        self.subject_ids = [f"subject_{i}" for i in range(n_subjects)]
        self.item_ids = [f"item_{i}" for i in range(n_items)]

    def load(self) -> None:
        """Generate the synthetic response matrix and ground truth."""
        rng = np.random.default_rng(self.seed)

        theta = rng.uniform(0.0, 1.0, self.n_subjects).astype(np.float32)
        beta = rng.uniform(0.0, 1.0, self.n_items).astype(np.float32)

        eps = 1e-6
        t = np.clip(theta[:, None], eps, 1.0 - eps)  # (S, 1)
        b = np.clip(beta[None, :], eps, 1.0 - eps)  # (1, N)
        self.response_matrix = rng.beta(t / b, (1.0 - t) / (1.0 - b)).astype(np.float32)
        self.metas_dict = {"ground_truth": {"theta": theta, "beta": beta}}
