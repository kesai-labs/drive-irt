from __future__ import annotations

from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt

from drive_irt.datasets.abstract_dataset import Dataset


class SyntheticDatasetBase(Dataset):
    """Common Dataset boilerplate for the synthetic dataset class.

    Holds n_subjects/n_items/seed, builds canonical subject_<i>/item_<i> ids, and exposes the
    Dataset properties; subclasses only set self._response_matrix and self._metas_dict in load().
    """

    def __init__(self, n_subjects: int, n_items: int, seed: int) -> None:
        self.n_subjects = n_subjects
        self.n_items = n_items
        self.seed = seed
        self._subject_ids: list[str] = [f"subject_{i}" for i in range(n_subjects)]
        self._item_ids: list[str] = [f"item_{i}" for i in range(n_items)]
        self._response_matrix: npt.NDArray | None = None
        self._metas_dict: dict[str, Any] | None = None

    @property
    def response_matrix(self) -> jt.Float[npt.NDArray, "S N"]:
        if self._response_matrix is None:
            raise ValueError("Call load() before accessing.")
        return self._response_matrix

    @property
    def subject_ids(self) -> list[str]:
        return self._subject_ids

    @property
    def item_ids(self) -> list[str]:
        return self._item_ids

    @property
    def metas_dict(self) -> dict[str, Any]:
        if self._metas_dict is None:
            raise ValueError("Call load() before accessing.")
        return self._metas_dict


def draw_beta(
    rng: np.random.Generator, n_subjects: int, n_items: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Generate synthetic continuous-score responses with a simple 1PL Beta-IRT model.

    Each subject gets a random ability and each item a random difficulty. A subject tends to
    score higher on items that are easy relative to their ability; the score is a noisy value
    that stays strictly between 0 and 1.

    Args:
        rng: A numpy random generator.
        n_subjects: The number of subjects to simulate.
        n_items: The number of items to simulate.

    Returns:
        The score matrix (subjects by items), the per-subject abilities, and the
        per-item difficulties.
    """
    theta = rng.uniform(-1.0, 1.0, n_subjects).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, n_items).astype(np.float32)
    phi = 30.0
    mu = 1.0 / (1.0 + np.exp(-(theta[:, None] - b[None, :])))
    rm = rng.beta(mu * phi, (1.0 - mu) * phi).astype(np.float32)
    eps = 1e-6
    rm = np.clip(rm, eps, 1.0 - eps).astype(np.float32)
    return rm, theta, b


def draw_poisson(
    rng: np.random.Generator, n_subjects: int, n_items: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Poisson-IRT base draw: Normal(0, 1) latents, count = Poisson(exp(b - t)).

    Returns (response_matrix, theta, beta); higher theta gives a lower expected count.
    """
    theta = rng.standard_normal(n_subjects).astype(np.float32)
    beta = rng.standard_normal(n_items).astype(np.float32)
    log_lam = beta[None, :] - theta[:, None]
    rm = rng.poisson(np.exp(log_lam)).astype(np.float32)
    return rm, theta, beta
