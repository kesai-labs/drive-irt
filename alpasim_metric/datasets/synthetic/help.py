"""Shared helpers for the synthetic dataset classes.

The three concrete dataset classes (``IRTSyntheticDataset``,
``ZeroInflatedSyntheticDataset``, ``NavhardSyntheticDataset``) each live
in their own module and share this small surface: a base class that
implements the ``Dataset`` boilerplate, plus two reusable base-draw
helpers (``_draw_beta3`` for the Beta3-IRT generator, ``_draw_poisson``
for the Poisson-IRT generator).
"""

from __future__ import annotations

from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from beartype import beartype

from alpasim_metric.datasets.abstract_dataset import Dataset


class SyntheticDatasetBase(Dataset):
    """Common ``Dataset`` boilerplate shared by the three synthetic classes.

    Holds ``n_subjects`` / ``n_items`` / ``seed``, materializes the
    canonical ``subject_<i>`` and ``item_<i>`` ids, and exposes
    ``response_matrix`` / ``subject_ids`` / ``item_ids`` / ``metas_dict``
    properties that read from private attrs filled in by each subclass's
    ``load()``. Subclasses are responsible only for setting
    ``self._response_matrix`` and ``self._metas_dict``.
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


def draw_beta3(
    rng: np.random.Generator, n_subjects: int, n_items: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Beta3-IRT base draw: Uniform(0, 1) latents, Beta(t/b, (1-t)/(1-b)).

    Returns (response_matrix, theta, beta) with theta and beta as
    Uniform(0, 1) draws and the response matrix sampled from the
    AISTATS-paper Beta3 generator. EPS-clipping on the latents keeps
    the Beta non-degenerate at the corners.
    """
    theta = rng.uniform(0.0, 1.0, n_subjects).astype(np.float32)
    beta = rng.uniform(0.0, 1.0, n_items).astype(np.float32)
    eps = 1e-6
    t = np.clip(theta[:, None], eps, 1.0 - eps)
    b = np.clip(beta[None, :], eps, 1.0 - eps)
    rm = rng.beta(t / b, (1.0 - t) / (1.0 - b)).astype(np.float32)
    return rm, theta, beta


def draw_poisson(
    rng: np.random.Generator, n_subjects: int, n_items: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Poisson-IRT base draw: Normal(0, 1) latents, count = Poisson(exp(b - t)).

    Returns (response_matrix, theta, beta) with both latents Standard
    Normal and counts sampled from a Poisson with rate
    ``exp(beta - theta)``. Higher theta gives a lower expected count
    ("more = worse" semantics).
    """
    theta = rng.standard_normal(n_subjects).astype(np.float32)
    beta = rng.standard_normal(n_items).astype(np.float32)
    log_lam = beta[None, :] - theta[:, None]
    rm = rng.poisson(np.exp(log_lam)).astype(np.float32)
    return rm, theta, beta
