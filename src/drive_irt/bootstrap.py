"""Bootstrap: resampling uncertainty for any IRT model."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pandas as pd

from drive_irt._data import as_matrix
from drive_irt._inference import IRTModel
from drive_irt.result import FitResult

log = logging.getLogger("drive_irt")


def _align(values: pd.Series, reference: pd.Series) -> pd.Series:
    """Affine-map values onto reference's scale by matching mean and spread.

    Separate fits land on shifted and scaled versions of one scale. A least-
    squares fit would shrink noisy replicates towards the mean (slope < 1)
    and bias the bootstrap std low; matching the first two moments does not.
    """
    ref = reference.loc[values.index]
    a = ref.std() / values.std()
    return a * (values - values.mean()) + ref.mean()


class Bootstrap:
    """Replace a model's posterior stds with bootstrap stds.

    Fits the model once on the data, then refits on resamples: items drawn
    with replacement give the score_std, subjects drawn with replacement give
    the difficulty_std. Each replicate is aligned onto the full-data fit
    before its spread is measured. Every other field is the full-data fit's.

    Example:
        >>> fit = Bootstrap(BetaIRT("2pl"), n_boot=100).fit(scores)
    """

    def __init__(
        self,
        model: IRTModel,
        n_boot: int = 200,
        seed: int = 0,
        max_tries: int = 20,
    ) -> None:
        """Configure the bootstrap.

        Args:
            model: The configured IRT model to refit. Its own seed stays fixed,
                so the spread reflects the data, not optimizer noise.
            n_boot: Replicates per axis.
            seed: Seed of the resampling.
            max_tries: Redraws allowed when a resample leaves a subject or item
                without observations; a replicate is skipped after that.
        """
        if n_boot < 2:
            raise ValueError(f"n_boot must be >= 2, got {n_boot}")
        self.model = model
        self.n_boot = n_boot
        self.seed = seed
        self.max_tries = max_tries

    def __repr__(self) -> str:
        return f"Bootstrap({self.model!r}, n_boot={self.n_boot}, seed={self.seed})"

    def fit(self, scores: pd.DataFrame | np.ndarray) -> FitResult:
        """Fit the model and attach bootstrap stds; see the class docstring."""
        frame = as_matrix(scores).to_frame()
        full = self.model.fit(frame)
        rng = np.random.default_rng(self.seed)
        score_std = self._spread(frame, full, "items", rng)
        difficulty_std = self._spread(frame, full, "subjects", rng)
        subjects = full.subjects.assign(score_std=score_std.astype(np.float32))
        items = full.items.assign(difficulty_std=difficulty_std.astype(np.float32))
        return replace(full, subjects=subjects, items=items)

    def _spread(
        self,
        frame: pd.DataFrame,
        full: FitResult,
        resample: str,
        rng: np.random.Generator,
    ) -> pd.Series:
        """Std across replicates of the axis that is not resampled."""
        if resample == "items":
            reference = full.subjects["score"]
        else:
            reference = full.items["difficulty"]
        replicates = []
        for _ in range(self.n_boot):
            for _ in range(self.max_tries):
                if resample == "items":
                    cols = rng.integers(0, frame.shape[1], frame.shape[1])
                    boot = frame.iloc[:, cols]
                    boot.columns = [f"{c}#{k}" for k, c in enumerate(boot.columns)]
                else:
                    rows = rng.integers(0, frame.shape[0], frame.shape[0])
                    boot = frame.iloc[rows, :]
                    boot.index = [f"{r}#{k}" for k, r in enumerate(boot.index)]
                try:
                    fit = self.model.fit(boot)
                except ValueError:  # resample left a row/column empty
                    continue
                values = (
                    fit.subjects["score"]
                    if resample == "items"
                    else fit.items["difficulty"]
                )
                replicates.append(_align(values, reference))
                break
        if len(replicates) < 2:
            raise RuntimeError(
                f"only {len(replicates)} of {self.n_boot} resamples could be "
                "fitted; the data are too sparse to bootstrap"
            )
        if len(replicates) < self.n_boot:
            log.warning(
                f"{self.n_boot - len(replicates)}/{self.n_boot} resamples skipped"
            )
        return pd.concat(replicates, axis=1).std(axis=1, ddof=1).loc[reference.index]
