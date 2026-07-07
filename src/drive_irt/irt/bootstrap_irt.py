"""Bootstrap resampling uncertainty as an IRT algorithm.

Fits once on the full data (the point estimate), then bootstraps both axes:
resampling items gives subject-score uncertainty and resampling subjects gives
item-difficulty uncertainty. Each resample is aligned onto the full-data fit
before its spread is measured, since separate fits land on shifted/scaled
versions of the same ranking. Returns the base model's own PosteriorSummary
unchanged except that its two *_uncertainty fields hold the bootstrap std.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd

from drive_irt.common.scaling import align_to_reference, apply_affine
from drive_irt.irt.abstract_irt import IRTAlgorithm, PosteriorSummary

log = logging.getLogger(__name__)


def _axis_frame(summary: PosteriorSummary, resample: str) -> pd.DataFrame:
    """Shared-axis (id, value) frame used to align a fit onto the reference.

    For resample="items" the shared axis is subjects (their scores); for
    resample="subjects" it is items (their difficulties).
    """
    if resample == "items":
        return pd.DataFrame(
            {"id": summary.subject_ids, "value": np.asarray(summary.scores)}
        )
    return pd.DataFrame(
        {"id": summary.item_ids, "value": np.asarray(summary.difficulties)}
    )


class _BootstrapAxis:
    """Bootstrap one axis. Internal; BootstrapIRT runs it for both axes."""

    def __init__(
        self,
        base: IRTAlgorithm,
        *,
        n_boot: int,
        resample: str,
        seed: int,
        max_resample_tries: int,
    ) -> None:
        self.base = base
        self.n_boot = n_boot
        self.resample = resample
        self.seed = seed
        self.max_resample_tries = max_resample_tries

    def _resample_once(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
        rng: np.random.Generator,
    ) -> tuple[jt.Float[npt.NDArray, "S N"], list[str], list[str]]:
        """Draw one resample of the chosen axis; ids on that axis stay unique.

        The non-resampled axis keeps its original ids (so alignment matches by
        id); the resampled axis gets id#k labels so duplicates are distinct.
        """
        S, N = response_matrix.shape
        if self.resample == "items":
            cols = rng.integers(0, N, size=N)
            R_boot = response_matrix[:, cols]
            item_ids_boot = [f"{item_ids[c]}#{k}" for k, c in enumerate(cols)]
            return R_boot, list(subject_ids), item_ids_boot
        rows = rng.integers(0, S, size=S)
        R_boot = response_matrix[rows, :]
        subject_ids_boot = [f"{subject_ids[r]}#{k}" for k, r in enumerate(rows)]
        return R_boot, subject_ids_boot, list(item_ids)

    def uncertainty(
        self,
        reference: PosteriorSummary,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> jt.Float[npt.NDArray, " M"]:
        """Per-id bootstrap std for the chosen axis, in the reference's order.

        Each resample is aligned onto the full-data fit before its spread is
        measured; the returned std is the sample std across resamples.
        """
        ref_frame = _axis_frame(reference, self.resample)
        ref_axis_ids = (
            list(reference.subject_ids)
            if self.resample == "items"
            else list(reference.item_ids)
        )

        rng = np.random.default_rng(self.seed)
        rows: list[npt.NDArray] = []
        skipped = 0
        for _ in range(self.n_boot):
            fit = None
            for _ in range(self.max_resample_tries):
                R_boot, s_boot, i_boot = self._resample_once(
                    response_matrix, subject_ids, item_ids, rng
                )
                try:
                    fit = self.base.fit(R_boot, s_boot, i_boot)
                    break
                except AssertionError:
                    # A draw can leave a subject/item empty, which fit rejects.
                    continue
            if fit is None:
                skipped += 1
                continue

            rep_frame = _axis_frame(fit, self.resample)
            _, affine = align_to_reference(
                [ref_frame, rep_frame], id_col="id", value_col="value"
            )
            aligned = apply_affine(rep_frame["value"].to_numpy(dtype=float), affine)
            by_id = dict(zip(rep_frame["id"].astype(str), aligned))
            rows.append(np.array([by_id[i] for i in ref_axis_ids], dtype=np.float32))

        if not rows:
            raise RuntimeError(
                f"every one of {self.n_boot} resamples failed to fit; the data "
                "may be too sparse for reliable resampling"
            )
        if skipped:
            log.warning(
                "%d/%d resamples were skipped after %d failed draws each",
                skipped,
                self.n_boot,
                self.max_resample_tries,
            )
        return np.stack(rows).std(axis=0, ddof=1).astype(np.float32)


class BootstrapIRT(IRTAlgorithm):
    """Wrap an IRT algorithm to replace its uncertainty with resampling spread.

    Fits the base model once, then bootstraps both axes and returns the base
    fit's own PosteriorSummary unchanged except that score_uncertainty and
    difficulty_uncertainty now hold the bootstrap std. The result is a drop-in
    fit of the base model with resampling uncertainty in place of the base
    model's posterior std.
    """

    def __init__(
        self,
        base: IRTAlgorithm,
        *,
        n_boot: int = 200,
        seed: int = 0,
        max_resample_tries: int = 20,
    ) -> None:
        """Configure the bootstrap wrapper.

        Args:
            base: A configured IRT algorithm instance (e.g. BetaIrt(...)). Fit
                once on the full data and once per resample; its own seed is kept
                fixed so the spread reflects data resampling, not optimizer noise.
            n_boot: Number of resamples per axis.
            seed: Seed for the resampling RNG (independent of the base fit seed).
            max_resample_tries: Per-resample retry budget for draws that leave a
                subject/item with no observations; exhausted draws are skipped.
        """
        if n_boot < 2:
            raise ValueError(f"n_boot must be >= 2 for a spread, got {n_boot}")
        self.base = base
        self.n_boot = n_boot
        self.seed = seed
        self.max_resample_tries = max_resample_tries

    def _axis(self, resample: str) -> _BootstrapAxis:
        return _BootstrapAxis(
            self.base,
            n_boot=self.n_boot,
            resample=resample,
            seed=self.seed,
            max_resample_tries=self.max_resample_tries,
        )

    def fit(
        self,
        response_matrix: jt.Float[npt.NDArray, "S N"],
        subject_ids: list[str],
        item_ids: list[str],
    ) -> PosteriorSummary:
        """Fit the base model, then replace both axes' uncertainty via bootstrap."""
        reference = self.base.fit(response_matrix, subject_ids, item_ids)

        score_uncertainty = self._axis("items").uncertainty(
            reference, response_matrix, subject_ids, item_ids
        )
        difficulty_uncertainty = self._axis("subjects").uncertainty(
            reference, response_matrix, subject_ids, item_ids
        )
        return replace(
            reference,
            score_uncertainty=score_uncertainty,
            difficulty_uncertainty=difficulty_uncertainty,
        )
