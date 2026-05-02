"""Tests for ``alpasim_metric.ranking_algorithms.beta_bernoulli``."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import BetaBernoulliIrt
from tests.ranking_algorithms.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestBetaBernoulliIrt:
    """Zero-inflated Beta-1PL IRT: structural checks and recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> BetaBernoulliIrt:
        algo = build_algo("beta_bernoulli", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, BetaBernoulliIrt)
        return algo

    @staticmethod
    def _zero_inflated_matrix(
        seed: int, n_subjects: int, n_items: int, zero_frac: float
    ) -> tuple[npt.NDArray[np.float32], list[str], list[str]]:
        # Take a synthetic Beta-style response matrix and stamp a
        # zero_frac fraction of its cells to exactly 0 to give the ZIB
        # likelihood something to find. Returns (matrix, subject_ids,
        # item_ids) with subject_<i> ids that align with the synthetic
        # ground-truth theta.
        d = IRTSyntheticDataset(n_subjects=n_subjects, n_items=n_items, seed=seed)
        d.load()
        rng = np.random.default_rng(seed)
        rm = d.response_matrix.copy()
        mask = rng.random(rm.shape) < zero_frac
        rm[mask] = 0.0
        return rm.astype(np.float32), list(d.subject_ids), list(d.item_ids)

    @staticmethod
    def _fit_small(
        epochs: int = 20,
    ) -> tuple[Any, list[str], list[str], BetaBernoulliIrt]:
        rm, sids, iids = TestBetaBernoulliIrt._zero_inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15
        )
        algo = TestBetaBernoulliIrt._build(epochs=epochs)
        r = algo.fit(rm, sids, iids)
        return r, sids, iids, algo

    def test_output_shapes(self) -> None:
        r, _, _, _ = self._fit_small()
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        r, _, _, _ = self._fit_small()
        assert (np.diff(r.scores) <= 0).all()

    def test_uncertainty_populated_and_positive(self) -> None:
        r, _, _, _ = self._fit_small()
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_records_best_loss(self) -> None:
        _, _, _, algo = self._fit_small()
        assert np.isfinite(algo.best_loss)

    def test_per_item_phi_surfaced_as_discriminations(self) -> None:
        # Default YAML uses per-item phi: the fitted posterior surfaces
        # on the result as discriminations and skips the scalar
        # phi_posterior_* attributes.
        r, _, _, algo = self._fit_small()
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert (r.discriminations > 0).all()
        assert r.discrimination_uncertainty is not None
        assert (r.discrimination_uncertainty > 0).all()
        assert not hasattr(algo, "phi_posterior_loc")

    def test_per_item_pi0_surfaced_on_algo(self) -> None:
        # pi0 cannot share the discriminations slot with phi, so it
        # always rides on the algo instance. Per-item pi0 is a length-N
        # array of probabilities in (0, 1).
        _, _, _, algo = self._fit_small()
        assert algo.pi0_loc.shape == (25,)
        assert (algo.pi0_loc > 0).all()
        assert (algo.pi0_loc < 1).all()
        assert algo.pi0_scale.shape == (25,)
        assert (algo.pi0_scale > 0).all()

    def test_global_pi0_override_is_scalar(self) -> None:
        # pi0_per_item=False collapses pi0 to a single shared scalar.
        rm, sids, iids = self._zero_inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15
        )
        algo = self._build(epochs=20, pi0_per_item=False)
        algo.fit(rm, sids, iids)
        assert algo.pi0_loc.ndim == 0
        assert 0 < float(algo.pi0_loc) < 1
        assert algo.pi0_scale.ndim == 0

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        30 subjects x 120 items at YAML default epochs, with 15% of
        cells stamped to exact 0 to exercise the ZIB likelihood.
        Spearman > 0.95 is the bar (slightly looser than 1PL / Beta3
        because the zero-stamping destroys some of the original ability
        signal in those cells).
        """
        rm, sids, iids = self._zero_inflated_matrix(
            seed=0, n_subjects=30, n_items=120, zero_frac=0.15
        )
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        gt_theta = d.metas_dict["ground_truth"]["theta"]
        r = self._build().fit(rm, sids, iids)
        theta = gt_theta_aligned(r.subject_ids, gt_theta)
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.95, f"BetaBernoulliIrt recovery rho={rho:.4f} below 0.95"

    def test_shape_mismatch_raises(self) -> None:
        rm, sids, iids = self._zero_inflated_matrix(
            seed=0, n_subjects=5, n_items=10, zero_frac=0.15
        )
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(rm, sids[:3], iids)

    def test_out_of_range_raises(self) -> None:
        rm, sids, iids = self._zero_inflated_matrix(
            seed=0, n_subjects=5, n_items=10, zero_frac=0.15
        )
        bad = rm.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, sids, iids)
