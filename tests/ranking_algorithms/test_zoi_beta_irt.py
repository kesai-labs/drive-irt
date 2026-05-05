"""Tests for ``alpasim_metric.ranking_algorithms.zoi_beta_irt``."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import ZoiBetaIrt
from tests.ranking_algorithms.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestZoib:
    """Zero-and-one-inflated Beta-1PL IRT: structural checks and recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> ZoiBetaIrt:
        algo = build_algo("zoi_beta_irt", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, ZoiBetaIrt)
        return algo

    @staticmethod
    def _inflated_matrix(
        seed: int,
        n_subjects: int,
        n_items: int,
        zero_frac: float,
        one_frac: float = 0.0,
    ) -> tuple[npt.NDArray[np.float32], list[str], list[str]]:
        # Take a synthetic Beta-style response matrix and stamp a
        # zero_frac fraction of its cells to exactly 0 and a one_frac
        # fraction to exactly 1, giving the ZOIB likelihood both spikes
        # to find. Returns (matrix, subject_ids, item_ids) with
        # subject_<i> ids that align with the synthetic ground-truth
        # theta.
        d = IRTSyntheticDataset(n_subjects=n_subjects, n_items=n_items, seed=seed)
        d.load()
        rng = np.random.default_rng(seed)
        rm = d.response_matrix.copy()
        u = rng.random(rm.shape)
        zero_mask = u < zero_frac
        one_mask = (u >= zero_frac) & (u < zero_frac + one_frac)
        rm[zero_mask] = 0.0
        rm[one_mask] = 1.0
        return rm.astype(np.float32), list(d.subject_ids), list(d.item_ids)

    @staticmethod
    def _fit_small(
        epochs: int = 20,
    ) -> tuple[Any, list[str], list[str], ZoiBetaIrt]:
        rm, sids, iids = TestZoib._inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15, one_frac=0.10
        )
        algo = TestZoib._build(epochs=epochs)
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

    def test_per_item_pi0_pi1_surfaced_on_algo(self) -> None:
        # pi0 and pi1 cannot share the discriminations slot with phi,
        # so they always ride on the algo instance. Per-item arrays are
        # length-N probabilities in (0, 1).
        _, _, _, algo = self._fit_small()
        assert algo.pi0_loc.shape == (25,)
        assert (algo.pi0_loc > 0).all()
        assert (algo.pi0_loc < 1).all()
        assert algo.pi0_scale.shape == (25,)
        assert (algo.pi0_scale > 0).all()
        assert algo.pi1_loc.shape == (25,)
        assert (algo.pi1_loc > 0).all()
        assert (algo.pi1_loc < 1).all()
        assert algo.pi1_scale.shape == (25,)
        assert (algo.pi1_scale > 0).all()

    def test_global_inflation_override_is_scalar(self) -> None:
        # inflation_per_item=False collapses both pi0 and pi1 to single
        # shared scalars.
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15, one_frac=0.10
        )
        algo = self._build(epochs=20, inflation_per_item=False)
        algo.fit(rm, sids, iids)
        assert algo.pi0_loc.ndim == 0
        assert 0 < float(algo.pi0_loc) < 1
        assert algo.pi0_scale.ndim == 0
        assert algo.pi1_loc.ndim == 0
        assert 0 < float(algo.pi1_loc) < 1
        assert algo.pi1_scale.ndim == 0

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        30 subjects x 120 items at YAML default epochs, with 15% of
        cells stamped to exact 0 and 10% to exact 1 to exercise both
        spikes of the ZOIB likelihood. Spearman > 0.95 is the bar
        (slightly looser than 1PL / Beta3 because the boundary stamping
        destroys some of the original ability signal in those cells).
        """
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=30, n_items=120, zero_frac=0.15, one_frac=0.10
        )
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        gt_theta = d.metas_dict["ground_truth"]["theta"]
        r = self._build().fit(rm, sids, iids)
        theta = gt_theta_aligned(r.subject_ids, gt_theta)
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.95, f"ZoiBetaIrt recovery rho={rho:.4f} below 0.95"

    def test_shape_mismatch_raises(self) -> None:
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=5, n_items=10, zero_frac=0.15, one_frac=0.10
        )
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(rm, sids[:3], iids)

    def test_out_of_range_raises(self) -> None:
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=5, n_items=10, zero_frac=0.15, one_frac=0.10
        )
        bad = rm.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, sids, iids)
