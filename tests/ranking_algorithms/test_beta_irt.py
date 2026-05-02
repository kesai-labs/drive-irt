"""Tests for ``alpasim_metric.ranking_algorithms.beta_irt``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import BetaIrt
from tests.ranking_algorithms.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestBetaIrt:
    """Beta-1PL IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> BetaIrt:
        algo = build_algo("beta_irt", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, BetaIrt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, IRTSyntheticDataset, BetaIrt]:
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = TestBetaIrt._build(epochs=epochs)
        r = algo.fit(d.response_matrix, d.subject_ids, d.item_ids)
        return r, d, algo

    def test_output_shapes(self) -> None:
        r, _, _ = self._fit_small()
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        r, _, _ = self._fit_small()
        assert (np.diff(r.scores) <= 0).all()

    def test_item_ids_preserved_in_caller_order(self) -> None:
        r, d, _ = self._fit_small()
        assert r.item_ids == d.item_ids

    def test_uncertainty_populated_and_positive(self) -> None:
        r, _, _ = self._fit_small()
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_difficulty_dtype_float32(self) -> None:
        r, _, _ = self._fit_small()
        assert r.difficulties.dtype == np.float32

    def test_records_best_loss(self) -> None:
        _, _, algo = self._fit_small()
        assert np.isfinite(algo.best_loss)

    def test_per_item_phi_surfaced_as_discriminations(self) -> None:
        # The default YAML uses per-item phi: the fitted posterior surfaces
        # on the result as discriminations (matching Beta3's convention)
        # and skips the scalar phi_posterior_* attributes used in the
        # global override. phi is on the natural (post-exp) scale and
        # must be strictly positive.
        r, _, algo = self._fit_small()
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert (r.discriminations > 0).all()
        assert r.discrimination_uncertainty is not None
        assert r.discrimination_uncertainty.shape == (25,)
        assert (r.discrimination_uncertainty > 0).all()
        assert not hasattr(algo, "phi_posterior_loc")
        assert not hasattr(algo, "phi_posterior_scale")

    def test_global_phi_override_is_scalar(self) -> None:
        # phi_per_item=False collapses phi to a single shared scalar.
        # The posterior surfaces as scalar attributes on the algo (read
        # by __main__ to write phi.txt) and discriminations on the
        # result are None.
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = self._build(epochs=20, phi_per_item=False)
        r = algo.fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert isinstance(algo.phi_posterior_loc, float)
        assert isinstance(algo.phi_posterior_scale, float)
        assert algo.phi_posterior_loc > 0
        assert algo.phi_posterior_scale > 0
        assert r.discriminations is None
        assert r.discrimination_uncertainty is None

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        Same recipe as the 1PL recovery test (30 subjects x 120 items at
        epochs=800, seed=0). The Beta likelihood adds one global nuisance
        scalar phi but no per-item discrimination, so the bar stays at
        rho > 0.98.
        """
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        r = self._build(epochs=800).fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.98, f"BetaIrt recovery rho={rho:.4f} below 0.98"

    def test_shape_mismatch_raises(self) -> None:
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_out_of_range_raises(self) -> None:
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)
