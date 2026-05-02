"""Tests for ``alpasim_metric.ranking_algorithms.beta3_irt``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import Beta3Irt
from tests.ranking_algorithms.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestBeta3Irt:
    """Beta3-IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> Beta3Irt:
        algo = build_algo("beta3_irt", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, Beta3Irt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, IRTSyntheticDataset, Beta3Irt]:
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = TestBeta3Irt._build(epochs=epochs)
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

    def test_scores_and_difficulties_in_unit_interval(self) -> None:
        # Beta3-IRT puts theta and delta through a sigmoid, so they must
        # land strictly in (0, 1).
        r, _, _ = self._fit_small()
        assert (r.scores > 0).all() and (r.scores < 1).all()
        assert (r.difficulties > 0).all() and (r.difficulties < 1).all()

    def test_difficulty_dtype_float32(self) -> None:
        r, _, _ = self._fit_small()
        assert r.difficulties.dtype == np.float32

    def test_records_best_loss(self) -> None:
        _, _, algo = self._fit_small()
        assert np.isfinite(algo.best_loss)

    def test_per_item_gamma_surfaced_as_discriminations(self) -> None:
        # The default YAML follows the AISTATS paper: each item gets its
        # own gamma_n. The fit surfaces it on the result as discriminations
        # (matching 2PL's convention) and skips the scalar gamma_posterior_*
        # attributes used in the global override. gamma lives on the real
        # line, so we do not assert positivity, only positive std.
        r, _, algo = self._fit_small()
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert r.discrimination_uncertainty is not None
        assert r.discrimination_uncertainty.shape == (25,)
        assert (r.discrimination_uncertainty > 0).all()
        assert not hasattr(algo, "gamma_posterior_loc")
        assert not hasattr(algo, "gamma_posterior_scale")

    def test_global_gamma_override_is_scalar(self) -> None:
        # gamma_per_item=False collapses gamma to a single shared scalar.
        # The posterior surfaces as scalar attributes on the algo (read
        # by __main__ to write gamma.txt) and discriminations on the
        # result are None.
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = self._build(epochs=20, gamma_per_item=False)
        r = algo.fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert isinstance(algo.gamma_posterior_loc, float)
        assert isinstance(algo.gamma_posterior_scale, float)
        assert algo.gamma_posterior_scale > 0
        assert r.discriminations is None
        assert r.discrimination_uncertainty is None

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        On 30 subjects x 120 items at the YAML default epochs=1000, seed=0
        gives Spearman rho ~= 0.99 under the paper-faithful recipe
        (per-item gamma_n + data-informed delta prior). The threshold
        leaves a small margin for cross-platform float-point variation
        under ``torch.use_deterministic_algorithms(warn_only=True)``.
        """
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        # No epochs override: use the YAML default (1000).
        r = self._build().fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.98, f"Beta3Irt recovery rho={rho:.4f} below 0.98"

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
