"""Tests for ``alpasim_metric.ranking_algorithms.zoi_beta3_irt``."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import (
    IRTSyntheticDataset,
    ZeroOneInflatedSyntheticDataset,
)
from alpasim_metric.ranking_algorithms import ZoiBeta3Irt
from tests.ranking_algorithms.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestZoib3:
    """Zero-and-one-inflated Beta3-IRT: structural checks and recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> ZoiBeta3Irt:
        algo = build_algo("zoi_beta3_irt", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, ZoiBeta3Irt)
        return algo

    @staticmethod
    def _inflated_matrix(
        seed: int,
        n_subjects: int,
        n_items: int,
        zero_frac: float,
        one_frac: float = 0.0,
    ) -> tuple[npt.NDArray[np.float32], list[str], list[str]]:
        d = ZeroOneInflatedSyntheticDataset(
            n_subjects=n_subjects,
            n_items=n_items,
            seed=seed,
            zero_inflation_rate=zero_frac,
            one_inflation_rate=one_frac,
        )
        d.load()
        return (
            d.response_matrix.astype(np.float32),
            list(d.subject_ids),
            list(d.item_ids),
        )

    @staticmethod
    def _fit_small(
        epochs: int = 20,
    ) -> tuple[Any, list[str], list[str], ZoiBeta3Irt]:
        rm, sids, iids = TestZoib3._inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15, one_frac=0.10
        )
        algo = TestZoib3._build(epochs=epochs)
        r = algo.fit(rm, sids, iids)
        return r, sids, iids, algo

    def test_output_shapes(self) -> None:
        r, _, _, _ = self._fit_small()
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        r, _, _, _ = self._fit_small()
        assert (np.diff(r.scores) <= 0).all()

    def test_scores_and_difficulties_in_unit_interval(self) -> None:
        # Beta3 puts theta and delta through a sigmoid, so they must
        # land strictly in (0, 1).
        r, _, _, _ = self._fit_small()
        assert (r.scores > 0).all() and (r.scores < 1).all()
        assert (r.difficulties > 0).all() and (r.difficulties < 1).all()

    def test_uncertainty_populated_and_positive(self) -> None:
        r, _, _, _ = self._fit_small()
        assert r.score_uncertainty is not None
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert (r.difficulty_uncertainty > 0).all()

    def test_records_best_loss(self) -> None:
        _, _, _, algo = self._fit_small()
        assert np.isfinite(algo.best_loss)

    def test_per_item_gamma_surfaced_as_discriminations(self) -> None:
        r, _, _, algo = self._fit_small()
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert r.discrimination_uncertainty is not None
        assert (r.discrimination_uncertainty > 0).all()
        assert not hasattr(algo, "gamma_posterior_loc")

    def test_per_item_pi0_pi1_surfaced_on_algo(self) -> None:
        # pi0 / pi1 always ride on the algo instance (discriminations
        # is taken by gamma); per-item arrays are length-N in (0, 1).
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

    def test_global_gamma_and_inflation_overrides(self) -> None:
        # gamma_per_item=False AND inflation_per_item=False both
        # collapse their per-item vectors to single scalars.
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15, one_frac=0.10
        )
        algo = self._build(epochs=20, gamma_per_item=False, inflation_per_item=False)
        r = algo.fit(rm, sids, iids)
        assert isinstance(algo.gamma_posterior_loc, float)
        assert isinstance(algo.gamma_posterior_scale, float)
        assert algo.pi0_loc.ndim == 0
        assert 0 < float(algo.pi0_loc) < 1
        assert algo.pi1_loc.ndim == 0
        assert 0 < float(algo.pi1_loc) < 1
        assert r.discriminations is None

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability rank-correlates with ground truth.

        30x120 with 15% zero-inflation and 10% one-inflation on top,
        default YAML epochs. The bar is Spearman > 0.95 (looser than
        1PL/Beta-1PL recovery because the boundary-stamping destroys
        some of the original ability signal in those cells).
        """
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=30, n_items=120, zero_frac=0.15, one_frac=0.10
        )
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        r = self._build().fit(rm, sids, iids)
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.95, f"ZoiBeta3Irt recovery rho={rho:.4f} below 0.95"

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
