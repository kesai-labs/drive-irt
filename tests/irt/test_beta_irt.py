"""Tests for ``drive_irt.irt.beta_irt`` (zero-and-one-inflated Beta-1PL)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr

from drive_irt.datasets.synthetic import (
    IRTSyntheticDataset,
    ZeroOneInflatedSyntheticDataset,
)
from drive_irt.irt import BetaIrt
from tests.irt.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestBetaIrt:
    """Zero-and-one-inflated Beta-1PL IRT: structural checks and recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> BetaIrt:
        algo = build_algo("beta_irt", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, BetaIrt)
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
    def _fit_small(epochs: int = 20) -> tuple[Any, list[str], list[str], BetaIrt]:
        rm, sids, iids = TestBetaIrt._inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15, one_frac=0.10
        )
        algo = TestBetaIrt._build(epochs=epochs)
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

    def test_item_ids_preserved_in_caller_order(self) -> None:
        r, _, iids, _ = self._fit_small()
        assert r.item_ids == iids

    def test_uncertainty_populated_and_positive(self) -> None:
        r, _, _, _ = self._fit_small()
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_difficulty_dtype_float32(self) -> None:
        r, _, _, _ = self._fit_small()
        assert r.difficulties.dtype == np.float32

    def test_records_best_loss(self) -> None:
        r, _, _, _ = self._fit_small()
        assert np.isfinite(r.best_loss)

    def test_per_item_phi_surfaced_as_precision(self) -> None:
        # Per-item phi: the fitted posterior surfaces on the result as
        # precision (Beta concentration, not a discrimination slope). phi
        # is on the natural (post-exp) scale and must be strictly positive.
        r, _, _, _ = self._fit_small()
        assert r.precision is not None
        assert r.precision.shape == (25,)
        assert (r.precision > 0).all()
        assert r.precision_uncertainty is not None
        assert r.precision_uncertainty.shape == (25,)
        assert (r.precision_uncertainty > 0).all()
        # discriminations slot stays empty for the 1PL Beta likelihood.
        assert r.discriminations is None
        assert r.discrimination_uncertainty is None

    def test_per_item_pi0_pi1_surfaced_on_result(self) -> None:
        # pi0 and pi1 always ride on the result as length-N probability
        # arrays in (0, 1).
        r, _, _, _ = self._fit_small()
        assert r.pi0_loc.shape == (25,)
        assert (r.pi0_loc > 0).all()
        assert (r.pi0_loc < 1).all()
        assert r.pi0_scale.shape == (25,)
        assert (r.pi0_scale > 0).all()
        assert r.pi1_loc.shape == (25,)
        assert (r.pi1_loc > 0).all()
        assert (r.pi1_loc < 1).all()
        assert r.pi1_scale.shape == (25,)
        assert (r.pi1_scale > 0).all()

    def test_recovers_synthetic_ability_ranking_clean(self) -> None:
        """Recovery on a clean Beta-1PL synthetic (no inflation).

        30 subjects x 120 items at YAML default epochs. BetaIrt should
        still rank-recover ability when its zero / one spike components
        have nothing to lock onto, because pi0 and pi1 just collapse toward
        zero. Spearman > 0.95.
        """
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        r = self._build().fit(
            d.response_matrix.astype(np.float32),
            list(d.subject_ids),
            list(d.item_ids),
        )
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.95, f"BetaIrt clean recovery rho={rho:.4f} below 0.95"

    def test_recovers_synthetic_ability_ranking_inflated(self) -> None:
        """Recovery with 15% zero / 10% one inflation.

        30 subjects x 120 items at YAML default epochs. Boundary stamping
        destroys some of the original ability signal in those cells, so the
        bar is the same Spearman > 0.95 as the clean case (the inflated
        likelihood is built to absorb the spikes).
        """
        d = ZeroOneInflatedSyntheticDataset(
            n_subjects=30,
            n_items=120,
            seed=0,
            zero_inflation_rate=0.15,
            one_inflation_rate=0.10,
        )
        d.load()
        r = self._build().fit(
            d.response_matrix.astype(np.float32),
            list(d.subject_ids),
            list(d.item_ids),
        )
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.95, f"BetaIrt inflated recovery rho={rho:.4f} below 0.95"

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
