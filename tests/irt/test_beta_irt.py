"""Tests for ``drive_irt.irt.beta_irt`` (Molenaar 2022 zero-and-one-inflated Beta-IRT)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import spearmanr

from drive_irt.datasets.synthetic import IRTSyntheticDataset
from drive_irt.irt import BetaIrt
from tests.irt.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestBetaIrt:
    """Molenaar zero-and-one-inflated Beta-IRT (2PL): structural checks and recovery on CPU."""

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
        d = IRTSyntheticDataset(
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

    def test_per_item_dispersion_surfaced_as_precision(self) -> None:
        # The natural-scale dispersion o'_i = exp(o_i / 2) rides on the
        # result's ``precision`` field; positive by construction.
        r, _, _, _ = self._fit_small()
        assert r.precision is not None
        assert r.precision.shape == (25,)
        assert (r.precision > 0).all()
        assert r.precision_uncertainty is not None
        assert r.precision_uncertainty.shape == (25,)
        assert (r.precision_uncertainty > 0).all()

    def test_per_item_discrimination_populated(self) -> None:
        # 2PL: discriminations a_i = exp(loc_log_a) ride on the base
        # PosteriorSummary.discriminations slot; positive by construction.
        r, _, _, _ = self._fit_small()
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert (r.discriminations > 0).all()
        assert r.discrimination_uncertainty is not None
        assert r.discrimination_uncertainty.shape == (25,)
        assert (r.discrimination_uncertainty > 0).all()

    def test_per_item_g0_g1_surfaced_on_result(self) -> None:
        # GRM inflation thresholds: signed reals on the logit scale, with
        # g1 > g0 enforced by the g1 = g0 + softplus(g1_raw) parameterization.
        r, _, _, _ = self._fit_small()
        assert r.g0_loc.shape == (25,)
        assert r.g0_scale.shape == (25,)
        assert (r.g0_scale > 0).all()
        assert r.g1_loc.shape == (25,)
        assert r.g1_scale.shape == (25,)
        assert (r.g1_scale > 0).all()
        assert (r.g1_loc > r.g0_loc).all()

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
        d = IRTSyntheticDataset(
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
        # Allowed values are [0, 1] or NaN; anything else must be rejected.
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=5, n_items=10, zero_frac=0.15, one_frac=0.10
        )
        bad = rm.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, sids, iids)

    def test_nan_entries_treated_as_missing(self) -> None:
        """Random NaN cells fit cleanly and produce finite results."""
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=10, n_items=25, zero_frac=0.15, one_frac=0.10
        )
        rng = np.random.default_rng(0)
        drop = rng.random(rm.shape) < 0.2  # ~20% missing
        rm[drop] = np.nan
        r = self._build(epochs=20).fit(rm, sids, iids)
        assert r.scores.shape == (10,)
        assert np.isfinite(r.scores).all()
        assert np.isfinite(r.difficulties).all()
        assert np.isfinite(r.precision).all()
        assert (r.score_uncertainty > 0).all()
        assert (r.difficulty_uncertainty > 0).all()
        assert r.best_loss is not None and np.isfinite(r.best_loss)

    def test_nan_recovers_synthetic_ability_ranking(self) -> None:
        """20% missing-at-random still recovers a strong ability ranking."""
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        rm = d.response_matrix.astype(np.float32).copy()
        rng = np.random.default_rng(0)
        rm[rng.random(rm.shape) < 0.2] = np.nan
        r = self._build().fit(rm, list(d.subject_ids), list(d.item_ids))
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.90, f"BetaIrt with NaN recovery rho={rho:.4f} below 0.90"

    def test_all_nan_row_raises(self) -> None:
        # A subject with no observed responses is unidentifiable.
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=5, n_items=10, zero_frac=0.0, one_frac=0.0
        )
        rm[0, :] = np.nan
        with pytest.raises(AssertionError, match="subject"):
            self._build(epochs=10).fit(rm, sids, iids)

    def test_all_nan_column_raises(self) -> None:
        # An item with no observed responses is unidentifiable.
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=5, n_items=10, zero_frac=0.0, one_frac=0.0
        )
        rm[:, 0] = np.nan
        with pytest.raises(AssertionError, match="item"):
            self._build(epochs=10).fit(rm, sids, iids)

    def test_too_few_observations_raises(self) -> None:
        """n_obs < S + 5N (Molenaar Beta-IRT parameter count) must raise."""
        # 4x4: 5N + S = 24 params; a 4-cell diagonal (every row, every col)
        # has 4 observations and clears the row/col guards but not n_params.
        rm, sids, iids = self._inflated_matrix(
            seed=0, n_subjects=4, n_items=4, zero_frac=0.0, one_frac=0.0
        )
        sparse = np.full_like(rm, np.nan)
        for i in range(4):
            sparse[i, i] = rm[i, i]
        with pytest.raises(AssertionError, match="too few observations"):
            self._build(epochs=10).fit(sparse, sids, iids)
