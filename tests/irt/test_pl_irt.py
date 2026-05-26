"""Tests for ``drive_irt.irt.pl_irt``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from drive_irt.datasets.synthetic import IRTSyntheticDataset
from drive_irt.irt import PLIrt
from tests.irt.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)

# Thin presets over the merged PLIrt: 1pl_irt pins fix_discrimination=true,
# 2pl_irt fix_discrimination=false. Structural checks hold for both.
_PRESETS = ["1pl_irt", "2pl_irt"]


class TestPLIrt:
    """Unified 1PL/2PL IRT: structural checks and synthetic recovery on CPU."""

    @staticmethod
    def _build(preset: str, **overrides: Any) -> PLIrt:
        algo = build_algo(preset, **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, PLIrt)
        return algo

    @staticmethod
    def _fit_small(preset: str, epochs: int = 20) -> tuple[Any, IRTSyntheticDataset]:
        # 20 epochs is enough to populate posterior params for structural
        # checks; convergence is tested separately in the recovery test.
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0, threshold=0.7)
        d.load()
        r = TestPLIrt._build(preset, epochs=epochs).fit(
            d.response_matrix, d.subject_ids, d.item_ids
        )
        return r, d

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_output_shapes(self, preset: str) -> None:
        r, _ = self._fit_small(preset)
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_subjects_sorted_best_first(self, preset: str) -> None:
        r, _ = self._fit_small(preset)
        assert (np.diff(r.scores) <= 0).all()

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_item_ids_preserved_in_caller_order(self, preset: str) -> None:
        r, d = self._fit_small(preset)
        assert r.item_ids == d.item_ids

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_uncertainty_populated_and_positive(self, preset: str) -> None:
        r, _ = self._fit_small(preset)
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_difficulty_dtype_float32(self, preset: str) -> None:
        r, _ = self._fit_small(preset)
        assert r.difficulties.dtype == np.float32

    def test_1pl_has_no_discrimination(self) -> None:
        # fix_discrimination=True holds a_n = 1, so none is surfaced.
        r, _ = self._fit_small("1pl_irt")
        assert r.discriminations is None
        assert r.discrimination_uncertainty is None

    def test_2pl_discrimination_surfaced(self) -> None:
        # The whole point of 2PL (fix_discrimination=False) is the per-item discrimination
        # axis; verify the result carries one strictly-positive value per item
        # with a matching std, in caller-provided item order.
        r, _ = self._fit_small("2pl_irt")
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert (r.discriminations > 0).all()
        assert r.discrimination_uncertainty is not None
        assert r.discrimination_uncertainty.shape == (25,)
        assert (r.discrimination_uncertainty > 0).all()

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_recovers_synthetic_ability_ranking(self, preset: str) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        On 30 subjects x 120 items at epochs=800, seed=0, both
        parameterizations give Spearman rho ~= 0.96. The 2PL adds N free
        discrimination parameters, so the bar stays at rho > 0.96 to leave
        headroom for the extra noise.
        """
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0, threshold=0.7)
        d.load()
        r = self._build(preset, epochs=800).fit(
            d.response_matrix, d.subject_ids, d.item_ids
        )
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.96, f"PLIrt({preset}) recovery rho={rho:.4f} below 0.96"

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_shape_mismatch_raises(self, preset: str) -> None:
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0, threshold=0.7)
        d.load()
        with pytest.raises(AssertionError):
            self._build(preset, epochs=10).fit(
                d.response_matrix, d.subject_ids[:3], d.item_ids
            )

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_non_binary_raises(self, preset: str) -> None:
        # PL allows {0, 1, NaN}; any other value must be rejected.
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0, threshold=0.7)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 0.5
        with pytest.raises(AssertionError):
            self._build(preset, epochs=10).fit(bad, d.subject_ids, d.item_ids)

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_nan_entries_treated_as_missing(self, preset: str) -> None:
        """Random NaN cells fit cleanly and produce finite results."""
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0, threshold=0.7)
        d.load()
        rm = d.response_matrix.copy()
        rng = np.random.default_rng(0)
        drop = rng.random(rm.shape) < 0.2  # ~20% missing
        rm[drop] = np.nan
        r = self._build(preset, epochs=20).fit(rm, d.subject_ids, d.item_ids)
        assert r.scores.shape == (10,)
        assert np.isfinite(r.scores).all()
        assert np.isfinite(r.difficulties).all()
        assert (r.score_uncertainty > 0).all()
        assert (r.difficulty_uncertainty > 0).all()
        assert r.best_loss is not None and np.isfinite(r.best_loss)

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_nan_recovers_synthetic_ranking(self, preset: str) -> None:
        """20% missing-at-random still recovers a strong ability ranking."""
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0, threshold=0.7)
        d.load()
        rm = d.response_matrix.copy()
        rng = np.random.default_rng(0)
        rm[rng.random(rm.shape) < 0.2] = np.nan
        r = self._build(preset, epochs=800).fit(rm, d.subject_ids, d.item_ids)
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        # Same dataset without NaN hits rho > 0.96; allow a modest drop for
        # the missing-data noise.
        assert rho > 0.90, f"PLIrt({preset}) with NaN recovery rho={rho:.4f} below 0.90"

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_all_nan_row_raises(self, preset: str) -> None:
        # A subject with no observed responses is unidentifiable.
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0, threshold=0.7)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, :] = np.nan
        with pytest.raises(AssertionError, match="subject"):
            self._build(preset, epochs=10).fit(bad, d.subject_ids, d.item_ids)

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_all_nan_column_raises(self, preset: str) -> None:
        # An item with no observed responses is unidentifiable.
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0, threshold=0.7)
        d.load()
        bad = d.response_matrix.copy()
        bad[:, 0] = np.nan
        with pytest.raises(AssertionError, match="item"):
            self._build(preset, epochs=10).fit(bad, d.subject_ids, d.item_ids)

    @pytest.mark.parametrize("preset", _PRESETS)
    def test_too_few_observations_raises(self, preset: str) -> None:
        """n_obs < n_params (S+N for 1PL, S+2N for 2PL) must raise."""
        # 4x4: 1PL needs 8 params, 2PL needs 12. A 4-cell diagonal touches
        # every row and every column but stays well below both thresholds.
        d = IRTSyntheticDataset(n_subjects=4, n_items=4, seed=0, threshold=0.7)
        d.load()
        sparse = np.full_like(d.response_matrix, np.nan)
        for i in range(4):
            sparse[i, i] = d.response_matrix[i, i]
        with pytest.raises(AssertionError, match="too few observations"):
            self._build(preset, epochs=10).fit(sparse, d.subject_ids, d.item_ids)
