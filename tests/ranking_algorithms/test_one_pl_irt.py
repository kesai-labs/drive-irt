"""Tests for ``alpasim_metric.ranking_algorithms.one_pl_irt``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import OnePLIrt
from tests.ranking_algorithms.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestOnePLIrt:
    """1PL IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> OnePLIrt:
        algo = build_algo("1pl_irt", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, OnePLIrt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, IRTSyntheticDataset]:
        # 20 epochs is enough to populate posterior params for structural
        # checks; convergence is tested separately in the recovery test.
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = TestOnePLIrt._build(epochs=epochs).fit(
            d.response_matrix, d.subject_ids, d.item_ids
        )
        return r, d

    def test_output_shapes(self) -> None:
        r, _ = self._fit_small()
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        r, _ = self._fit_small()
        assert (np.diff(r.scores) <= 0).all()

    def test_item_ids_preserved_in_caller_order(self) -> None:
        r, d = self._fit_small()
        assert r.item_ids == d.item_ids

    def test_uncertainty_populated_and_positive(self) -> None:
        r, _ = self._fit_small()
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_difficulty_dtype_float32(self) -> None:
        r, _ = self._fit_small()
        assert r.difficulties.dtype == np.float32

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        On 30 subjects x 120 items at epochs=800 / threshold=0.7, seed=0
        gives Spearman rho ~= 0.96. The threshold leaves a small margin
        for cross-platform float-point variation under
        ``torch.use_deterministic_algorithms(warn_only=True)``.
        """
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        r = self._build(epochs=800).fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.96, f"OnePLIrt recovery rho={rho:.4f} below 0.96"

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
