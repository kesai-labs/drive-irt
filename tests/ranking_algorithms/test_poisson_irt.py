"""Tests for ``alpasim_metric.ranking_algorithms.poisson_irt``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import IRTSyntheticDataset
from alpasim_metric.ranking_algorithms import PoissonIrt
from tests.ranking_algorithms.helpers import (
    IRT_OVERRIDES,
    build_algo,
    gt_theta_aligned,
)


class TestPoissonIrt:
    """Poisson IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> PoissonIrt:
        algo = build_algo("poisson_irt", **IRT_OVERRIDES, **overrides)
        assert isinstance(algo, PoissonIrt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, IRTSyntheticDataset]:
        d = IRTSyntheticDataset(n_subjects=10, n_items=25, seed=0, mode="poisson")
        d.load()
        r = TestPoissonIrt._build(epochs=epochs).fit(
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

        On 30 subjects x 120 items at the YAML default epochs=1000,
        seed=0 gives Spearman rho ~= 0.99. Higher theta is better
        (= fewer infractions) under the Poisson likelihood.
        """
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0, mode="poisson")
        d.load()
        r = self._build().fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.98, f"PoissonIrt recovery rho={rho:.4f} below 0.98"

    def test_more_infractions_means_worse_score(self) -> None:
        """Subjects with more infractions on average should rank lower.

        The whole point of the Poisson model under "more = worse" is
        that the recovered ability falls as the per-subject mean count
        rises. We test that explicitly: rank-correlation between mean
        count and recovered theta should be strongly negative.
        """
        d = IRTSyntheticDataset(n_subjects=30, n_items=120, seed=0, mode="poisson")
        d.load()
        r = self._build().fit(d.response_matrix, d.subject_ids, d.item_ids)
        idx = [int(sid.split("_")[1]) for sid in r.subject_ids]
        mean_count_aligned = d.response_matrix.mean(axis=1)[idx]
        rho, _ = spearmanr(mean_count_aligned, r.scores)
        assert rho < -0.95, f"more-infractions/lower-score rho={rho:.4f}"

    def test_shape_mismatch_raises(self) -> None:
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0, mode="poisson")
        d.load()
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_negative_count_raises(self) -> None:
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0, mode="poisson")
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = -1.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)

    def test_non_integer_count_raises(self) -> None:
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0, mode="poisson")
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 0.5
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)
