"""Tests for alpasim_metric.datasets.synthetic."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import SyntheticDataset


class TestSyntheticDataset:
    def test_shape(self) -> None:
        d = SyntheticDataset(n_subjects=8, n_items=20, seed=0)
        d.load()
        assert d.response_matrix.shape == (8, 20)

    def test_dtype(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        assert d.response_matrix.dtype == np.float32

    def test_range(self) -> None:
        d = SyntheticDataset(n_subjects=20, n_items=100, seed=0)
        d.load()
        assert d.response_matrix.min() >= 0.0
        assert d.response_matrix.max() <= 1.0

    def test_ids(self) -> None:
        d = SyntheticDataset(n_subjects=3, n_items=5, seed=0)
        d.load()
        assert d.subject_ids == ["subject_0", "subject_1", "subject_2"]
        assert d.item_ids == ["item_0", "item_1", "item_2", "item_3", "item_4"]

    def test_ground_truth_shapes(self) -> None:
        d = SyntheticDataset(n_subjects=7, n_items=15, seed=0)
        d.load()
        gt = d.metas_dict["ground_truth"]
        assert gt["theta"].shape == (7,)
        assert gt["beta"].shape == (15,)

    def test_ground_truth_range(self) -> None:
        d = SyntheticDataset(n_subjects=50, n_items=200, seed=1)
        d.load()
        gt = d.metas_dict["ground_truth"]
        assert gt["theta"].min() >= 0.0 and gt["theta"].max() <= 1.0
        assert gt["beta"].min() >= 0.0 and gt["beta"].max() <= 1.0

    def test_reproducible(self) -> None:
        d1 = SyntheticDataset(n_subjects=10, n_items=30, seed=42)
        d1.load()
        d2 = SyntheticDataset(n_subjects=10, n_items=30, seed=42)
        d2.load()
        np.testing.assert_array_equal(d1.response_matrix, d2.response_matrix)
        np.testing.assert_array_equal(
            d1.metas_dict["ground_truth"]["theta"],
            d2.metas_dict["ground_truth"]["theta"],
        )

    def test_different_seeds_differ(self) -> None:
        d1 = SyntheticDataset(n_subjects=10, n_items=30, seed=0)
        d1.load()
        d2 = SyntheticDataset(n_subjects=10, n_items=30, seed=1)
        d2.load()
        assert not np.array_equal(d1.response_matrix, d2.response_matrix)

    def test_ability_difficulty_correlation(self) -> None:
        """Higher-ability subjects should score higher on average."""
        d = SyntheticDataset(n_subjects=100, n_items=500, seed=0)
        d.load()
        mean_scores = d.response_matrix.mean(axis=1)
        theta = d.metas_dict["ground_truth"]["theta"]
        rho, _ = spearmanr(theta, mean_scores)
        assert rho > 0.9

    def test_item_difficulty_correlation(self) -> None:
        """Harder items (higher beta) should yield lower mean scores."""
        d = SyntheticDataset(n_subjects=100, n_items=500, seed=0)
        d.load()
        mean_scores = d.response_matrix.mean(axis=0)
        beta = d.metas_dict["ground_truth"]["beta"]
        rho, _ = spearmanr(beta, mean_scores)
        assert rho < -0.9
