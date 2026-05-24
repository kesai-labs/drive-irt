"""Tests for ``IRTSyntheticDataset`` (in ``drive_irt.datasets.synthetic.dataset``)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from drive_irt.datasets.synthetic import IRTSyntheticDataset


class TestIRTSyntheticDataset:
    """Beta mode (default): Uniform(-1, 1) latents, Beta(mu*phi, (1-mu)*phi)."""

    def test_shape(self) -> None:
        d = IRTSyntheticDataset(n_subjects=8, n_items=20, seed=0)
        d.load()
        assert d.response_matrix.shape == (8, 20)

    def test_dtype(self) -> None:
        d = IRTSyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        assert d.response_matrix.dtype == np.float32

    def test_strictly_in_open_interval(self) -> None:
        """Beta mode keeps every cell strictly inside (0, 1)."""
        d = IRTSyntheticDataset(n_subjects=20, n_items=100, seed=0)
        d.load()
        rm = d.response_matrix
        assert rm.min() > 0.0
        assert rm.max() < 1.0

    def test_ids(self) -> None:
        d = IRTSyntheticDataset(n_subjects=3, n_items=5, seed=0)
        d.load()
        assert d.subject_ids == ["subject_0", "subject_1", "subject_2"]
        assert d.item_ids == ["item_0", "item_1", "item_2", "item_3", "item_4"]

    def test_ground_truth_shapes(self) -> None:
        d = IRTSyntheticDataset(n_subjects=7, n_items=15, seed=0)
        d.load()
        gt = d.metas_dict["ground_truth"]
        assert gt["theta"].shape == (7,)
        assert gt["beta"].shape == (15,)

    def test_ground_truth_range(self) -> None:
        d = IRTSyntheticDataset(n_subjects=50, n_items=200, seed=1)
        d.load()
        gt = d.metas_dict["ground_truth"]
        assert gt["theta"].min() >= -1.0 and gt["theta"].max() <= 1.0
        assert gt["beta"].min() >= -1.0 and gt["beta"].max() <= 1.0

    def test_reproducible(self) -> None:
        d1 = IRTSyntheticDataset(n_subjects=10, n_items=30, seed=42)
        d1.load()
        d2 = IRTSyntheticDataset(n_subjects=10, n_items=30, seed=42)
        d2.load()
        np.testing.assert_array_equal(d1.response_matrix, d2.response_matrix)
        np.testing.assert_array_equal(
            d1.metas_dict["ground_truth"]["theta"],
            d2.metas_dict["ground_truth"]["theta"],
        )

    def test_different_seeds_differ(self) -> None:
        d1 = IRTSyntheticDataset(n_subjects=10, n_items=30, seed=0)
        d1.load()
        d2 = IRTSyntheticDataset(n_subjects=10, n_items=30, seed=1)
        d2.load()
        assert not np.array_equal(d1.response_matrix, d2.response_matrix)

    def test_ability_difficulty_correlation(self) -> None:
        """Higher-ability subjects should score higher on average."""
        d = IRTSyntheticDataset(n_subjects=100, n_items=500, seed=0)
        d.load()
        mean_scores = d.response_matrix.mean(axis=1)
        theta = d.metas_dict["ground_truth"]["theta"]
        rho, _ = spearmanr(theta, mean_scores)
        assert rho > 0.9

    def test_item_difficulty_correlation(self) -> None:
        """Harder items (higher beta) should yield lower mean scores."""
        d = IRTSyntheticDataset(n_subjects=100, n_items=500, seed=0)
        d.load()
        mean_scores = d.response_matrix.mean(axis=0)
        beta = d.metas_dict["ground_truth"]["beta"]
        rho, _ = spearmanr(beta, mean_scores)
        assert rho < -0.9

    def test_invalid_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            IRTSyntheticDataset(n_subjects=4, n_items=8, seed=0, mode="bogus")

    def test_threshold_binarizes(self) -> None:
        """threshold collapses the beta matrix to {0, 1} via score >= threshold."""
        d = IRTSyntheticDataset(n_subjects=10, n_items=30, seed=0, threshold=0.5)
        d.load()
        assert set(np.unique(d.response_matrix)).issubset({0.0, 1.0})

    def test_threshold_poisson_raises(self) -> None:
        with pytest.raises(ValueError):
            IRTSyntheticDataset(
                n_subjects=4, n_items=8, seed=0, mode="poisson", threshold=0.5
            )


class TestIRTSyntheticPoissonDataset:
    """Poisson mode produces non-negative integer count data."""

    def test_shape_and_dtype(self) -> None:
        d = IRTSyntheticDataset(n_subjects=8, n_items=20, seed=0, mode="poisson")
        d.load()
        assert d.response_matrix.shape == (8, 20)
        assert d.response_matrix.dtype == np.float32

    def test_non_negative_integer_counts(self) -> None:
        d = IRTSyntheticDataset(n_subjects=20, n_items=100, seed=0, mode="poisson")
        d.load()
        rm = d.response_matrix
        assert rm.min() >= 0.0
        assert np.all(rm == np.floor(rm))

    def test_ground_truth_shapes_poisson(self) -> None:
        d = IRTSyntheticDataset(n_subjects=7, n_items=15, seed=0, mode="poisson")
        d.load()
        gt = d.metas_dict["ground_truth"]
        assert gt["theta"].shape == (7,)
        assert gt["beta"].shape == (15,)

    def test_reproducible_poisson(self) -> None:
        d1 = IRTSyntheticDataset(n_subjects=10, n_items=30, seed=42, mode="poisson")
        d1.load()
        d2 = IRTSyntheticDataset(n_subjects=10, n_items=30, seed=42, mode="poisson")
        d2.load()
        np.testing.assert_array_equal(d1.response_matrix, d2.response_matrix)

    def test_higher_ability_means_fewer_infractions(self) -> None:
        """Under lambda = exp(beta - theta), theta and counts should anti-correlate."""
        d = IRTSyntheticDataset(n_subjects=100, n_items=500, seed=0, mode="poisson")
        d.load()
        mean_counts = d.response_matrix.mean(axis=1)
        theta = d.metas_dict["ground_truth"]["theta"]
        rho, _ = spearmanr(theta, mean_counts)
        assert rho < -0.9

    def test_harder_items_have_more_infractions(self) -> None:
        d = IRTSyntheticDataset(n_subjects=100, n_items=500, seed=0, mode="poisson")
        d.load()
        mean_counts = d.response_matrix.mean(axis=0)
        beta = d.metas_dict["ground_truth"]["beta"]
        rho, _ = spearmanr(beta, mean_counts)
        assert rho > 0.9

    def test_poisson_with_inflation_raises(self) -> None:
        with pytest.raises(ValueError):
            IRTSyntheticDataset(
                n_subjects=4,
                n_items=8,
                seed=0,
                mode="poisson",
                zero_inflation_rate=0.1,
            )


class TestIRTSyntheticInflated:
    """Beta mode plus mutually-exclusive Bernoulli zero- and one-spikes."""

    def test_shape_and_range(self) -> None:
        d = IRTSyntheticDataset(
            n_subjects=8,
            n_items=20,
            seed=0,
            zero_inflation_rate=0.15,
            one_inflation_rate=0.01,
        )
        d.load()
        rm = d.response_matrix
        assert rm.shape == (8, 20)
        assert rm.min() >= 0.0 and rm.max() <= 1.0

    def test_zero_inflation_rate(self) -> None:
        d = IRTSyntheticDataset(
            n_subjects=200,
            n_items=400,
            seed=0,
            zero_inflation_rate=0.15,
            one_inflation_rate=0.0,
        )
        d.load()
        rate = float((d.response_matrix == 0).mean())
        # Empirical zero rate has a tiny natural Beta tail (~1pp) on top
        # of the Bernoulli stamping rate; allow generous slack.
        assert 0.14 < rate < 0.20

    def test_one_inflation_rate(self) -> None:
        d = IRTSyntheticDataset(
            n_subjects=200,
            n_items=400,
            seed=0,
            zero_inflation_rate=0.0,
            one_inflation_rate=0.15,
        )
        d.load()
        rate = float((d.response_matrix == 1).mean())
        # Symmetric to the zero test: a small natural Beta tail at 1
        # rides on top of the Bernoulli stamping rate.
        assert 0.14 < rate < 0.20

    def test_combined_inflation_rates(self) -> None:
        d = IRTSyntheticDataset(
            n_subjects=200,
            n_items=400,
            seed=0,
            zero_inflation_rate=0.15,
            one_inflation_rate=0.01,
        )
        d.load()
        rm = d.response_matrix
        zero_rate = float((rm == 0).mean())
        one_rate = float((rm == 1).mean())
        assert 0.14 < zero_rate < 0.20
        # The one-spike is small, so the natural Beta tail is a larger
        # fraction of the total: allow 0.5pp on either side.
        assert 0.005 < one_rate < 0.025

    def test_zero_inflation_rate_validation(self) -> None:
        with pytest.raises(ValueError):
            IRTSyntheticDataset(
                n_subjects=5,
                n_items=10,
                seed=0,
                zero_inflation_rate=1.0,
                one_inflation_rate=0.0,
            )

    def test_one_inflation_rate_validation(self) -> None:
        with pytest.raises(ValueError):
            IRTSyntheticDataset(
                n_subjects=5,
                n_items=10,
                seed=0,
                zero_inflation_rate=0.0,
                one_inflation_rate=1.0,
            )

    def test_sum_validation(self) -> None:
        with pytest.raises(ValueError):
            IRTSyntheticDataset(
                n_subjects=5,
                n_items=10,
                seed=0,
                zero_inflation_rate=0.6,
                one_inflation_rate=0.5,
            )
