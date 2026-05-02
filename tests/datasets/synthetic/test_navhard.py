"""Tests for ``alpasim_metric.datasets.synthetic.navhard``."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import NavhardSyntheticDataset


class TestNavhardSyntheticDataset:
    """NavHard-like Beta-1PL responses with optional zero spike."""

    def test_shape_and_range(self) -> None:
        d = NavhardSyntheticDataset(n_subjects=8, n_items=20, seed=0)
        d.load()
        rm = d.response_matrix
        assert rm.shape == (8, 20)
        assert rm.min() >= 0.0 and rm.max() <= 1.0
        assert rm.dtype == np.float32

    def test_ground_truth_real_line(self) -> None:
        # Latents are Normal(0, 1) on the real line, not Uniform(0, 1).
        d = NavhardSyntheticDataset(n_subjects=200, n_items=400, seed=0)
        d.load()
        gt = d.metas_dict["ground_truth"]
        assert gt["theta"].shape == (200,)
        assert gt["beta"].shape == (400,)
        assert -0.3 < float(gt["theta"].mean()) < 0.3
        assert 0.85 < float(gt["theta"].std()) < 1.15

    def test_zero_inflation_rate(self) -> None:
        d = NavhardSyntheticDataset(
            n_subjects=200, n_items=400, seed=0, zero_inflation_rate=0.094
        )
        d.load()
        rate = float((d.response_matrix == 0).mean())
        # Empirical rate matches the configured Bernoulli rate within 1pp.
        assert 0.084 < rate < 0.104

    def test_higher_ability_higher_score(self) -> None:
        d = NavhardSyntheticDataset(n_subjects=100, n_items=500, seed=0)
        d.load()
        mean_scores = d.response_matrix.mean(axis=1)
        theta = d.metas_dict["ground_truth"]["theta"]
        rho, _ = spearmanr(theta, mean_scores)
        assert rho > 0.9

    def test_phi_validation(self) -> None:
        with pytest.raises(ValueError):
            NavhardSyntheticDataset(n_subjects=4, n_items=8, seed=0, phi=0.0)
