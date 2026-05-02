"""Tests for ``alpasim_metric.datasets.synthetic.zero_inflated``."""

from __future__ import annotations

import pytest

from alpasim_metric.datasets.synthetic import ZeroInflatedSyntheticDataset


class TestZeroInflatedSyntheticDataset:
    """Beta3 base draw plus a Bernoulli zero-spike on top."""

    def test_shape_and_range(self) -> None:
        d = ZeroInflatedSyntheticDataset(
            n_subjects=8, n_items=20, seed=0, zero_inflation_rate=0.15
        )
        d.load()
        rm = d.response_matrix
        assert rm.shape == (8, 20)
        assert rm.min() >= 0.0 and rm.max() <= 1.0

    def test_zero_inflation_rate(self) -> None:
        d = ZeroInflatedSyntheticDataset(
            n_subjects=200, n_items=400, seed=0, zero_inflation_rate=0.15
        )
        d.load()
        rate = float((d.response_matrix == 0).mean())
        # Empirical zero rate has a tiny natural Beta tail (~1pp) on top
        # of the Bernoulli stamping rate; allow generous slack.
        assert 0.14 < rate < 0.20

    def test_zero_inflation_rate_validation(self) -> None:
        with pytest.raises(ValueError):
            ZeroInflatedSyntheticDataset(
                n_subjects=5, n_items=10, seed=0, zero_inflation_rate=1.0
            )
