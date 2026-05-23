"""Tests for ``ZeroOneInflatedSyntheticDataset`` (in ``drive_irt.datasets.synthetic.dataset``)."""

from __future__ import annotations

import pytest

from drive_irt.datasets.synthetic import ZeroOneInflatedSyntheticDataset


class TestZeroOneInflatedSyntheticDataset:
    """Beta3 base draw plus mutually-exclusive Bernoulli zero- and one-spikes."""

    def test_shape_and_range(self) -> None:
        d = ZeroOneInflatedSyntheticDataset(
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
        d = ZeroOneInflatedSyntheticDataset(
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
        d = ZeroOneInflatedSyntheticDataset(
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
        d = ZeroOneInflatedSyntheticDataset(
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
            ZeroOneInflatedSyntheticDataset(
                n_subjects=5,
                n_items=10,
                seed=0,
                zero_inflation_rate=1.0,
                one_inflation_rate=0.0,
            )

    def test_one_inflation_rate_validation(self) -> None:
        with pytest.raises(ValueError):
            ZeroOneInflatedSyntheticDataset(
                n_subjects=5,
                n_items=10,
                seed=0,
                zero_inflation_rate=0.0,
                one_inflation_rate=1.0,
            )

    def test_sum_validation(self) -> None:
        with pytest.raises(ValueError):
            ZeroOneInflatedSyntheticDataset(
                n_subjects=5,
                n_items=10,
                seed=0,
                zero_inflation_rate=0.6,
                one_inflation_rate=0.5,
            )
