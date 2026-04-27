"""Tests for alpasim_metric.ranking_algorithms.

AvgEpdms is deterministic, so it is checked against a hand-built response
matrix. OnePLIrt and Beta3Irt are stochastic; we check structural
invariants on small inputs and verify parameter recovery on synthetic
data via rank correlation with the ground-truth ability.
"""

from __future__ import annotations

from collections.abc import Generator

import numpy as np
import numpy.typing as npt
import pyro
import pytest
from scipy.stats import spearmanr

from alpasim_metric.datasets.synthetic import SyntheticDataset
from alpasim_metric.ranking_algorithms import AvgEpdms, Beta3Irt, OnePLIrt


@pytest.fixture(autouse=True)
def _clear_pyro_state() -> Generator[None, None, None]:
    """Reset Pyro's global param store so IRT runs do not leak between tests."""
    pyro.clear_param_store()
    yield
    pyro.clear_param_store()


def _toy_matrix() -> tuple[npt.NDArray[np.float32], list[str], list[str]]:
    """Tiny deterministic response matrix for exact AvgEpdms checks.

    Row means are 0.75, 0.50, 0.25 so the ranking is unambiguous.
    """
    rm = np.array(
        [
            [0.9, 0.8, 0.7, 0.6],
            [0.5, 0.4, 0.5, 0.6],
            [0.2, 0.1, 0.3, 0.4],
        ],
        dtype=np.float32,
    )
    return rm, ["a", "b", "c"], ["i0", "i1", "i2", "i3"]


class TestAvgEpdms:
    """AvgEpdms is deterministic, so behaviour is checked exactly."""

    def test_subjects_sorted_best_first(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = AvgEpdms(seed=0).fit(rm, subjects, items)
        assert result.subject_ids == ["a", "b", "c"]
        np.testing.assert_array_almost_equal(
            result.scores, np.array([0.75, 0.5, 0.25], dtype=np.float32)
        )

    def test_difficulty_is_one_minus_column_mean(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = AvgEpdms(seed=0).fit(rm, subjects, items)
        expected = (1.0 - rm.mean(axis=0)).astype(np.float32)
        np.testing.assert_array_almost_equal(result.difficulties, expected)

    def test_item_ids_preserved_in_caller_order(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = AvgEpdms(seed=0).fit(rm, subjects, items)
        assert result.item_ids == items

    def test_no_uncertainty(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = AvgEpdms(seed=0).fit(rm, subjects, items)
        assert result.score_uncertainty is None
        assert result.difficulty_uncertainty is None

    def test_difficulty_dtype_float32(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = AvgEpdms(seed=0).fit(rm, subjects, items)
        assert result.difficulties.dtype == np.float32

    def test_shape_mismatch_raises(self) -> None:
        rm, _, items = _toy_matrix()
        with pytest.raises(AssertionError):
            AvgEpdms(seed=0).fit(rm, ["a", "b"], items)

    def test_out_of_range_raises(self) -> None:
        rm, subjects, items = _toy_matrix()
        bad = rm.copy()
        bad[0, 0] = 1.5
        with pytest.raises(AssertionError):
            AvgEpdms(seed=0).fit(bad, subjects, items)


def _gt_theta_aligned(
    result_subject_ids: list[str], theta: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Reorder ground-truth theta to match the algorithm's subject ordering.

    SyntheticDataset emits ids of the form "subject_<i>" where <i> indexes
    the original theta vector, so we can recover ground truth from the id.
    """
    idx = [int(sid.split("_")[1]) for sid in result_subject_ids]
    return theta[idx]


class TestOnePLIrt:
    """1PL IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _algo() -> OnePLIrt:
        # Few epochs and CPU keep the test cheap; priors and lr_decay
        # mirror the production config so the model still converges.
        return OnePLIrt(
            threshold=0.5,
            epochs=200,
            lr=0.1,
            lr_decay=0.999,
            priors="hierarchical",
            log_every=1000,
            seed=0,
            device="cpu",
        )

    def test_output_shapes(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert (np.diff(r.scores) <= 0).all()

    def test_item_ids_preserved_in_caller_order(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert r.item_ids == d.item_ids

    def test_uncertainty_populated_and_positive(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_difficulty_dtype_float32(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert r.difficulties.dtype == np.float32

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates should rank-correlate with ground truth."""
        d = SyntheticDataset(n_subjects=20, n_items=80, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = _gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.6

    def test_shape_mismatch_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        with pytest.raises(AssertionError):
            self._algo().fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_out_of_range_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._algo().fit(bad, d.subject_ids, d.item_ids)


class TestBeta3Irt:
    """Beta3-IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _algo() -> Beta3Irt:
        # fixed_a=True drops the global phase so each step is cheap; the
        # remaining hyperparameters mirror the production config.
        return Beta3Irt(
            a_prior_mean=1.0,
            a_prior_std=1.0,
            fixed_a=True,
            epochs=300,
            local_iter=2,
            lr=0.05,
            log_every=1000,
            seed=0,
            device="cpu",
        )

    def test_output_shapes(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert (np.diff(r.scores) <= 0).all()

    def test_item_ids_preserved_in_caller_order(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert r.item_ids == d.item_ids

    def test_uncertainty_populated_and_positive(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_scores_and_difficulties_in_unit_interval(self) -> None:
        # Beta3-IRT puts theta and delta through a sigmoid, so they must
        # land strictly in (0, 1).
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert (r.scores > 0).all() and (r.scores < 1).all()
        assert (r.difficulties > 0).all() and (r.difficulties < 1).all()

    def test_difficulty_dtype_float32(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert r.difficulties.dtype == np.float32

    def test_records_best_loss(self) -> None:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = self._algo()
        algo.fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert np.isfinite(algo.best_loss)

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates should rank-correlate with ground truth."""
        d = SyntheticDataset(n_subjects=20, n_items=80, seed=0)
        d.load()
        r = self._algo().fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = _gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.6

    def test_shape_mismatch_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        with pytest.raises(AssertionError):
            self._algo().fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_out_of_range_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._algo().fit(bad, d.subject_ids, d.item_ids)
