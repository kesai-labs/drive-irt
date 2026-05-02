"""Tests for ``alpasim_metric.ranking_algorithms.avg_epdms``.

AvgEpdms is deterministic, so behaviour is checked exactly against a
hand-built response matrix. Only the matrix differs from the IRT-test
shape: no synthetic latents needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from alpasim_metric.ranking_algorithms import AvgEpdms
from tests.ranking_algorithms.helpers import build_algo, toy_matrix


class TestAvgEpdms:
    @staticmethod
    def _algo() -> AvgEpdms:
        algo = build_algo("avg_epdms")
        assert isinstance(algo, AvgEpdms)
        return algo

    def test_subjects_sorted_best_first(self) -> None:
        rm, subjects, items = toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.subject_ids == ["a", "b", "c"]
        np.testing.assert_array_almost_equal(
            result.scores, np.array([0.75, 0.5, 0.25], dtype=np.float32)
        )

    def test_difficulty_is_one_minus_column_mean(self) -> None:
        rm, subjects, items = toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        expected = (1.0 - rm.mean(axis=0)).astype(np.float32)
        np.testing.assert_array_almost_equal(result.difficulties, expected)

    def test_item_ids_preserved_in_caller_order(self) -> None:
        rm, subjects, items = toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.item_ids == items

    def test_no_uncertainty(self) -> None:
        rm, subjects, items = toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.score_uncertainty is None
        assert result.difficulty_uncertainty is None

    def test_difficulty_dtype_float32(self) -> None:
        rm, subjects, items = toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.difficulties.dtype == np.float32

    def test_shape_mismatch_raises(self) -> None:
        rm, _, items = toy_matrix()
        with pytest.raises(AssertionError):
            self._algo().fit(rm, ["a", "b"], items)

    def test_out_of_range_raises(self) -> None:
        rm, subjects, items = toy_matrix()
        bad = rm.copy()
        bad[0, 0] = 1.5
        with pytest.raises(AssertionError):
            self._algo().fit(bad, subjects, items)
