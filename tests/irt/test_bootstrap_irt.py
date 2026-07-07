"""Tests for drive_irt.irt.BootstrapIRT.

A deterministic fake base algorithm (row/column means) exercises the bootstrap
machinery — point-estimate passthrough, both-axis uncertainty, alignment,
retry/skip accounting, and that the base fit's own type/posterior_predictive
survive the uncertainty swap — without paying for a real SVI fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from drive_irt.irt import BootstrapIRT
from drive_irt.irt.abstract_irt import IRTAlgorithm, PosteriorSummary


@dataclass
class _FakePosterior(PosteriorSummary):
    def posterior_predictive(self):
        # Sentinel the delegation test can recognise unambiguously.
        return np.full(
            (len(self.subject_ids), len(self.item_ids)), 0.5, dtype=np.float32
        )


class _MeanBase(IRTAlgorithm):
    """Deterministic fake: subject score = row mean, item difficulty = col mean.

    Rejects (like the real fits) any subject or item with no observations, so
    the wrapper's retry-on-AssertionError path is exercised by sparse draws.
    """

    def __init__(self, fail_resamples: bool = False) -> None:
        # When set, the full-data fit (original ids) still succeeds but every
        # resample (mangled id#k ids) raises, driving the all-failed path.
        self.fail_resamples = fail_resamples

    def fit(self, response_matrix, subject_ids, item_ids):
        if self.fail_resamples and any("#" in x for x in (*subject_ids, *item_ids)):
            raise AssertionError("forced resample failure")
        observed = ~np.isnan(response_matrix)
        assert observed.any(axis=1).all(), "empty subject row"
        assert observed.any(axis=0).all(), "empty item column"
        scores = np.nanmean(response_matrix, axis=1)
        difficulties = np.nanmean(response_matrix, axis=0)
        order = np.argsort(-scores)
        return _FakePosterior(
            subject_ids=[subject_ids[i] for i in order],
            scores=scores[order].astype(np.float32),
            item_ids=list(item_ids),
            difficulties=difficulties.astype(np.float32),
        )


def _data():
    rm = np.array(
        [
            [0.9, 0.8, 0.7, 0.6],
            [0.5, 0.4, 0.5, 0.6],
            [0.2, 0.1, 0.3, 0.4],
        ],
        dtype=np.float32,
    )
    return rm, ["a", "b", "c"], ["i0", "i1", "i2", "i3"]


class TestBootstrapBoth:
    def test_returns_base_summary_with_bootstrap_uncertainty(self):
        rm, s, i = _data()
        out = BootstrapIRT(_MeanBase(), n_boot=8, seed=0).fit(rm, s, i)
        # Same type as the base fit — only the uncertainty fields are replaced.
        assert isinstance(out, _FakePosterior)
        assert out.score_uncertainty.shape == (len(s),)
        assert out.difficulty_uncertainty.shape == (len(i),)
        assert np.all(out.score_uncertainty >= 0)
        assert np.all(out.difficulty_uncertainty >= 0)
        assert np.all(np.isfinite(out.score_uncertainty))
        assert np.all(np.isfinite(out.difficulty_uncertainty))

    def test_point_estimate_is_the_full_data_fit(self):
        rm, s, i = _data()
        ref = _MeanBase().fit(rm, s, i)
        out = BootstrapIRT(_MeanBase(), n_boot=8, seed=0).fit(rm, s, i)
        assert out.subject_ids == ref.subject_ids
        assert out.item_ids == ref.item_ids
        np.testing.assert_array_equal(out.scores, ref.scores)
        np.testing.assert_array_equal(out.difficulties, ref.difficulties)


def _graded_matrix(n_subjects=25, n_items=50, seed=0):
    """Binary matrix with a clear descending ability gradient over subjects."""
    rng = np.random.default_rng(seed)
    theta = np.linspace(1.5, -1.5, n_subjects)  # subject 0 best
    b = np.linspace(-1.5, 1.5, n_items)
    p = 1.0 / (1.0 + np.exp(-(theta[:, None] - b[None, :])))
    rm = (rng.random((n_subjects, n_items)) < p).astype(np.float32)
    subjects = [f"s{i}" for i in range(n_subjects)]
    items = [f"i{j}" for j in range(n_items)]
    return rm, subjects, items


class TestBootstrapLargerData:
    def test_shapes_on_25x50(self):
        rm, s, i = _graded_matrix()
        out = BootstrapIRT(_MeanBase(), n_boot=30, seed=3).fit(rm, s, i)
        assert out.score_uncertainty.shape == (len(s),)
        assert np.all(np.isfinite(out.score_uncertainty))
        assert np.all(out.score_uncertainty >= 0)
        assert out.difficulty_uncertainty.shape == (len(i),)
        assert np.all(np.isfinite(out.difficulty_uncertainty))
        assert np.all(out.difficulty_uncertainty >= 0)
        ref = _MeanBase().fit(rm, s, i)
        assert out.subject_ids == ref.subject_ids
        np.testing.assert_array_equal(out.scores, ref.scores)

    def test_sparse_matrix_with_nans_still_fits(self):
        rm, s, i = _graded_matrix(seed=7)
        rng = np.random.default_rng(1)
        rm = rm.copy()
        rm[rng.random(rm.shape) < 0.35] = np.nan
        out = BootstrapIRT(_MeanBase(), n_boot=20, seed=2).fit(rm, s, i)
        assert np.all(np.isfinite(out.score_uncertainty))
        assert np.all(np.isfinite(out.difficulty_uncertainty))


def test_posterior_predictive_survives_the_swap():
    rm, s, i = _data()
    out = BootstrapIRT(_MeanBase(), n_boot=4, seed=0).fit(rm, s, i)
    pp = out.posterior_predictive()
    assert pp.shape == (len(s), len(i))
    np.testing.assert_array_equal(pp, np.full((len(s), len(i)), 0.5, dtype=np.float32))


def test_all_resamples_failing_raises():
    rm, s, i = _data()
    with pytest.raises(RuntimeError, match="failed to fit"):
        BootstrapIRT(
            _MeanBase(fail_resamples=True), n_boot=4, max_resample_tries=2, seed=0
        ).fit(rm, s, i)


def test_invalid_n_boot_raises():
    with pytest.raises(ValueError, match="n_boot must be >= 2"):
        BootstrapIRT(_MeanBase(), n_boot=1)
