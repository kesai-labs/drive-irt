"""Tests for alpasim_metric.ranking_algorithms.

Algorithms are instantiated via Hydra from the default YAML configs in
``alpasim_metric/configs/ranking_algorithms`` so test runs share initial
hyperparameters with the CLI. Tests override only what they need (e.g.
``device="cpu"``, a smaller ``epochs`` for fast structural checks, or a
larger ``log_every`` to silence per-epoch logs).

AvgEpdms is deterministic, so it is checked against a hand-built response
matrix. OnePLIrt and Beta3Irt are stochastic; we check structural
invariants on small inputs and verify parameter recovery on synthetic
data via rank correlation with the ground-truth ability.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyro
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy.stats import spearmanr

import alpasim_metric
from alpasim_metric.datasets.synthetic import SyntheticDataset
from alpasim_metric.ranking_algorithms import (
    AvgEpdms,
    Beta3Irt,
    OnePLIrt,
    PoissonIrt,
    RankingAlgorithm,
    TwoPLIrt,
)

_RANKING_CFG_DIR = (
    Path(alpasim_metric.__file__).parent / "configs" / "ranking_algorithms"
)

# Defaults applied to every IRT instantiation: the YAML configs pin
# device="cuda", and the default log_every prints a Pyro/py-irt training
# table that clutters pytest output.
_IRT_OVERRIDES = {"device": "cpu", "log_every": 100000}


def _build_algo(name: str, **overrides: Any) -> RankingAlgorithm:
    """Instantiate a ranking algorithm from its default YAML config.

    Loads ``configs/ranking_algorithms/<name>.yaml``, merges in the given
    overrides, and lets Hydra build the object via ``_target_``.
    """
    cfg = OmegaConf.load(_RANKING_CFG_DIR / f"{name}.yaml")
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return instantiate(cfg)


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


def _gt_theta_aligned(
    result_subject_ids: list[str], theta: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Reorder ground-truth theta to match the algorithm's subject ordering.

    SyntheticDataset emits ids of the form ``subject_<i>`` where ``<i>``
    indexes the original theta vector, so we recover ground truth from
    the id directly.
    """
    idx = [int(sid.split("_")[1]) for sid in result_subject_ids]
    return theta[idx]


class TestAvgEpdms:
    """AvgEpdms is deterministic, so behaviour is checked exactly."""

    @staticmethod
    def _algo() -> AvgEpdms:
        algo = _build_algo("avg_epdms")
        assert isinstance(algo, AvgEpdms)
        return algo

    def test_subjects_sorted_best_first(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.subject_ids == ["a", "b", "c"]
        np.testing.assert_array_almost_equal(
            result.scores, np.array([0.75, 0.5, 0.25], dtype=np.float32)
        )

    def test_difficulty_is_one_minus_column_mean(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        expected = (1.0 - rm.mean(axis=0)).astype(np.float32)
        np.testing.assert_array_almost_equal(result.difficulties, expected)

    def test_item_ids_preserved_in_caller_order(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.item_ids == items

    def test_no_uncertainty(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.score_uncertainty is None
        assert result.difficulty_uncertainty is None

    def test_difficulty_dtype_float32(self) -> None:
        rm, subjects, items = _toy_matrix()
        result = self._algo().fit(rm, subjects, items)
        assert result.difficulties.dtype == np.float32

    def test_shape_mismatch_raises(self) -> None:
        rm, _, items = _toy_matrix()
        with pytest.raises(AssertionError):
            self._algo().fit(rm, ["a", "b"], items)

    def test_out_of_range_raises(self) -> None:
        rm, subjects, items = _toy_matrix()
        bad = rm.copy()
        bad[0, 0] = 1.5
        with pytest.raises(AssertionError):
            self._algo().fit(bad, subjects, items)


class TestOnePLIrt:
    """1PL IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> OnePLIrt:
        algo = _build_algo("1pl_irt", **_IRT_OVERRIDES, **overrides)
        assert isinstance(algo, OnePLIrt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, SyntheticDataset]:
        # 20 epochs is enough to populate posterior params for structural
        # checks; convergence is tested separately in the recovery test.
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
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
        gives Spearman rho ~= 0.99. The threshold leaves a small margin
        for cross-platform float-point variation under
        ``torch.use_deterministic_algorithms(warn_only=True)``.
        """
        d = SyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        r = self._build(epochs=800).fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = _gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.98, f"OnePLIrt recovery rho={rho:.4f} below 0.98"

    def test_shape_mismatch_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_out_of_range_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)


class TestTwoPLIrt:
    """2PL IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> TwoPLIrt:
        algo = _build_algo("2pl_irt", **_IRT_OVERRIDES, **overrides)
        assert isinstance(algo, TwoPLIrt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, SyntheticDataset, TwoPLIrt]:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = TestTwoPLIrt._build(epochs=epochs)
        r = algo.fit(d.response_matrix, d.subject_ids, d.item_ids)
        return r, d, algo

    def test_output_shapes(self) -> None:
        r, _, _ = self._fit_small()
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        r, _, _ = self._fit_small()
        assert (np.diff(r.scores) <= 0).all()

    def test_item_ids_preserved_in_caller_order(self) -> None:
        r, d, _ = self._fit_small()
        assert r.item_ids == d.item_ids

    def test_uncertainty_populated_and_positive(self) -> None:
        r, _, _ = self._fit_small()
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_difficulty_dtype_float32(self) -> None:
        r, _, _ = self._fit_small()
        assert r.difficulties.dtype == np.float32

    def test_per_item_discrimination_surfaced(self) -> None:
        # The whole point of 2PL is the per-item discrimination axis;
        # verify the result carries one strictly-positive value per item
        # with a matching std, in caller-provided item order.
        r, _, _ = self._fit_small()
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert (r.discriminations > 0).all()
        assert r.discrimination_uncertainty is not None
        assert r.discrimination_uncertainty.shape == (25,)
        assert (r.discrimination_uncertainty > 0).all()

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        Same recipe as the 1PL recovery test (30 subjects x 120 items at
        epochs=800, seed=0 from the YAML default). The 2PL adds N free
        discrimination parameters, so we keep the bar at rho > 0.98 to
        leave headroom for the extra noise.
        """
        d = SyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        r = self._build(epochs=800).fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = _gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.98, f"TwoPLIrt recovery rho={rho:.4f} below 0.98"

    def test_shape_mismatch_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_out_of_range_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)


class TestPoissonIrt:
    """Poisson IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> PoissonIrt:
        algo = _build_algo("poisson_irt", **_IRT_OVERRIDES, **overrides)
        assert isinstance(algo, PoissonIrt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, SyntheticDataset]:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0, mode="poisson")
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
        d = SyntheticDataset(n_subjects=30, n_items=120, seed=0, mode="poisson")
        d.load()
        r = self._build().fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = _gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.98, f"PoissonIrt recovery rho={rho:.4f} below 0.98"

    def test_more_infractions_means_worse_score(self) -> None:
        """Subjects with more infractions on average should rank lower.

        The whole point of the Poisson model under "more = worse" is
        that the recovered ability falls as the per-subject mean count
        rises. We test that explicitly: rank-correlation between mean
        count and recovered theta should be strongly negative.
        """
        d = SyntheticDataset(n_subjects=30, n_items=120, seed=0, mode="poisson")
        d.load()
        r = self._build().fit(d.response_matrix, d.subject_ids, d.item_ids)
        idx = [int(sid.split("_")[1]) for sid in r.subject_ids]
        mean_count_aligned = d.response_matrix.mean(axis=1)[idx]
        rho, _ = spearmanr(mean_count_aligned, r.scores)
        assert rho < -0.95, f"more-infractions/lower-score rho={rho:.4f}"

    def test_shape_mismatch_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0, mode="poisson")
        d.load()
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_negative_count_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0, mode="poisson")
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = -1.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)

    def test_non_integer_count_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0, mode="poisson")
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 0.5
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)


class TestBeta3Irt:
    """Beta3-IRT: structural checks and synthetic-data recovery on CPU."""

    @staticmethod
    def _build(**overrides: Any) -> Beta3Irt:
        algo = _build_algo("beta3_irt", **_IRT_OVERRIDES, **overrides)
        assert isinstance(algo, Beta3Irt)
        return algo

    @staticmethod
    def _fit_small(epochs: int = 20) -> tuple[Any, SyntheticDataset, Beta3Irt]:
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = TestBeta3Irt._build(epochs=epochs)
        r = algo.fit(d.response_matrix, d.subject_ids, d.item_ids)
        return r, d, algo

    def test_output_shapes(self) -> None:
        r, _, _ = self._fit_small()
        assert len(r.subject_ids) == 10
        assert r.scores.shape == (10,)
        assert len(r.item_ids) == 25
        assert r.difficulties.shape == (25,)

    def test_subjects_sorted_best_first(self) -> None:
        r, _, _ = self._fit_small()
        assert (np.diff(r.scores) <= 0).all()

    def test_item_ids_preserved_in_caller_order(self) -> None:
        r, d, _ = self._fit_small()
        assert r.item_ids == d.item_ids

    def test_uncertainty_populated_and_positive(self) -> None:
        r, _, _ = self._fit_small()
        assert r.score_uncertainty is not None
        assert r.score_uncertainty.shape == (10,)
        assert (r.score_uncertainty > 0).all()
        assert r.difficulty_uncertainty is not None
        assert r.difficulty_uncertainty.shape == (25,)
        assert (r.difficulty_uncertainty > 0).all()

    def test_scores_and_difficulties_in_unit_interval(self) -> None:
        # Beta3-IRT puts theta and delta through a sigmoid, so they must
        # land strictly in (0, 1).
        r, _, _ = self._fit_small()
        assert (r.scores > 0).all() and (r.scores < 1).all()
        assert (r.difficulties > 0).all() and (r.difficulties < 1).all()

    def test_difficulty_dtype_float32(self) -> None:
        r, _, _ = self._fit_small()
        assert r.difficulties.dtype == np.float32

    def test_records_best_loss(self) -> None:
        _, _, algo = self._fit_small()
        assert np.isfinite(algo.best_loss)

    def test_per_item_gamma_surfaced_as_discriminations(self) -> None:
        # The default YAML follows the AISTATS paper: each item gets its
        # own gamma_n. The fit surfaces it on the result as discriminations
        # (matching 2PL's convention) and skips the scalar gamma_posterior_*
        # attributes used in the global override. gamma lives on the real
        # line, so we do not assert positivity, only positive std.
        r, _, algo = self._fit_small()
        assert r.discriminations is not None
        assert r.discriminations.shape == (25,)
        assert r.discrimination_uncertainty is not None
        assert r.discrimination_uncertainty.shape == (25,)
        assert (r.discrimination_uncertainty > 0).all()
        assert not hasattr(algo, "gamma_posterior_loc")
        assert not hasattr(algo, "gamma_posterior_scale")

    def test_global_gamma_override_is_scalar(self) -> None:
        # gamma_per_item=False collapses gamma to a single shared scalar.
        # The posterior surfaces as scalar attributes on the algo (read
        # by __main__ to write gamma.txt) and discriminations on the
        # result are None.
        d = SyntheticDataset(n_subjects=10, n_items=25, seed=0)
        d.load()
        algo = self._build(epochs=20, gamma_per_item=False)
        r = algo.fit(d.response_matrix, d.subject_ids, d.item_ids)
        assert isinstance(algo.gamma_posterior_loc, float)
        assert isinstance(algo.gamma_posterior_scale, float)
        assert algo.gamma_posterior_scale > 0
        assert r.discriminations is None
        assert r.discrimination_uncertainty is None

    def test_recovers_synthetic_ability_ranking(self) -> None:
        """Latent ability estimates rank-correlate with ground truth.

        On 30 subjects x 120 items at the YAML default epochs=1000, seed=0
        gives Spearman rho ~= 0.99 under the paper-faithful recipe
        (per-item gamma_n + data-informed delta prior). The threshold
        leaves a small margin for cross-platform float-point variation
        under ``torch.use_deterministic_algorithms(warn_only=True)``.
        """
        d = SyntheticDataset(n_subjects=30, n_items=120, seed=0)
        d.load()
        # No epochs override: use the YAML default (1000).
        r = self._build().fit(d.response_matrix, d.subject_ids, d.item_ids)
        theta = _gt_theta_aligned(r.subject_ids, d.metas_dict["ground_truth"]["theta"])
        rho, _ = spearmanr(theta, r.scores)
        assert rho > 0.98, f"Beta3Irt recovery rho={rho:.4f} below 0.98"

    def test_shape_mismatch_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(d.response_matrix, d.subject_ids[:3], d.item_ids)

    def test_out_of_range_raises(self) -> None:
        d = SyntheticDataset(n_subjects=5, n_items=10, seed=0)
        d.load()
        bad = d.response_matrix.copy()
        bad[0, 0] = 2.0
        with pytest.raises(AssertionError):
            self._build(epochs=10).fit(bad, d.subject_ids, d.item_ids)
