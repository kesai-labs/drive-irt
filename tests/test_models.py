from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import FAST

from drive_irt import BetaIRT, BinaryIRT, FitResult


def _corr(a: pd.Series, b: pd.Series) -> float:
    return float(np.corrcoef(a.loc[b.index], b)[0, 1])


@pytest.mark.parametrize("model", ["1pl", "2pl"])
def test_binary_recovers_truth(binary, model):
    scores, theta, b = binary
    fit = BinaryIRT(model, **FAST).fit(scores)
    assert _corr(fit.subjects["score"], theta) > 0.9
    assert _corr(fit.items["difficulty"], b) > 0.8


@pytest.mark.parametrize("model", ["1pl", "2pl"])
def test_beta_recovers_truth(continuous, model):
    scores, theta, b = continuous
    fit = BetaIRT(model, **FAST).fit(scores)
    assert _corr(fit.subjects["score"], theta) > 0.95
    assert _corr(fit.items["difficulty"], b) > 0.9


def test_result_layout(continuous):
    scores, _, _ = continuous
    fit = BetaIRT("2pl", **FAST).fit(scores)
    assert isinstance(fit, FitResult) and fit.model == "beta"
    assert fit.subjects["score"].is_monotonic_decreasing
    assert sorted(fit.subjects.index) == sorted(scores.index)
    assert list(fit.items.index) == list(scores.columns)
    assert {"difficulty", "discrimination", "location", "g0", "g1"} <= set(fit.items)
    assert (fit.items["g1"] > fit.items["g0"]).all()
    assert (fit.items.filter(like="_std") >= 0).all().all()
    assert np.isfinite(fit.loss)


def test_beta_difficulty_is_the_half_score_ability(continuous):
    scores, _, _ = continuous
    fit = BetaIRT("2pl", **FAST).fit(scores)
    items = fit.items.iloc[:5]
    # A subject placed exactly at each item's difficulty expects a score of 0.5.
    probe = FitResult(
        model="beta",
        subjects=pd.DataFrame(
            {"score": items["difficulty"].to_numpy(), "score_std": 0.0},
            index=[f"at_{i}" for i in items.index],
        ),
        items=items,
        loss=0.0,
    )
    np.testing.assert_allclose(np.diag(probe.predict().to_numpy()), 0.5, atol=1e-4)


def test_binary_predict_formula(binary):
    scores, _, _ = binary
    fit = BinaryIRT("2pl", **FAST).fit(scores)
    t = fit.subjects["score"].to_numpy()[:, None]
    a = fit.items["discrimination"].to_numpy()[None, :]
    b = fit.items["difficulty"].to_numpy()[None, :]
    np.testing.assert_allclose(
        fit.predict().to_numpy(), 1 / (1 + np.exp(-a * (t - b))), atol=1e-5
    )


def test_missing_cells_and_array_input(continuous):
    scores, _, _ = continuous
    holes = scores.to_numpy().copy()
    holes[np.random.default_rng(0).random(holes.shape) < 0.2] = np.nan
    fit = BetaIRT("1pl", **FAST).fit(holes)
    assert list(fit.items.index) == [str(j) for j in range(holes.shape[1])]
    assert np.isfinite(fit.subjects["score"]).all()


def test_seed_reproducible_and_global_rng_untouched(binary):
    scores, _, _ = binary
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    a = BinaryIRT("1pl", seed=7, **FAST).fit(scores)
    assert torch.rand(1) == expected  # fit restored the global RNG
    b = BinaryIRT("1pl", seed=7, **FAST).fit(scores)
    pd.testing.assert_frame_equal(a.subjects, b.subjects)


def test_lowest_loss_mode_keeps_the_params_that_produced_it(binary):
    scores, _, _ = binary
    fit = BinaryIRT("1pl", epochs=1, tail_average=None, device="cpu").fit(scores)
    # One epoch: the only (so best) loss came from the initial all-zero params.
    np.testing.assert_allclose(fit.subjects["score"], 0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "3pl"},
        {"model": "1pl", "epochs": 0},
        {"model": "1pl", "num_particles": 0},
        {"model": "1pl", "lr_decay": 1.5},
        {"model": "1pl", "tail_average": 0.0},
    ],
)
def test_bad_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        BinaryIRT(**kwargs)


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        (np.zeros(3), "2-D"),
        (pd.DataFrame([[0.0, 1.0]], index=["a"], columns=["x", "x"]), "unique"),
        (np.array([[0.0, 1.5], [1.0, 0.0]]), r"\[0, 1\]"),
        (np.array([[np.nan, np.nan], [1.0, 0.0]]), "subject"),
        (np.array([[np.nan, 1.0], [np.nan, 0.0]]), "item"),
        (np.array([[0.0, 1.0]]), "too few"),
    ],
)
def test_input_validation(scores, message):
    with pytest.raises(ValueError, match=message):
        BetaIRT("1pl", **FAST).fit(scores)


def test_binary_rejects_continuous(continuous):
    scores, _, _ = continuous
    with pytest.raises(ValueError, match="0, 1, or NaN"):
        BinaryIRT("1pl", **FAST).fit(scores)


@pytest.mark.parametrize("cls", [BinaryIRT, BetaIRT])
def test_map_1pl_recovers_truth_deterministically(binary, continuous, cls):
    scores, theta, b = binary if cls is BinaryIRT else continuous
    kw = {"inference": "map", "epochs": 300, "device": "cpu"}
    fit = cls("1pl", **kw).fit(scores)
    assert _corr(fit.subjects["score"], theta) > 0.9
    assert _corr(fit.items["difficulty"], b) > 0.8
    assert (fit.subjects["score_std"] > 0).all()
    pd.testing.assert_frame_equal(
        fit.subjects, cls("1pl", seed=1, **kw).fit(scores).subjects
    )
