from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import FAST

from drive_irt import BetaIRT, BinaryIRT, FitResult


@pytest.fixture(scope="module")
def fits(binary, continuous):
    return [
        BinaryIRT("1pl", **FAST).fit(binary[0]),
        BinaryIRT("2pl", **FAST).fit(binary[0]),
        BetaIRT("1pl", **FAST).fit(continuous[0]),
        BetaIRT("2pl", **FAST).fit(continuous[0]),
    ]


def test_rescale_keeps_predictions(fits):
    for fit in fits:
        moved = fit.rescale(250.0, 1300.0)
        np.testing.assert_allclose(moved.predict(), fit.predict(), atol=1e-4)
        np.testing.assert_allclose(
            moved.subjects["score"], 250 * fit.subjects["score"] + 1300, rtol=1e-5
        )
        np.testing.assert_allclose(
            moved.items["difficulty_std"], 250 * fit.items["difficulty_std"], rtol=1e-5
        )


def test_to_elo_pins_anchors(fits):
    fit = fits[3]
    low, high = fit.subjects.index[-1], fit.subjects.index[0]
    elo = fit.to_elo(low, high)
    assert elo.subjects.at[low, "score"] == pytest.approx(1000.0)
    assert elo.subjects.at[high, "score"] == pytest.approx(1600.0)


def test_to_elo_errors(fits):
    fit = fits[0]
    low, high = fit.subjects.index[-1], fit.subjects.index[0]
    with pytest.raises(KeyError):
        fit.to_elo("missing", high)
    with pytest.raises(ValueError, match="score above"):
        fit.to_elo(high, low)
    with pytest.raises(ValueError, match="elo_high"):
        fit.to_elo(low, high, elo_low=1600.0, elo_high=1000.0)
    with pytest.raises(ValueError, match="positive slope"):
        fit.rescale(-1.0, 0.0)


def test_save_load_roundtrip(fits, tmp_path):
    for k, fit in enumerate(fits):
        loaded = FitResult.load(fit.save(tmp_path / str(k)))
        assert loaded.model == fit.model and loaded.loss == pytest.approx(fit.loss)
        pd.testing.assert_frame_equal(loaded.subjects, fit.subjects)
        pd.testing.assert_frame_equal(loaded.items, fit.items)


def test_load_keeps_ids_verbatim(tmp_path):
    scores = pd.DataFrame(
        [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]],
        index=["007", "NA", "1e3"],
        columns=["01", "null", "x"],
    )
    fit = BinaryIRT("1pl", epochs=5, device="cpu").fit(scores)
    loaded = FitResult.load(fit.save(tmp_path))
    assert sorted(loaded.subjects.index) == ["007", "1e3", "NA"]
    assert list(loaded.items.index) == ["01", "null", "x"]


def test_violations_binary_counts_contradicted_confident_cells():
    fit = FitResult(
        model="binary",
        subjects=pd.DataFrame(
            {"score": [3.0, 0.0, -3.0], "score_std": [0.1, 0.1, 0.1]},
            index=pd.Index(["strong", "middle", "weak"], name="subject_id"),
        ),
        items=pd.DataFrame(
            {
                "difficulty": [0.0, 0.1],
                "difficulty_std": [0.1, 0.1],
                "discrimination": [1.0, 1.0],
                "discrimination_std": [0.0, 0.0],
            },
            index=pd.Index(["x", "y"], name="item_id"),
        ),
        loss=0.0,
    )
    # Rows are given out of order to check the matching by id.
    scores = pd.DataFrame(
        [[1.0, 1.0], [0.0, 1.0], [0.0, np.nan]],
        index=["weak", "strong", "middle"],
        columns=["x", "y"],
    )
    cells = fit.violations(scores)
    expected = pd.DataFrame(
        [[1.0, 0.0], [0.0, np.nan], [1.0, 1.0]],
        index=fit.subjects.index,
        columns=fit.items.index,
    )
    pd.testing.assert_frame_equal(cells, expected)
    assert fit.violation_rate(scores) == pytest.approx(3 / 5)


def test_violation_rate_rises_when_scores_contradict_the_fit(fits, binary, continuous):
    for fit, scores in zip(fits, [binary[0]] * 2 + [continuous[0]] * 2, strict=True):
        rate = fit.violation_rate(scores)
        assert 0.0 <= rate < 0.05
        assert fit.violation_rate(1.0 - scores) > 5 * max(rate, 0.01)
        assert fit.to_elo(fit.subjects.index[-1], fit.subjects.index[0]).violation_rate(
            scores
        ) == pytest.approx(rate, abs=1e-6)
