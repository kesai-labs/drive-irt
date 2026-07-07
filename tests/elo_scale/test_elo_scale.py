"""Tests for drive_irt.elo_scale.EloScale."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drive_irt.common.scaling import apply_affine
from drive_irt.elo_scale import EloScale


def _frame(scores: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"subject_id": list(scores.keys()), "score": list(scores.values())}
    )


def test_reference_affine_pins_anchors_to_endpoints():
    scale = EloScale(anchor_low="low", anchor_high="high")
    frame = _frame({"low": -1.0, "mid": 0.0, "high": 1.0})
    affine = scale.reference_affine(frame, id_col="subject_id", value_col="score")
    scaled = apply_affine(frame["score"].to_numpy(dtype=float), affine)
    by_id = dict(zip(frame["subject_id"], scaled))
    assert by_id["low"] == pytest.approx(1000.0)
    assert by_id["high"] == pytest.approx(1600.0)
    assert by_id["mid"] == pytest.approx(1300.0)


def test_custom_endpoints_respected():
    scale = EloScale(anchor_low="a", anchor_high="b", elo_low=0.0, elo_high=100.0)
    frame = _frame({"a": 2.0, "b": 4.0})
    affine = scale.reference_affine(frame, id_col="subject_id", value_col="score")
    scaled = apply_affine(frame["score"].to_numpy(dtype=float), affine)
    np.testing.assert_allclose(scaled, [0.0, 100.0])


def test_degenerate_elo_span_raises():
    with pytest.raises(ValueError, match="non-degenerate scale"):
        EloScale(anchor_low="a", anchor_high="b", elo_low=1000.0, elo_high=1000.0)


def test_missing_anchor_low_raises_keyerror():
    scale = EloScale(anchor_low="missing", anchor_high="b")
    with pytest.raises(KeyError, match="anchor_low='missing'"):
        scale.reference_affine(
            _frame({"a": 0.0, "b": 1.0}), id_col="subject_id", value_col="score"
        )


def test_missing_anchor_high_raises_keyerror():
    scale = EloScale(anchor_low="a", anchor_high="missing")
    with pytest.raises(KeyError, match="anchor_high='missing'"):
        scale.reference_affine(
            _frame({"a": 0.0, "b": 1.0}), id_col="subject_id", value_col="score"
        )


def test_identical_anchor_scores_raises():
    scale = EloScale(anchor_low="a", anchor_high="b")
    with pytest.raises(ValueError, match="identical scores"):
        scale.reference_affine(
            _frame({"a": 0.5, "b": 0.5}), id_col="subject_id", value_col="score"
        )


def test_non_monotone_mapping_raises():
    scale = EloScale(anchor_low="low", anchor_high="high")
    with pytest.raises(ValueError, match="monotone"):
        scale.reference_affine(
            _frame({"low": 1.0, "high": -1.0}), id_col="subject_id", value_col="score"
        )


def test_apply_rescales_single_fit_onto_elo():
    from drive_irt.irt import PosteriorSummary

    fit = PosteriorSummary(
        subject_ids=["m0", "m1", "m2"],
        scores=np.array([-1.0, 0.0, 1.0], dtype=np.float32),
        item_ids=["r0", "r1"],
        difficulties=np.array([-0.5, 0.5], dtype=np.float32),
        score_uncertainty=np.array([0.1, 0.1, 0.1], dtype=np.float32),
    )
    scaled = EloScale(anchor_low="m0", anchor_high="m2").apply(fit)
    # Anchors pinned; difficulties share the affine (a=300); stds scale by |a|.
    np.testing.assert_allclose(scaled.scores, [1000.0, 1300.0, 1600.0])
    np.testing.assert_allclose(scaled.difficulties, [1150.0, 1450.0])
    np.testing.assert_allclose(scaled.score_uncertainty, [30.0, 30.0, 30.0])
    # Original untouched.
    np.testing.assert_allclose(fit.scores, [-1.0, 0.0, 1.0])
