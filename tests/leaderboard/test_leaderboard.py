"""Tests for alpasim_metric.leaderboard.

Synthetic per-seed ranking CSVs are written to a tmp_path so each test
exercises the full read -> align -> aggregate path end-to-end without
touching real outputs/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpasim_metric.leaderboard import Leaderboard, Uncertainty
from alpasim_metric.leaderboard.help import (
    anchor_affine,
    find_seed_dirs,
    fit_affine,
)


def _write_seed(
    seed_dir: Path,
    subject_scores: dict[str, float],
    item_difficulties: dict[str, float],
    score_std: dict[str, float] | None = None,
    diff_std: dict[str, float] | None = None,
) -> None:
    """Write ranking.csv + item_params.csv for one seed."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list] = {
        "subject_id": list(subject_scores.keys()),
        "score": list(subject_scores.values()),
    }
    if score_std is not None:
        cols["score_std"] = [score_std[k] for k in subject_scores]
    pd.DataFrame(cols).to_csv(seed_dir / "ranking.csv", index=False)

    cols = {
        "item_id": list(item_difficulties.keys()),
        "difficulty": list(item_difficulties.values()),
    }
    if diff_std is not None:
        cols["difficulty_std"] = [diff_std[k] for k in item_difficulties]
    pd.DataFrame(cols).to_csv(seed_dir / "item_params.csv", index=False)


def _write_two_aligned_seeds(root: Path) -> None:
    """Two seeds whose subject scores are exactly affine to each other.

    Anchor seed: S0=-1, S1=0, S2=1 (theta units). Anchor affine to
    (1000, 1600) gives elo[S0]=1000, elo[S1]=1300, elo[S2]=1600.

    Seed 1: y = 2x + 3, so S0=1, S1=3, S2=5. LSQ fit against the anchor
    seed's scaled values recovers a1=150, b1=850, mapping back to the
    same elo for every subject.

    Posterior std picked so that |a_k| * raw_std == 30 in both seeds.
    """
    _write_seed(
        root / "0",
        subject_scores={"S0": -1.0, "S1": 0.0, "S2": 1.0},
        item_difficulties={"R0": -1.0, "R1": 1.0},
        score_std={"S0": 0.1, "S1": 0.1, "S2": 0.1},
        diff_std={"R0": 0.05, "R1": 0.05},
    )
    _write_seed(
        root / "1",
        subject_scores={"S0": 1.0, "S1": 3.0, "S2": 5.0},
        item_difficulties={"R0": 0.0, "R1": 4.0},
        score_std={"S0": 0.2, "S1": 0.2, "S2": 0.2},
        diff_std={"R0": 0.1, "R1": 0.1},
    )


# ---------------------------------------------------------------------------
# Standalone helpers
# ---------------------------------------------------------------------------


def test_fit_affine_recovers_known_line():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
    y = 2.0 * x + 3.0
    a, b = fit_affine(x, y)
    assert a == pytest.approx(2.0)
    assert b == pytest.approx(3.0)


def test_anchor_affine_maps_endpoints_exactly():
    a, b = anchor_affine(
        theta_low=-1.0, theta_high=2.0, elo_low=1000.0, elo_high=1600.0
    )
    assert a * (-1.0) + b == pytest.approx(1000.0)
    assert a * 2.0 + b == pytest.approx(1600.0)


def test_find_seed_dirs_sorts_numerically(tmp_path):
    for name in ("10", "2", "1"):
        _write_seed(tmp_path / name, {"s0": 0.0, "s1": 1.0}, {"i0": 0.0})
    assert [d.name for d in find_seed_dirs(tmp_path)] == ["1", "2", "10"]


def test_find_seed_dirs_lex_fallback_for_non_integer_names(tmp_path):
    for name in ("c", "a", "b"):
        _write_seed(tmp_path / name, {"s0": 0.0, "s1": 1.0}, {"i0": 0.0})
    assert [d.name for d in find_seed_dirs(tmp_path)] == ["a", "b", "c"]


def test_find_seed_dirs_skips_dirs_missing_required_csvs(tmp_path):
    _write_seed(tmp_path / "0", {"s0": 0.0, "s1": 1.0}, {"i0": 0.0})
    partial = tmp_path / "1"
    partial.mkdir()
    pd.DataFrame({"subject_id": ["s0"], "score": [0.0]}).to_csv(
        partial / "ranking.csv", index=False
    )
    (tmp_path / "2").mkdir()
    assert [d.name for d in find_seed_dirs(tmp_path)] == ["0"]


# ---------------------------------------------------------------------------
# Leaderboard end-to-end
# ---------------------------------------------------------------------------


def test_anchors_pin_to_elo_endpoints_in_single_seed(tmp_path):
    _write_seed(
        tmp_path / "0",
        subject_scores={"low": -2.0, "mid": 0.0, "high": 1.0},
        item_difficulties={"i0": 0.0},
        score_std={"low": 0.1, "mid": 0.1, "high": 0.1},
    )
    board = Leaderboard(
        directory=tmp_path,
        anchor_low="low",
        anchor_high="high",
        elo_low=1000.0,
        elo_high=1600.0,
        rank_lo_quantile=0.025,
        rank_hi_quantile=0.975,
        uncertainty="posterior",
        rank_spread_method="monte_carlo",
        rank_spread_n_samples=200,
    )
    s = board.subjects.set_index("subject_id")
    assert s.loc["low", "score"] == pytest.approx(1000.0)
    assert s.loc["high", "score"] == pytest.approx(1600.0)
    assert board.n_seeds == 1


def test_two_affine_aligned_seeds_recover_same_elo(tmp_path):
    _write_two_aligned_seeds(tmp_path)
    board = Leaderboard(
        directory=tmp_path,
        anchor_low="S0",
        anchor_high="S2",
        elo_low=1000.0,
        elo_high=1600.0,
        rank_lo_quantile=0.025,
        rank_hi_quantile=0.975,
        uncertainty="seed",
        rank_spread_method="monte_carlo",
        rank_spread_n_samples=200,
    )
    s = board.subjects.set_index("subject_id")
    assert s.loc["S0", "score"] == pytest.approx(1000.0)
    assert s.loc["S1", "score"] == pytest.approx(1300.0)
    assert s.loc["S2", "score"] == pytest.approx(1600.0)
    # Both seeds collapse to identical elo, so seed-only std is zero.
    assert s["score_std"].max() == pytest.approx(0.0, abs=1e-6)


def test_uncertainty_modes_select_the_right_variance(tmp_path):
    _write_two_aligned_seeds(tmp_path)
    common = dict(
        directory=tmp_path,
        anchor_low="S0",
        anchor_high="S2",
        elo_low=1000.0,
        elo_high=1600.0,
        rank_lo_quantile=0.025,
        rank_hi_quantile=0.975,
        rank_spread_method="monte_carlo",
        rank_spread_n_samples=200,
    )
    board_post = Leaderboard(uncertainty="posterior", **common)
    board_seed = Leaderboard(uncertainty="seed", **common)
    board_total = Leaderboard(uncertainty="total", **common)

    # By construction, |a_k| * raw_std == 30 in both seeds, so posterior
    # std is exactly 30 for every subject.
    np.testing.assert_allclose(board_post.subjects["score_std"].values, 30.0)
    # Perfect affine alignment means seed-only std is zero.
    np.testing.assert_allclose(board_seed.subjects["score_std"].values, 0.0, atol=1e-6)
    # Total = sqrt(post^2 + seed^2) = post when seed = 0.
    np.testing.assert_allclose(
        board_total.subjects["score_std"].values,
        board_post.subjects["score_std"].values,
        atol=1e-6,
    )


def test_uncertainty_enum_member_accepted(tmp_path):
    _write_two_aligned_seeds(tmp_path)
    board = Leaderboard(
        directory=tmp_path,
        anchor_low="S0",
        anchor_high="S2",
        elo_low=1000.0,
        elo_high=1600.0,
        rank_lo_quantile=0.025,
        rank_hi_quantile=0.975,
        uncertainty=Uncertainty.SEED,
        rank_spread_method="monte_carlo",
        rank_spread_n_samples=200,
    )
    assert board.n_seeds == 2


def test_invalid_uncertainty_string_raises(tmp_path):
    _write_two_aligned_seeds(tmp_path)
    with pytest.raises(ValueError, match="not a valid Uncertainty"):
        Leaderboard(
            directory=tmp_path,
            anchor_low="S0",
            anchor_high="S2",
            elo_low=1000.0,
            elo_high=1600.0,
            rank_lo_quantile=0.025,
            rank_hi_quantile=0.975,
            uncertainty="bogus",
            rank_spread_method="monte_carlo",
            rank_spread_n_samples=200,
        )


def test_missing_anchor_raises_keyerror(tmp_path):
    _write_seed(
        tmp_path / "0",
        subject_scores={"a": 0.0, "b": 1.0},
        item_difficulties={"i": 0.0},
    )
    with pytest.raises(KeyError, match="anchor_low='missing'"):
        Leaderboard(
            directory=tmp_path,
            anchor_low="missing",
            anchor_high="b",
            elo_low=1000.0,
            elo_high=1600.0,
            rank_lo_quantile=0.025,
            rank_hi_quantile=0.975,
            uncertainty="seed",
            rank_spread_method="monte_carlo",
            rank_spread_n_samples=200,
        )


def test_identical_anchor_scores_raises(tmp_path):
    _write_seed(
        tmp_path / "0",
        subject_scores={"a": 0.5, "b": 0.5, "c": 1.0},
        item_difficulties={"i": 0.0},
    )
    with pytest.raises(ValueError, match="identical scores"):
        Leaderboard(
            directory=tmp_path,
            anchor_low="a",
            anchor_high="b",
            elo_low=1000.0,
            elo_high=1600.0,
            rank_lo_quantile=0.025,
            rank_hi_quantile=0.975,
            uncertainty="seed",
            rank_spread_method="monte_carlo",
            rank_spread_n_samples=200,
        )


def test_negative_slope_anchor_mapping_raises(tmp_path):
    # theta_low > theta_high while elo_low < elo_high -> non-monotone.
    _write_seed(
        tmp_path / "0",
        subject_scores={"low": 1.0, "high": -1.0},
        item_difficulties={"i": 0.0},
    )
    with pytest.raises(ValueError, match="monotone"):
        Leaderboard(
            directory=tmp_path,
            anchor_low="low",
            anchor_high="high",
            elo_low=1000.0,
            elo_high=1600.0,
            rank_lo_quantile=0.025,
            rank_hi_quantile=0.975,
            uncertainty="seed",
            rank_spread_method="monte_carlo",
            rank_spread_n_samples=200,
        )


def test_too_few_common_ids_between_seeds_raises(tmp_path):
    _write_seed(tmp_path / "0", {"a": 0.0, "b": 1.0}, {"i": 0.0})
    # Only "a" overlaps with seed 0; we need ≥ 2 common ids for LSQ.
    _write_seed(tmp_path / "1", {"a": 0.5, "x": 2.0}, {"i": 0.0})
    with pytest.raises(ValueError, match="fewer than 2 ids in common"):
        Leaderboard(
            directory=tmp_path,
            anchor_low="a",
            anchor_high="b",
            elo_low=1000.0,
            elo_high=1600.0,
            rank_lo_quantile=0.025,
            rank_hi_quantile=0.975,
            uncertainty="seed",
            rank_spread_method="monte_carlo",
            rank_spread_n_samples=200,
        )


def test_empty_directory_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        Leaderboard(
            directory=tmp_path,
            anchor_low="a",
            anchor_high="b",
            elo_low=1000.0,
            elo_high=1600.0,
            rank_lo_quantile=0.025,
            rank_hi_quantile=0.975,
            uncertainty="seed",
            rank_spread_method="monte_carlo",
            rank_spread_n_samples=200,
        )


def test_subjects_sorted_best_first_with_contiguous_ranks(tmp_path):
    _write_two_aligned_seeds(tmp_path)
    board = Leaderboard(
        directory=tmp_path,
        anchor_low="S0",
        anchor_high="S2",
        elo_low=1000.0,
        elo_high=1600.0,
        rank_lo_quantile=0.025,
        rank_hi_quantile=0.975,
        uncertainty="seed",
        rank_spread_method="monte_carlo",
        rank_spread_n_samples=200,
    )
    # Best (highest score) first, ranks are contiguous 1..N.
    assert list(board.subjects["rank"]) == [1, 2, 3]
    assert board.subjects.iloc[0]["subject_id"] == "S2"
    assert board.subjects.iloc[-1]["subject_id"] == "S0"
    # Items hardest-first (highest difficulty), ranks contiguous.
    assert list(board.items["rank"]) == [1, 2]
    assert board.items.iloc[0]["item_id"] == "R1"
