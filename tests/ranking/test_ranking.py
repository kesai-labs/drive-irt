"""Tests for drive_irt.ranking.

The end-to-end tests build PosteriorSummary objects in memory and feed them straight
to Ranking, exercising the align -> aggregate path without touching disk. The
find_seed_dirs and Ranking.from_directory tests still write per-seed CSVs to a
tmp_path to cover the directory-loading convenience path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

import drive_irt
from drive_irt.irt import PosteriorSummary
from drive_irt.ranking import Ranking, Uncertainty
from drive_irt.ranking.help import (
    anchor_affine,
    find_seed_dirs,
    fit_affine,
)

# Ranking defaults come from the shipped ranking.yaml so the tests don't
# re-hardcode elo / quantile / spread settings; only results and the per-test
# anchors / uncertainty vary. rank_spread_n_samples drops to 200 to keep the
# Monte-Carlo step fast.
_RANKING_DEFAULTS: dict[str, Any] = {
    k: v
    for k, v in OmegaConf.to_container(
        OmegaConf.load(Path(drive_irt.__file__).parent / "configs" / "ranking.yaml")
    ).items()
    if k not in ("_target_", "directory", "anchor_low", "anchor_high")
}
_RANKING_DEFAULTS["rank_spread_n_samples"] = 200


def _ranking(results: list[PosteriorSummary], **overrides: Any) -> Ranking:
    """Build a Ranking from ranking.yaml defaults plus per-test overrides.

    Constructs Ranking directly (not via Hydra instantiate) so __init__
    validation errors surface as their native ValueError / KeyError instead
    of Hydra's InstantiationException wrapper.
    """
    return Ranking(results, **{**_RANKING_DEFAULTS, **overrides})


def _result(
    subject_scores: dict[str, float],
    item_difficulties: dict[str, float],
    score_std: dict[str, float] | None = None,
    diff_std: dict[str, float] | None = None,
) -> PosteriorSummary:
    """Build a single-seed PosteriorSummary from plain dicts."""
    return PosteriorSummary(
        subject_ids=list(subject_scores.keys()),
        scores=np.array(list(subject_scores.values()), dtype=np.float32),
        item_ids=list(item_difficulties.keys()),
        difficulties=np.array(list(item_difficulties.values()), dtype=np.float32),
        score_uncertainty=(
            np.array([score_std[k] for k in subject_scores], dtype=np.float32)
            if score_std is not None
            else None
        ),
        difficulty_uncertainty=(
            np.array([diff_std[k] for k in item_difficulties], dtype=np.float32)
            if diff_std is not None
            else None
        ),
    )


def _two_aligned_results() -> list[PosteriorSummary]:
    """Two seeds whose subject scores are exactly affine to each other.

    Anchor seed: S0=-1, S1=0, S2=1 (theta units). Anchor affine to
    (1000, 1600) gives elo[S0]=1000, elo[S1]=1300, elo[S2]=1600.

    Seed 1: y = 2x + 3, so S0=1, S1=3, S2=5. LSQ fit against the anchor
    seed's scaled values recovers a1=150, b1=850, mapping back to the
    same elo for every subject.

    Posterior std picked so that |a_k| * raw_std == 30 in both seeds.
    """
    return [
        _result(
            subject_scores={"S0": -1.0, "S1": 0.0, "S2": 1.0},
            item_difficulties={"R0": -1.0, "R1": 1.0},
            score_std={"S0": 0.1, "S1": 0.1, "S2": 0.1},
            diff_std={"R0": 0.05, "R1": 0.05},
        ),
        _result(
            subject_scores={"S0": 1.0, "S1": 3.0, "S2": 5.0},
            item_difficulties={"R0": 0.0, "R1": 4.0},
            score_std={"S0": 0.2, "S1": 0.2, "S2": 0.2},
            diff_std={"R0": 0.1, "R1": 0.1},
        ),
    ]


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
# Ranking end-to-end
# ---------------------------------------------------------------------------


def test_anchors_pin_to_elo_endpoints_in_single_seed():
    results = [
        _result(
            subject_scores={"low": -2.0, "mid": 0.0, "high": 1.0},
            item_difficulties={"i0": 0.0},
            score_std={"low": 0.1, "mid": 0.1, "high": 0.1},
        )
    ]
    board = _ranking(
        results, anchor_low="low", anchor_high="high", uncertainty="posterior"
    )
    s = board.subjects.set_index("subject_id")
    assert s.loc["low", "score"] == pytest.approx(1000.0)
    assert s.loc["high", "score"] == pytest.approx(1600.0)
    assert board.n_seeds == 1


def test_two_affine_aligned_seeds_recover_same_elo():
    board = _ranking(
        _two_aligned_results(), anchor_low="S0", anchor_high="S2", uncertainty="seed"
    )
    s = board.subjects.set_index("subject_id")
    assert s.loc["S0", "score"] == pytest.approx(1000.0)
    assert s.loc["S1", "score"] == pytest.approx(1300.0)
    assert s.loc["S2", "score"] == pytest.approx(1600.0)
    # Both seeds collapse to identical elo, so seed-only std is zero.
    assert s["score_std"].max() == pytest.approx(0.0, abs=1e-6)


def test_uncertainty_modes_select_the_right_variance():
    board_post = _ranking(
        _two_aligned_results(),
        anchor_low="S0",
        anchor_high="S2",
        uncertainty="posterior",
    )
    board_seed = _ranking(
        _two_aligned_results(), anchor_low="S0", anchor_high="S2", uncertainty="seed"
    )
    board_total = _ranking(
        _two_aligned_results(), anchor_low="S0", anchor_high="S2", uncertainty="total"
    )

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


def test_uncertainty_enum_member_accepted():
    board = _ranking(
        _two_aligned_results(),
        anchor_low="S0",
        anchor_high="S2",
        uncertainty=Uncertainty.SEED,
    )
    assert board.n_seeds == 2


def test_invalid_uncertainty_string_raises():
    with pytest.raises(ValueError, match="not a valid Uncertainty"):
        _ranking(
            _two_aligned_results(),
            anchor_low="S0",
            anchor_high="S2",
            uncertainty="bogus",
        )


def test_missing_anchor_raises_keyerror():
    results = [_result({"a": 0.0, "b": 1.0}, {"i": 0.0})]
    with pytest.raises(KeyError, match="anchor_low='missing'"):
        _ranking(results, anchor_low="missing", anchor_high="b", uncertainty="seed")


def test_identical_anchor_scores_raises():
    results = [_result({"a": 0.5, "b": 0.5, "c": 1.0}, {"i": 0.0})]
    with pytest.raises(ValueError, match="identical scores"):
        _ranking(results, anchor_low="a", anchor_high="b", uncertainty="seed")


def test_negative_slope_anchor_mapping_raises():
    # theta_low > theta_high while elo_low < elo_high -> non-monotone.
    results = [_result({"low": 1.0, "high": -1.0}, {"i": 0.0})]
    with pytest.raises(ValueError, match="monotone"):
        _ranking(results, anchor_low="low", anchor_high="high", uncertainty="seed")


def test_too_few_common_ids_between_seeds_raises():
    # Only "a" overlaps between the seeds; we need >= 2 common ids for LSQ.
    results = [
        _result({"a": 0.0, "b": 1.0}, {"i": 0.0}),
        _result({"a": 0.5, "x": 2.0}, {"i": 0.0}),
    ]
    with pytest.raises(ValueError, match="fewer than 2 ids in common"):
        _ranking(results, anchor_low="a", anchor_high="b", uncertainty="seed")


def test_empty_results_raises_valueerror():
    with pytest.raises(ValueError, match="at least one PosteriorSummary"):
        _ranking([], anchor_low="a", anchor_high="b", uncertainty="seed")


def test_items_use_subject_derived_affine():
    """Difficulties live in the same space as abilities, so the per-seed
    affine fit on subjects should map items onto the anchor scale too, with no
    independent fit on items.

    Anchor seed: subjects S0=-1, S1=0, S2=1 with anchor mapping (a=300, b=1300)
    sends abilities to (1000, 1300, 1600). Items R0=-0.5, R1=0.5 then map to
    (1150, 1450). Seed 1 is y=2x+3 of both subjects AND items; its fitted
    subject affine (a=150, b=850) applied to items {R0=2, R1=4} also gives
    (1150, 1450), so seed-only std on items must be zero.
    """
    results = [
        _result(
            subject_scores={"S0": -1.0, "S1": 0.0, "S2": 1.0},
            item_difficulties={"R0": -0.5, "R1": 0.5},
        ),
        _result(
            subject_scores={"S0": 1.0, "S1": 3.0, "S2": 5.0},
            item_difficulties={"R0": 2.0, "R1": 4.0},
        ),
    ]
    board = _ranking(results, anchor_low="S0", anchor_high="S2", uncertainty="seed")
    items = board.items.set_index("item_id")
    assert items.loc["R0", "difficulty"] == pytest.approx(1150.0)
    assert items.loc["R1", "difficulty"] == pytest.approx(1450.0)
    assert items["difficulty_std"].max() == pytest.approx(0.0, abs=1e-6)


def test_subjects_and_items_sorted_best_first_with_contiguous_ranks():
    board = _ranking(
        _two_aligned_results(), anchor_low="S0", anchor_high="S2", uncertainty="seed"
    )
    # Best (highest score) first, ranks are contiguous 1..N.
    assert list(board.subjects["rank"]) == [1, 2, 3]
    assert board.subjects.iloc[0]["subject_id"] == "S2"
    assert board.subjects.iloc[-1]["subject_id"] == "S0"
    # Items hardest-first (highest difficulty), ranks contiguous.
    assert list(board.items["rank"]) == [1, 2]
    assert board.items.iloc[0]["item_id"] == "R1"


# ---------------------------------------------------------------------------
# Ranking.from_directory (disk-loading convenience)
# ---------------------------------------------------------------------------


def test_from_directory_loads_seeds_and_matches_in_memory(tmp_path):
    # Write the same two aligned seeds to disk and confirm from_directory
    # reproduces the in-memory ranking exactly.
    _write_seed(
        tmp_path / "0",
        subject_scores={"S0": -1.0, "S1": 0.0, "S2": 1.0},
        item_difficulties={"R0": -1.0, "R1": 1.0},
        score_std={"S0": 0.1, "S1": 0.1, "S2": 0.1},
        diff_std={"R0": 0.05, "R1": 0.05},
    )
    _write_seed(
        tmp_path / "1",
        subject_scores={"S0": 1.0, "S1": 3.0, "S2": 5.0},
        item_difficulties={"R0": 0.0, "R1": 4.0},
        score_std={"S0": 0.2, "S1": 0.2, "S2": 0.2},
        diff_std={"R0": 0.1, "R1": 0.1},
    )
    on_disk = Ranking.from_directory(
        tmp_path,
        anchor_low="S0",
        anchor_high="S2",
        **{**_RANKING_DEFAULTS, "uncertainty": "seed"},
    )
    in_memory = _ranking(
        _two_aligned_results(), anchor_low="S0", anchor_high="S2", uncertainty="seed"
    )
    assert on_disk.n_seeds == 2
    pd.testing.assert_frame_equal(on_disk.subjects, in_memory.subjects)
    pd.testing.assert_frame_equal(on_disk.items, in_memory.items)


def test_from_directory_empty_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        Ranking.from_directory(
            tmp_path,
            anchor_low="a",
            anchor_high="b",
            **{**_RANKING_DEFAULTS, "uncertainty": "seed"},
        )
