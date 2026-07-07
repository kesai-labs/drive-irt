"""Tests for drive_irt.ensemble."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

import drive_irt
from drive_irt.elo_scale import EloScale
from drive_irt.ensemble import EnsembleIRT, Uncertainty
from drive_irt.ensemble.help import find_seed_dirs
from drive_irt.irt import PosteriorSummary

_CFG = OmegaConf.to_container(
    OmegaConf.load(Path(drive_irt.__file__).parent / "configs" / "ensemble.yaml")
)
_ELO_DEFAULTS: dict[str, Any] = {
    k: v
    for k, v in _CFG["scale"].items()
    if k not in ("_target_", "anchor_low", "anchor_high")
}
_ENSEMBLE_DEFAULTS: dict[str, Any] = {
    k: v for k, v in _CFG.items() if k not in ("_target_", "directory", "scale")
}
_ENSEMBLE_DEFAULTS["rank_spread_n_samples"] = 200


def _scale(anchor_low: str, anchor_high: str, **overrides: Any) -> EloScale:
    """Build an EloScale from ensemble.yaml elo defaults plus per-test anchors."""
    return EloScale(
        anchor_low=anchor_low,
        anchor_high=anchor_high,
        **{**_ELO_DEFAULTS, **overrides},
    )


def _ensemble(
    results: list[PosteriorSummary],
    scale: EloScale,
    **overrides: Any,
) -> EnsembleIRT:
    """Build an EnsembleIRT from ensemble.yaml defaults plus per-test overrides."""
    return EnsembleIRT(
        results,
        scale=scale,
        **{**_ENSEMBLE_DEFAULTS, **overrides},
    )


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

    Reference seed: S0=-1, S1=0, S2=1 (theta units). Anchor affine to
    (1000, 1600) gives elo[S0]=1000, elo[S1]=1300, elo[S2]=1600.

    Seed 1: y = 2x + 3, so S0=1, S1=3, S2=5. LSQ fit against the reference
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
# EnsembleIRT end-to-end
# ---------------------------------------------------------------------------


def test_anchors_pin_to_elo_endpoints_in_single_seed():
    results = [
        _result(
            subject_scores={"low": -2.0, "mid": 0.0, "high": 1.0},
            item_difficulties={"i0": 0.0},
            score_std={"low": 0.1, "mid": 0.1, "high": 0.1},
        )
    ]
    board = _ensemble(results, _scale("low", "high"), uncertainty="posterior")
    s = board.subjects.set_index("subject_id")
    assert s.loc["low", "score"] == pytest.approx(1000.0)
    assert s.loc["high", "score"] == pytest.approx(1600.0)
    assert board.n_seeds == 1


def test_two_affine_aligned_seeds_recover_same_elo():
    board = _ensemble(_two_aligned_results(), _scale("S0", "S2"), uncertainty="seed")
    s = board.subjects.set_index("subject_id")
    assert s.loc["S0", "score"] == pytest.approx(1000.0)
    assert s.loc["S1", "score"] == pytest.approx(1300.0)
    assert s.loc["S2", "score"] == pytest.approx(1600.0)
    # Both seeds collapse to identical elo, so seed-only std is zero.
    assert s["score_std"].max() == pytest.approx(0.0, abs=1e-6)


def test_uncertainty_modes_select_the_right_variance():
    board_post = _ensemble(
        _two_aligned_results(),
        _scale("S0", "S2"),
        uncertainty="posterior",
    )
    board_seed = _ensemble(
        _two_aligned_results(), _scale("S0", "S2"), uncertainty="seed"
    )
    board_total = _ensemble(
        _two_aligned_results(), _scale("S0", "S2"), uncertainty="total"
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
    board = _ensemble(
        _two_aligned_results(),
        _scale("S0", "S2"),
        uncertainty=Uncertainty.SEED,
    )
    assert board.n_seeds == 2


def test_invalid_uncertainty_string_raises():
    with pytest.raises(ValueError, match="not a valid Uncertainty"):
        _ensemble(
            _two_aligned_results(),
            _scale("S0", "S2"),
            uncertainty="bogus",
        )


def test_missing_anchor_raises_keyerror():
    results = [_result({"a": 0.0, "b": 1.0}, {"i": 0.0})]
    with pytest.raises(KeyError, match="anchor_low='missing'"):
        _ensemble(results, _scale("missing", "b"), uncertainty="seed")


def test_identical_anchor_scores_raises():
    results = [_result({"a": 0.5, "b": 0.5, "c": 1.0}, {"i": 0.0})]
    with pytest.raises(ValueError, match="identical scores"):
        _ensemble(results, _scale("a", "b"), uncertainty="seed")


def test_negative_slope_anchor_mapping_raises():
    # theta_low > theta_high while elo_low < elo_high -> non-monotone.
    results = [_result({"low": 1.0, "high": -1.0}, {"i": 0.0})]
    with pytest.raises(ValueError, match="monotone"):
        _ensemble(results, _scale("low", "high"), uncertainty="seed")


def test_too_few_common_ids_between_seeds_raises():
    # Only "a" overlaps between the seeds; we need >= 2 common ids for LSQ.
    results = [
        _result({"a": 0.0, "b": 1.0}, {"i": 0.0}),
        _result({"a": 0.5, "x": 2.0}, {"i": 0.0}),
    ]
    with pytest.raises(ValueError, match="fewer than 2 ids in common"):
        _ensemble(results, _scale("a", "b"), uncertainty="seed")


def test_empty_results_raises_valueerror():
    with pytest.raises(ValueError, match="at least one PosteriorSummary"):
        _ensemble([], _scale("a", "b"), uncertainty="seed")


def test_items_use_subject_derived_affine():
    """Difficulties live in the same space as abilities, so the per-seed
    affine fit on subjects should map items onto the anchor scale too, with no
    independent fit on items.

    Reference seed: subjects S0=-1, S1=0, S2=1 with anchor mapping (a=300, b=1300)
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
    board = _ensemble(results, _scale("S0", "S2"), uncertainty="seed")
    items = board.items.set_index("item_id")
    assert items.loc["R0", "difficulty"] == pytest.approx(1150.0)
    assert items.loc["R1", "difficulty"] == pytest.approx(1450.0)
    assert items["difficulty_std"].max() == pytest.approx(0.0, abs=1e-6)


def test_subjects_and_items_sorted_best_first_with_contiguous_ranks():
    board = _ensemble(_two_aligned_results(), _scale("S0", "S2"), uncertainty="seed")
    # Best (highest score) first, ranks are contiguous 1..N.
    assert list(board.subjects["rank"]) == [1, 2, 3]
    assert board.subjects.iloc[0]["subject_id"] == "S2"
    assert board.subjects.iloc[-1]["subject_id"] == "S0"
    # Items hardest-first (highest difficulty), ranks contiguous.
    assert list(board.items["rank"]) == [1, 2]
    assert board.items.iloc[0]["item_id"] == "R1"


def test_to_dict_carries_scale_anchors():
    board = _ensemble(_two_aligned_results(), _scale("S0", "S2"), uncertainty="seed")
    payload = board.to_dict()
    assert payload["anchor_low"] == "S0"
    assert payload["anchor_high"] == "S2"
    assert payload["n_seeds"] == 2


def test_rank_spread_zero_when_seeds_agree():
    board = _ensemble(_two_aligned_results(), _scale("S0", "S2"), uncertainty="seed")
    assert (board.subjects["rank_spread"] == 0).all()
    assert (board.items["rank_spread"] == 0).all()


def test_rank_spread_counts_position_change_across_seeds():
    # Anchors S0/S2 keep a common frame; the middle subjects M0/M1 swap order
    # between the two seeds, so each moves one position -> spread 1.
    results = [
        _result({"S0": 0.0, "M0": 1.0, "M1": 2.0, "S2": 3.0}, {"i0": 0.0, "i1": 1.0}),
        _result({"S0": 0.0, "M0": 2.0, "M1": 1.0, "S2": 3.0}, {"i0": 0.0, "i1": 1.0}),
    ]
    board = _ensemble(results, _scale("S0", "S2"), uncertainty="seed")
    spread = board.subjects.set_index("subject_id")["rank_spread"]
    assert spread["M0"] == 1
    assert spread["M1"] == 1
    assert spread["S0"] == 0
    assert spread["S2"] == 0


def test_no_scale_aligns_onto_first_seed_raw_scale():
    # Seed 1 is exactly 2x+3 of seed 0; with no EloScale the ensemble aligns it
    # back onto seed 0's own raw scale, recovering seed 0's values.
    board = EnsembleIRT(_two_aligned_results(), uncertainty="seed")
    assert board.scale is None
    s = board.subjects.set_index("subject_id")
    assert s.loc["S0", "score"] == pytest.approx(-1.0)
    assert s.loc["S2", "score"] == pytest.approx(1.0)
    assert (board.subjects["rank_spread"] == 0).all()
    payload = board.to_dict()
    assert payload["anchor_low"] is None
    assert payload["anchor_high"] is None


def test_self_test_returns_report_with_movers():
    results = [
        _result({"S0": 0.0, "M0": 1.0, "M1": 2.0, "S2": 3.0}, {"i0": 0.0, "i1": 1.0}),
        _result({"S0": 0.0, "M0": 2.0, "M1": 1.0, "S2": 3.0}, {"i0": 0.0, "i1": 1.0}),
    ]
    board = _ensemble(results, _scale("S0", "S2"), uncertainty="seed")
    report = board.self_test()
    assert report.n_seeds == 2
    # Two of four subjects (M0, M1) swap ranks between the seeds.
    assert report.subjects.n == 4
    assert report.subjects.n_stable == 2
    assert report.subjects.max_spread == 1
    mover_ids = {sid for sid, _, _ in report.subjects.movers}
    assert {"M0", "M1"} <= mover_ids
    # Items never move.
    assert report.items.n_stable == report.items.n
    # str renders the block, matching the object's own __str__.
    text = str(report)
    assert "2 seeds" in text
    assert str(board) == text


# ---------------------------------------------------------------------------
# EnsembleIRT.from_directory (disk-loading convenience)
# ---------------------------------------------------------------------------


def test_from_directory_loads_seeds_and_matches_in_memory(tmp_path):
    # Write the same two aligned seeds to disk and confirm from_directory
    # reproduces the in-memory ensemble exactly.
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
    on_disk = EnsembleIRT.from_directory(
        tmp_path,
        scale=_scale("S0", "S2"),
        **{**_ENSEMBLE_DEFAULTS, "uncertainty": "seed"},
    )
    in_memory = _ensemble(
        _two_aligned_results(), _scale("S0", "S2"), uncertainty="seed"
    )
    assert on_disk.n_seeds == 2
    pd.testing.assert_frame_equal(on_disk.subjects, in_memory.subjects)
    pd.testing.assert_frame_equal(on_disk.items, in_memory.items)


def test_from_directory_empty_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        EnsembleIRT.from_directory(
            tmp_path,
            scale=_scale("a", "b"),
            **{**_ENSEMBLE_DEFAULTS, "uncertainty": "seed"},
        )
