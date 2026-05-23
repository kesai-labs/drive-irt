"""Tests for the bundled navhard_leaderboard dataset (loader + dedup).

The disk-scanning logic that produces the bundle now lives in
``scripts/bundle_navhard_leaderboard.py`` and is tested there. Here we
cover the package's runtime path: reconstructing submissions from the
shipped files and applying dataset-level filters.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from alpasim_metric.datasets.navhard_leaderboard import NavHardLeaderboard
from alpasim_metric.datasets.navhard_leaderboard.help import (
    Submission,
    _dedup_submissions,
    load_bundled_submissions,
)


@pytest.fixture()
def bundle(tmp_path: Path) -> tuple[Path, Path]:
    """Write a tiny response_matrix.csv + meta.json and return their paths.

    Two submissions over three scenes; the second is missing scene_c so its
    cell is blank, exercising the NaN-drop on reconstruction.
    """
    matrix_path = tmp_path / "response_matrix.csv"
    matrix_path.write_text(
        "eval_dir,scene_a,scene_b,scene_c\n"
        "team1-aaa__bbb,0.75,0.42,0.91\n"
        "team2-ccc__ddd,0.10,0.20,\n"
    )
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(
        json.dumps(
            [
                {
                    "eval_dir": "team1-aaa__bbb",
                    "team_id": "team1",
                    "team_name": "Cool Team",
                    "submission_id": "aaa__bbb",
                    "repo": "CoolOrg/cool_model",
                    "submitted_at": "2025-10-25T18:22:52",
                    "selected": True,
                    "comment": "final run",
                    "public_score": {"extended_pdm_score_combined": 42.0},
                    "private_score": {},
                },
                {
                    "eval_dir": "team2-ccc__ddd",
                    "team_id": "team2",
                    "team_name": "unknown",
                    "submission_id": "ccc__ddd",
                    "repo": "",
                    "submitted_at": None,
                    "selected": None,
                    "comment": "",
                    "public_score": {},
                    "private_score": {},
                },
            ]
        )
    )
    return matrix_path, meta_path


class TestLoadBundledSubmissions:
    """Reconstructing Submission objects from the shipped files."""

    def test_reconstructs_all_fields(self, bundle: tuple[Path, Path]) -> None:
        matrix_path, meta_path = bundle
        subs = load_bundled_submissions(matrix_path, meta_path)
        assert len(subs) == 2
        s = subs[0]
        assert isinstance(s, Submission)
        assert s.eval_dir == "team1-aaa__bbb"
        assert s.team_id == "team1"
        assert s.team_name == "Cool Team"
        assert s.submission_id == "aaa__bbb"
        assert s.repo == "CoolOrg/cool_model"
        assert s.submitted_at == datetime(2025, 10, 25, 18, 22, 52)
        assert s.selected is True
        assert s.comment == "final run"
        assert s.public_score == {"extended_pdm_score_combined": 42.0}
        assert s.scores["scene_a"] == pytest.approx(0.75)
        assert len(s.scores) == 3

    def test_missing_timestamp_is_none(self, bundle: tuple[Path, Path]) -> None:
        matrix_path, meta_path = bundle
        subs = load_bundled_submissions(matrix_path, meta_path)
        assert subs[1].submitted_at is None
        assert subs[1].selected is None

    def test_missing_scene_dropped(self, bundle: tuple[Path, Path]) -> None:
        """A blank cell becomes an absent scene, not a NaN entry."""
        matrix_path, meta_path = bundle
        subs = load_bundled_submissions(matrix_path, meta_path)
        assert "scene_c" not in subs[1].scores.index
        assert len(subs[1].scores) == 2


class TestNavHardLeaderboardLoad:
    """Smoke test against the real files shipped inside the package."""

    def test_loads_shipped_bundle(self) -> None:
        d = NavHardLeaderboard(number_submissions=False)
        d.load()
        n_subjects = len(d.subject_ids)
        n_items = len(d.item_ids)
        assert n_subjects > 0
        assert n_items > 0
        assert d.response_matrix.shape == (n_subjects, n_items)

    def test_threshold_binarizes(self) -> None:
        d = NavHardLeaderboard(number_submissions=False, threshold=0.5)
        d.load()
        assert set(pd.unique(d.response_matrix.ravel())).issubset({0.0, 1.0})
        assert d.metas_dict["chosen_threshold"] == 0.5


def _make_submission(
    team_id: str,
    eval_dir: str,
    scores: dict[str, float],
    submitted_at: datetime | None = None,
) -> Submission:
    """Helper to build a minimal Submission for dedup tests."""
    return Submission(
        eval_dir=eval_dir,
        team_id=team_id,
        team_name="team",
        submission_id="sub",
        repo="",
        submitted_at=submitted_at,
        selected=None,
        comment="",
        public_score={},
        private_score={},
        scores=pd.Series(scores),
    )


class TestDedupSubmissions:
    """Collapsing same-team submissions that share an identical per-scene score vector."""

    def test_removes_same_team_same_scores(self) -> None:
        subs = [
            _make_submission("t1", "t1-a__1", {"s1": 0.5, "s2": 0.9}),
            _make_submission("t1", "t1-b__2", {"s1": 0.5, "s2": 0.9}),
        ]
        result = _dedup_submissions(subs)
        assert len(result) == 1

    def test_keeps_same_team_different_scores(self) -> None:
        subs = [
            _make_submission("t1", "t1-a__1", {"s1": 0.5, "s2": 0.9}),
            _make_submission("t1", "t1-b__2", {"s1": 0.5, "s2": 0.8}),
        ]
        result = _dedup_submissions(subs)
        assert len(result) == 2

    def test_keeps_different_teams_same_scores(self) -> None:
        subs = [
            _make_submission("t1", "t1-a__1", {"s1": 0.5, "s2": 0.9}),
            _make_submission("t2", "t2-a__1", {"s1": 0.5, "s2": 0.9}),
        ]
        result = _dedup_submissions(subs)
        assert len(result) == 2

    def test_keeps_later_submission(self) -> None:
        early = datetime(2025, 1, 1)
        late = datetime(2025, 6, 1)
        subs = [
            _make_submission("t1", "t1-a__1", {"s1": 0.5}, submitted_at=late),
            _make_submission("t1", "t1-b__2", {"s1": 0.5}, submitted_at=early),
        ]
        result = _dedup_submissions(subs)
        assert len(result) == 1
        assert result[0].eval_dir == "t1-a__1"

    def test_scene_order_independent(self) -> None:
        """Same scores in different scene order should still dedup."""
        subs = [
            _make_submission("t1", "t1-a__1", {"s1": 0.5, "s2": 0.9}),
            _make_submission("t1", "t1-b__2", {"s2": 0.9, "s1": 0.5}),
        ]
        result = _dedup_submissions(subs)
        assert len(result) == 1

    def test_preserves_order(self) -> None:
        subs = [
            _make_submission("t1", "t1-a__1", {"s1": 0.1}),
            _make_submission("t2", "t2-a__1", {"s1": 0.2}),
            _make_submission("t1", "t1-b__2", {"s1": 0.3}),
        ]
        result = _dedup_submissions(subs)
        assert [s.eval_dir for s in result] == ["t1-a__1", "t2-a__1", "t1-b__2"]

    def test_empty_list(self) -> None:
        assert _dedup_submissions([]) == []
