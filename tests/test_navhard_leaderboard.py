"""Tests for alpasim_metric.datasets.navhard_leaderboard (readers + data classes)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from alpasim_metric.datasets.navhard_leaderboard.help import (
    Submission,
    _dedup_submissions,
    load_submissions,
)
from alpasim_metric.datasets.navhard_leaderboard.help import (
    _clean_team_name as clean_team_name,
)
from alpasim_metric.datasets.navhard_leaderboard.help import (
    _extract_submission_id as extract_submission_id,
)
from alpasim_metric.datasets.navhard_leaderboard.help import (
    _extract_team_id as extract_team_id,
)
from alpasim_metric.datasets.navhard_leaderboard.help import (
    _read_scores as read_scores,
)
from alpasim_metric.datasets.navhard_leaderboard.help import (
    _read_submission_info as read_submission_info,
)
from alpasim_metric.datasets.navhard_leaderboard.help import (
    _read_team_names as read_team_names,
)

# ---------------------------------------------------------------------------
# Fixtures — tiny on-disk data that mirrors the real layout
# ---------------------------------------------------------------------------

TEAM_ID = "006d8f09-be56-4989-b141-9099286d9eb9"
COMMIT_HASH = "5d6997a01c2544ddccd2e8bcc0efb09cf1ae29e7"
RUN_UUID = "9a0afd2d-adee-4b1d-8008-3b3b76ca3c71"
SUBMISSION_ID = f"{COMMIT_HASH}__{RUN_UUID}"
EVAL_DIR_NAME = f"{TEAM_ID}-{SUBMISSION_ID}"


@pytest.fixture()
def data_root(tmp_path: Path) -> Path:
    """Create a minimal data tree under tmp_path and return its root."""
    # --- teams.json ---
    teams_path = tmp_path / "teams.json"
    teams_path.write_text(
        json.dumps(
            {
                TEAM_ID: {
                    "id": TEAM_ID,
                    "name": '<a href="https://example.com">Cool Team</a>',
                    "members": ["u1"],
                    "leader": "u1",
                }
            }
        )
    )

    # --- submission_info ---
    info_dir = tmp_path / "submission_info"
    info_dir.mkdir()
    (info_dir / f"{TEAM_ID}.json").write_text(
        json.dumps(
            {
                "id": TEAM_ID,
                "submissions": [
                    {
                        "datetime": "2025-10-25 18:22:52",
                        "submission_id": SUBMISSION_ID,
                        "submission_comment": "final run",
                        "submission_repo": "CoolOrg/cool_model",
                        "space_id": "AGC2025/comp-xyz",
                        "submitted_by": "u1",
                        "status": 4,
                        "selected": True,
                        "public_score": {"extended_pdm_score_combined": 42.0},
                        "private_score": {},
                    }
                ],
            }
        )
    )

    # --- evaluation output ---
    eval_dir = tmp_path / "evaluations" / EVAL_DIR_NAME
    eval_dir.mkdir(parents=True)
    csv_path = eval_dir / "2025.10.25.18.30.00_per_scene.csv"
    csv_path.write_text("scene_id,score\nscene_a,0.75\nscene_b,0.42\nscene_c,0.91\n")

    return tmp_path


# ---------------------------------------------------------------------------
# Unit tests — helpers
# ---------------------------------------------------------------------------


class TestCleanTeamName:
    def test_html_anchor(self) -> None:
        assert clean_team_name('<a href="http://x">My Team</a>') == "My Team"

    def test_markdown_link(self) -> None:
        assert clean_team_name("[Team](http://x)") == "Team"

    def test_bold_markdown_link(self) -> None:
        assert clean_team_name("**[Team](http://x)**") == "Team"

    def test_plain(self) -> None:
        assert clean_team_name("  Plain Name  ") == "Plain Name"


class TestExtractIds:
    def test_extract_team_id(self) -> None:
        assert extract_team_id(EVAL_DIR_NAME) == TEAM_ID

    def test_extract_submission_id(self) -> None:
        assert extract_submission_id(EVAL_DIR_NAME, TEAM_ID) == SUBMISSION_ID


# ---------------------------------------------------------------------------
# Unit tests — per-source readers
# ---------------------------------------------------------------------------


class TestReadTeamNames:
    def test_returns_cleaned_names(self, data_root: Path) -> None:
        names = read_team_names(data_root / "teams.json")
        assert names == {TEAM_ID: "Cool Team"}

    def test_empty_file(self, tmp_path: Path) -> None:
        p = tmp_path / "empty_teams.json"
        p.write_text("{}")
        assert read_team_names(p) == {}


class TestReadSubmissionInfo:
    def test_parses_metadata(self, data_root: Path) -> None:
        info = read_submission_info(data_root / "submission_info")
        assert SUBMISSION_ID in info
        meta = info[SUBMISSION_ID]
        assert meta["repo"] == "CoolOrg/cool_model"
        assert meta["submitted_at"] == datetime(2025, 10, 25, 18, 22, 52)
        assert meta["selected"] is True
        assert meta["comment"] == "final run"
        assert meta["public_score"] == {"extended_pdm_score_combined": 42.0}
        assert meta["private_score"] == {}

    def test_empty_dir(self, tmp_path: Path) -> None:
        d = tmp_path / "empty_info"
        d.mkdir()
        assert read_submission_info(d) == {}


class TestReadScores:
    def test_reads_csv(self, data_root: Path) -> None:
        eval_dir = data_root / "evaluations" / EVAL_DIR_NAME
        scores = read_scores(eval_dir)
        assert isinstance(scores, pd.Series)
        assert scores.index.tolist() == ["scene_a", "scene_b", "scene_c"]
        assert scores["scene_a"] == pytest.approx(0.75)
        assert scores["scene_c"] == pytest.approx(0.91)

    def test_missing_csv_raises(self, tmp_path: Path) -> None:
        empty = tmp_path / "no_csv"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match="No \\*_per_scene.csv"):
            read_scores(empty)


# ---------------------------------------------------------------------------
# Integration test — load_submissions
# ---------------------------------------------------------------------------


class TestLoadSubmissions:
    def test_loads_single_submission(self, data_root: Path) -> None:
        subs = load_submissions(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        assert len(subs) == 1
        s = subs[0]
        assert isinstance(s, Submission)
        assert s.eval_dir == EVAL_DIR_NAME
        assert s.team_id == TEAM_ID
        assert s.team_name == "Cool Team"
        assert s.submission_id == SUBMISSION_ID
        assert s.repo == "CoolOrg/cool_model"
        assert s.submitted_at == datetime(2025, 10, 25, 18, 22, 52)
        assert s.selected is True
        assert s.comment == "final run"
        assert s.public_score == {"extended_pdm_score_combined": 42.0}
        assert len(s.scores) == 3

    def test_unmatched_metadata_gives_defaults(self, data_root: Path) -> None:
        """Eval dir with no matching submission_info still loads."""
        other_team = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        other_dir = data_root / "evaluations" / f"{other_team}-abc__def"
        other_dir.mkdir()
        (other_dir / "2025.01.01.00.00.00_per_scene.csv").write_text(
            "scene_id,score\nscene_x,0.5\n"
        )

        subs = load_submissions(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        unmatched = [s for s in subs if s.team_id == other_team]
        assert len(unmatched) == 1
        s = unmatched[0]
        assert s.team_name == "unknown"
        assert s.submitted_at is None
        assert s.selected is None
        assert s.repo == ""
        assert s.public_score == {}

    def test_skips_dirs_without_csv(self, data_root: Path) -> None:
        """Directories without *_per_scene.csv are skipped."""
        empty_dir = (
            data_root / "evaluations" / "ffffffff-ffff-ffff-ffff-ffffffffffff-x__y"
        )
        empty_dir.mkdir()

        subs = load_submissions(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        eval_dirs = [s.eval_dir for s in subs]
        assert empty_dir.name not in eval_dirs

    def test_sorted_by_eval_dir(self, data_root: Path) -> None:
        """Returned list is sorted by eval_dir."""
        # Add a second submission that sorts before the existing one
        early_team = "00000000-0000-0000-0000-000000000000"
        early_dir = data_root / "evaluations" / f"{early_team}-aaa__bbb"
        early_dir.mkdir()
        (early_dir / "2025.01.01.00.00.00_per_scene.csv").write_text(
            "scene_id,score\nscene_a,0.1\n"
        )

        subs = load_submissions(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        assert subs[0].team_id == early_team
        assert subs[1].team_id == TEAM_ID


# ---------------------------------------------------------------------------
# _dedup_submissions
# ---------------------------------------------------------------------------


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
