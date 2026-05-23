"""Tests for the private NavHard bundling script.

These cover the disk-scanning readers that turn raw evaluation outputs and
upstream metadata into the frozen ``response_matrix.csv`` / ``meta.json``.
They build a tiny data tree under tmp_path, so they need no real data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from bundle_navhard_leaderboard import (
    SubmissionMeta,
    _clean_team_name,
    _extract_submission_id,
    _extract_team_id,
    _read_scores,
    _read_submission_info,
    _read_team_names,
    collect,
    write_bundle,
)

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


class TestCleanTeamName:
    """Stripping HTML anchors and Markdown links out of team-name strings."""

    def test_html_anchor(self) -> None:
        assert _clean_team_name('<a href="http://x">My Team</a>') == "My Team"

    def test_markdown_link(self) -> None:
        assert _clean_team_name("[Team](http://x)") == "Team"

    def test_bold_markdown_link(self) -> None:
        assert _clean_team_name("**[Team](http://x)**") == "Team"

    def test_plain(self) -> None:
        assert _clean_team_name("  Plain Name  ") == "Plain Name"


class TestExtractIds:
    """Parsing team_id and submission_id out of an eval_dir name."""

    def test_extract_team_id(self) -> None:
        assert _extract_team_id(EVAL_DIR_NAME) == TEAM_ID

    def test_extract_submission_id(self) -> None:
        assert _extract_submission_id(EVAL_DIR_NAME, TEAM_ID) == SUBMISSION_ID


class TestReadTeamNames:
    """Loading the team_id to cleaned team-name map from teams.json."""

    def test_returns_cleaned_names(self, data_root: Path) -> None:
        names = _read_team_names(data_root / "teams.json")
        assert names == {TEAM_ID: "Cool Team"}

    def test_empty_file(self, tmp_path: Path) -> None:
        p = tmp_path / "empty_teams.json"
        p.write_text("{}")
        assert _read_team_names(p) == {}


class TestReadSubmissionInfo:
    """Loading submission_id to metadata map from the submission_info dir."""

    def test_parses_metadata(self, data_root: Path) -> None:
        from datetime import datetime

        info = _read_submission_info(data_root / "submission_info")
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
        assert _read_submission_info(d) == {}


class TestReadScores:
    """Reading per-scene scores from an eval dir's *_per_scene.csv."""

    def test_reads_csv(self, data_root: Path) -> None:
        eval_dir = data_root / "evaluations" / EVAL_DIR_NAME
        scores = _read_scores(eval_dir)
        assert isinstance(scores, pd.Series)
        assert scores.index.tolist() == ["scene_a", "scene_b", "scene_c"]
        assert scores["scene_a"] == pytest.approx(0.75)
        assert scores["scene_c"] == pytest.approx(0.91)

    def test_missing_csv_raises(self, tmp_path: Path) -> None:
        empty = tmp_path / "no_csv"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match="No \\*_per_scene.csv"):
            _read_scores(empty)


class TestCollect:
    """End-to-end: scan eval dirs, join scores with team names and metadata."""

    def test_collects_single_submission(self, data_root: Path) -> None:
        scores_by_eval_dir, metas = collect(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        assert list(scores_by_eval_dir) == [EVAL_DIR_NAME]
        assert len(metas) == 1
        m = metas[0]
        assert isinstance(m, SubmissionMeta)
        assert m.eval_dir == EVAL_DIR_NAME
        assert m.team_id == TEAM_ID
        assert m.team_name == "Cool Team"
        assert m.submission_id == SUBMISSION_ID
        assert m.repo == "CoolOrg/cool_model"
        assert m.submitted_at == "2025-10-25T18:22:52"
        assert m.selected is True
        assert m.public_score == {"extended_pdm_score_combined": 42.0}
        assert len(scores_by_eval_dir[EVAL_DIR_NAME]) == 3

    def test_unmatched_metadata_gives_defaults(self, data_root: Path) -> None:
        """Eval dir with no matching submission_info still collects."""
        other_team = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        other_dir = data_root / "evaluations" / f"{other_team}-abc__def"
        other_dir.mkdir()
        (other_dir / "2025.01.01.00.00.00_per_scene.csv").write_text(
            "scene_id,score\nscene_x,0.5\n"
        )

        _, metas = collect(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        unmatched = [m for m in metas if m.team_id == other_team]
        assert len(unmatched) == 1
        m = unmatched[0]
        assert m.team_name == "unknown"
        assert m.submitted_at is None
        assert m.selected is None
        assert m.repo == ""
        assert m.public_score == {}

    def test_skips_dirs_without_csv(self, data_root: Path) -> None:
        """Directories without *_per_scene.csv are skipped."""
        empty_dir = (
            data_root / "evaluations" / "ffffffff-ffff-ffff-ffff-ffffffffffff-x__y"
        )
        empty_dir.mkdir()

        scores_by_eval_dir, _ = collect(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        assert empty_dir.name not in scores_by_eval_dir

    def test_sorted_by_eval_dir(self, data_root: Path) -> None:
        """Collected order is sorted by eval_dir."""
        early_team = "00000000-0000-0000-0000-000000000000"
        early_dir = data_root / "evaluations" / f"{early_team}-aaa__bbb"
        early_dir.mkdir()
        (early_dir / "2025.01.01.00.00.00_per_scene.csv").write_text(
            "scene_id,score\nscene_a,0.1\n"
        )

        _, metas = collect(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        assert metas[0].team_id == early_team
        assert metas[1].team_id == TEAM_ID


class TestWriteBundle:
    """Writing the matrix + meta and round-tripping the matrix back."""

    def test_writes_files(self, data_root: Path, tmp_path: Path) -> None:
        scores_by_eval_dir, metas = collect(
            evals_dir=data_root / "evaluations",
            teams_path=data_root / "teams.json",
            info_dir=data_root / "submission_info",
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        matrix_path, meta_path = write_bundle(scores_by_eval_dir, metas, out_dir)

        df = pd.read_csv(matrix_path, index_col="eval_dir")
        assert df.shape == (1, 3)
        assert df.loc[EVAL_DIR_NAME, "scene_a"] == pytest.approx(0.75)
        records = json.loads(meta_path.read_text())
        assert records[0]["eval_dir"] == EVAL_DIR_NAME
