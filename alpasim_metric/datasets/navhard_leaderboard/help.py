"""Private helpers for the NavHard leaderboard dataset."""

from __future__ import annotations

import enum
import pickle
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd


@dataclass
class Submission:
    """A single evaluated submission with all available metadata and scores.

    Attributes:
        eval_dir: Full evaluation directory name
            (``{team_id}-{commit_hash}__{run_uuid}``).
        team_id: Team UUID extracted from *eval_dir*.
        team_name: Human-readable team name from ``teams.json``.
        submission_id: The ``{commit_hash}__{run_uuid}`` part of *eval_dir*.
        repo: GitHub repo string (e.g. ``"Org/repo_name"``).
        submitted_at: Submission timestamp, *None* when metadata is missing.
        selected: Whether the submission was selected on the leaderboard.
        comment: Free-text submission comment.
        public_score: Public leaderboard sub-metric dict (19 keys, or empty).
        private_score: Private leaderboard sub-metric dict.
        scores: Per-scene driving scores, index = scene token, values = float.
    """

    eval_dir: str
    team_id: str
    team_name: str
    submission_id: str
    repo: str
    submitted_at: datetime | None
    selected: bool | None
    comment: str
    public_score: dict[str, float]
    private_score: dict[str, float]
    scores: pd.Series


class DrivingCommand(enum.IntEnum):
    """Navigation command at a navsim frame.

    Values correspond to the index in the one-hot ``driving_command``
    array stored on each frame — use ``DrivingCommand(int(cmd.argmax()))``
    to decode.
    """

    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2
    UNKNOWN = 3


def _parse_submission_datetime(dt_str: str) -> datetime:
    """Parse the ``"YYYY-MM-DD HH:MM:SS"`` format used in submission info."""
    return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")


@lru_cache(maxsize=1)
def _read_scene_to_log(attr_csv: Path) -> dict[str, str]:
    """Build a ``scene_token -> log_name`` map from the attributes CSV."""
    df = pd.read_csv(
        attr_csv, usecols=["log_name", "previous_original_scene_initial_token"]
    ).drop_duplicates("previous_original_scene_initial_token")
    return dict(zip(df["previous_original_scene_initial_token"], df["log_name"]))


@lru_cache(maxsize=64)
def _read_log_frames(log_path: Path) -> dict[str, dict]:
    """Load a navsim log pickle and index frames by ``token``."""
    frames = pickle.loads(log_path.read_bytes())
    return {f["token"]: f for f in frames}


def _dedup_submissions(submissions: list[Submission]) -> list[Submission]:
    """Remove same-team submissions whose score vectors are identical.

    When two submissions from the same team have exactly the same per-scene
    scores (same values on every route), the later submission (by
    ``submitted_at``, falling back to ``eval_dir`` sort order) is kept.

    Args:
        submissions: Full list from ``NavHardLeaderboard.load_submissions``.

    Returns:
        Filtered list with duplicates removed, original order preserved.
    """
    seen: dict[tuple[str, bytes], int] = {}
    for i, sub in enumerate(submissions):
        # Align all score vectors to a canonical scene order for comparison
        scores_sorted = sub.scores.sort_index()
        key = (sub.team_id, scores_sorted.values.tobytes())
        if key not in seen:
            seen[key] = i
        else:
            prev = submissions[seen[key]]
            # Keep the later submission
            if (sub.submitted_at or datetime.min) > (prev.submitted_at or datetime.min):
                seen[key] = i

    keep = sorted(seen.values())
    return [submissions[i] for i in keep]
