"""Data classes for NAVSIMv2 submission data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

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
