"""Hardcoded on-disk paths for the NavHard leaderboard dataset."""

from __future__ import annotations

from pathlib import Path

EVALS_DIR = Path("outputs/navhard_evaluations")
TEAMS_PATH = Path("data/navhard/teams.json")
INFO_DIR = Path("data/navhard/submission_info")
ATTR_CSV = Path(
    "3rd_party/navsim_workspace/dataset/navhard_two_stage/synthetic_scenes_attributes.csv"
)
LOGS_DIR = Path("3rd_party/navsim_workspace/dataset/navsim_logs/test")
