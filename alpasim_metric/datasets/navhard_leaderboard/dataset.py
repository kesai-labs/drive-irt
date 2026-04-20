"""NavHard leaderboard dataset."""

from __future__ import annotations

import json
import logging
import re
from math import hypot
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpasim_metric.datasets.abstract_dataset import Dataset
from alpasim_metric.datasets.navhard_leaderboard.help import (
    DrivingCommand,
    Submission,
    _dedup_submissions,
    _parse_submission_datetime,
    _read_log_frames,
    _read_scene_to_log,
)

log = logging.getLogger(__name__)

EVALS_DIR = Path("outputs/navhard_evaluations")
TEAMS_PATH = Path("data/navhard/teams.json")
INFO_DIR = Path("data/navhard/submission_info")
ATTR_CSV = Path(
    "3rd_party/navsim_workspace/dataset/navhard_two_stage/synthetic_scenes_attributes.csv"
)
LOGS_DIR = Path("3rd_party/navsim_workspace/dataset/navsim_logs/test")


class NavHardLeaderboard(Dataset):
    """NavHard leaderboard evaluations on disk.

    Paths are hardcoded in :mod:`.paths`. Each sub-directory under
    :data:`.paths.EVALS_DIR` corresponds to one submission and contains a
    ``*_per_scene.csv`` file with per-scene Alpasim scores.

    Args:
        deduplicate_submissions: Collapse same-team submissions with identical
            per-scene score vectors, keeping the later one.
        exclude_submission: List of ``eval_dir`` names to drop.
        team_names_conversion: ``{old_name: new_name}`` overrides applied to
            ``team_name`` after loading.
    """

    def __init__(
        self,
        deduplicate_submissions: bool = False,
        exclude_submission: list[str] | None = None,
        team_names_conversion: dict[str, str] | None = None,
    ) -> None:
        self.evals_dir = EVALS_DIR
        self.deduplicate_submissions = deduplicate_submissions
        self.exclude_submission = set(exclude_submission or [])
        self.team_names_conversion = team_names_conversion or {}

    def load(self) -> None:
        """Scan ``evals_dir`` and build the (S, T) response matrix."""
        submissions = self.load_submissions(
            self.evals_dir, dedup=self.deduplicate_submissions
        )
        n_before_exclude = len(submissions)
        submissions = [
            s for s in submissions if s.eval_dir not in self.exclude_submission
        ]
        for s in submissions:
            if s.team_name in self.team_names_conversion:
                s.team_name = self.team_names_conversion[s.team_name]

        scores = {s.eval_dir: s.scores for s in submissions}
        df = pd.DataFrame(scores).T  # (subjects × tasks)
        self.response_matrix = df.to_numpy(dtype=np.float32)
        self.subject_ids = df.index.tolist()
        self.task_ids = df.columns.tolist()
        self.metas_dict = {"submissions": submissions}

        log.info(
            f"Matrix: {len(self.subject_ids)} subjects"
            f" × {len(self.task_ids)} tasks,"
            f" range [{self.response_matrix.min():.3f},"
            f" {self.response_matrix.max():.3f}]"
            f" (dedup={self.deduplicate_submissions},"
            f" excluded={n_before_exclude - len(submissions)})"
        )

    @staticmethod
    def clean_team_name(name: str) -> str:
        """Strip HTML anchors and Markdown links from a team name.

        Args:
            name: Raw team name string from ``teams.json``.

        Returns:
            Plain-text team name.
        """
        name = re.sub(r"<a[^>]*>([^<]*)</a\s*>?", r"\1", name)
        name = re.sub(r"\*?\*?\[([^\]]+)\]\([^)]+\)\*?\*?", r"\1", name)
        return name.strip()

    @staticmethod
    def extract_team_id(eval_dir: str) -> str:
        """Extract the 5-part UUID team ID from an evaluation directory name.

        Args:
            eval_dir: Directory name like ``{uuid}-{hash}__{run}``.

        Returns:
            The team UUID prefix.
        """
        parts = eval_dir.split("-")
        return "-".join(parts[:5])

    @staticmethod
    def extract_submission_id(eval_dir: str, team_id: str) -> str:
        """Extract the submission ID from an evaluation directory name.

        Args:
            eval_dir: Full evaluation directory name.
            team_id: Team UUID prefix (from :meth:`extract_team_id`).

        Returns:
            The ``{commit_hash}__{run_uuid}`` suffix.
        """
        return eval_dir[len(team_id) + 1 :]

    @staticmethod
    def read_team_names(teams_path: Path = TEAMS_PATH) -> dict[str, str]:
        """Read ``teams.json`` and return a mapping of team ID to cleaned name.

        Args:
            teams_path: Path to ``teams.json``.

        Returns:
            ``{team_id: cleaned_name}`` dict.
        """
        with open(teams_path) as f:
            raw: dict[str, dict] = json.load(f)
        return {
            tid: NavHardLeaderboard.clean_team_name(info["name"])
            for tid, info in raw.items()
        }

    @staticmethod
    def read_submission_info(info_dir: Path = INFO_DIR) -> dict[str, dict]:
        """Read all submission-info JSONs and return metadata keyed by submission ID.

        Args:
            info_dir: Directory containing per-team ``{team_id}.json`` files.

        Returns:
            ``{submission_id: metadata_dict}`` where *metadata_dict* has keys
            ``repo``, ``submitted_at``, ``selected``, ``comment``,
            ``public_score``, ``private_score``.
        """
        result: dict[str, dict] = {}
        for info_file in info_dir.glob("*.json"):
            with open(info_file) as f:
                data = json.load(f)
            for sub in data.get("submissions", []):
                result[sub["submission_id"]] = {
                    "repo": sub.get("submission_repo", ""),
                    "submitted_at": _parse_submission_datetime(sub["datetime"]),
                    "selected": sub.get("selected"),
                    "comment": sub.get("submission_comment", ""),
                    "public_score": sub.get("public_score", {}),
                    "private_score": sub.get("private_score", {}),
                }
        return result

    @staticmethod
    def read_scores(eval_dir: Path) -> pd.Series:
        """Read the per-scene CSV from an evaluation directory.

        Args:
            eval_dir: Path to a single evaluation output directory.

        Returns:
            Series with index = scene token, values = float score.

        Raises:
            FileNotFoundError: If no ``*_per_scene.csv`` exists in *eval_dir*.
        """
        csvs = list(eval_dir.glob("*_per_scene.csv"))
        if not csvs:
            raise FileNotFoundError(f"No *_per_scene.csv in {eval_dir}")
        df = pd.read_csv(csvs[0], usecols=["scene_id", "score"])
        return df.set_index("scene_id")["score"]

    @staticmethod
    def load_submissions(
        evals_dir: Path,
        teams_path: Path = TEAMS_PATH,
        info_dir: Path = INFO_DIR,
        dedup: bool = False,
    ) -> list[Submission]:
        """Load all evaluated submissions, joining teams, metadata, and scores.

        Args:
            evals_dir: Root directory with one sub-directory per evaluation run.
            teams_path: Path to ``teams.json``.
            info_dir: Directory with per-team submission-info JSONs.
            dedup: If *True*, remove same-team submissions with identical score
                vectors.

        Returns:
            One :class:`Submission` per evaluation directory that contains a
            ``*_per_scene.csv``, sorted by *eval_dir*.
        """
        team_names = NavHardLeaderboard.read_team_names(teams_path)
        sub_info = NavHardLeaderboard.read_submission_info(info_dir)

        submissions: list[Submission] = []
        for sub_dir in sorted(evals_dir.iterdir()):
            if not sub_dir.is_dir():
                continue
            csvs = list(sub_dir.glob("*_per_scene.csv"))
            if not csvs:
                continue

            eval_dir = sub_dir.name
            team_id = NavHardLeaderboard.extract_team_id(eval_dir)
            submission_id = NavHardLeaderboard.extract_submission_id(eval_dir, team_id)

            team_name = team_names.get(team_id, "unknown")
            meta = sub_info.get(submission_id, {})
            scores = NavHardLeaderboard.read_scores(sub_dir)

            submissions.append(
                Submission(
                    eval_dir=eval_dir,
                    team_id=team_id,
                    team_name=team_name,
                    submission_id=submission_id,
                    repo=meta.get("repo", ""),
                    submitted_at=meta.get("submitted_at"),
                    selected=meta.get("selected"),
                    comment=meta.get("comment", ""),
                    public_score=meta.get("public_score", {}),
                    private_score=meta.get("private_score", {}),
                    scores=scores,
                )
            )

        if dedup:
            submissions = _dedup_submissions(submissions)
        return submissions

    @staticmethod
    def read_ego_state(
        token: str,
        attr_csv: Path = ATTR_CSV,
        logs_dir: Path = LOGS_DIR,
    ) -> dict[str, Any]:
        """Return ego speed, navigation command, and related metadata at t=0.

        Args:
            token: Scene token (``previous_original_scene_initial_token`` from
                the synthetic-scenes attribute table).
            attr_csv: Path to ``synthetic_scenes_attributes.csv``.
            logs_dir: Directory containing the navsim log pickles.

        Returns:
            Dict with keys ``token``, ``log_name``, ``frame_idx``, ``timestamp``,
            ``speed_mps``, ``vx``, ``vy``, ``ax``, ``ay``, ``driving_command``
            (one-hot array), ``driving_command_label`` (:class:`DrivingCommand`
            enum member).
        """
        log_name = _read_scene_to_log(attr_csv)[token]
        frame = _read_log_frames(logs_dir / f"{log_name}.pkl")[token]
        vx, vy, ax, ay = frame["ego_dynamic_state"]
        cmd = frame["driving_command"]
        return {
            "token": token,
            "log_name": log_name,
            "frame_idx": frame["frame_idx"],
            "timestamp": frame["timestamp"],
            "speed_mps": hypot(vx, vy),
            "vx": vx,
            "vy": vy,
            "ax": ax,
            "ay": ay,
            "driving_command": cmd,
            "driving_command_label": DrivingCommand(int(cmd.argmax())),
        }
