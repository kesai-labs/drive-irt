"""NavHard leaderboard dataset."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from alpasim_metric.datasets.abstract_dataset import Dataset
from alpasim_metric.datasets.navhard_leaderboard.paths import EVALS_DIR
from alpasim_metric.datasets.navhard_leaderboard.read import load_submissions

log = logging.getLogger(__name__)


class NavHardLeaderboard(Dataset):
    """NavHard leaderboard evaluations on disk.

    Paths are hardcoded in :mod:`.paths`. Each sub-directory under
    :data:`.paths.EVALS_DIR` corresponds to one submission and contains a
    ``*_per_scene.csv`` file with per-scene AlpaSim scores.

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
        submissions = load_submissions(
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
