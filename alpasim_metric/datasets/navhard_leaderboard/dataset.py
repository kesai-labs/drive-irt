"""NavHard leaderboard dataset."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from beartype import beartype

from alpasim_metric.datasets.abstract_dataset import Dataset
from alpasim_metric.datasets.navhard_leaderboard.read import read_scores

log = logging.getLogger(__name__)


class NavHardLeaderboard(Dataset):
    """NavHard leaderboard evaluations on disk.

    Each sub-directory under ``evals_dir`` corresponds to one submission and
    contains a ``*_per_scene.csv`` file with per-scene AlpaSim scores.

    Args:
        evals_dir: Root directory containing one sub-directory per
            evaluation run.
    """

    @beartype
    def __init__(self, evals_dir: Path | str) -> None:
        self.evals_dir = Path(evals_dir)

    def load(self) -> None:
        """Scan ``evals_dir`` and build the (S, T) response matrix."""
        scores: dict[str, pd.Series] = {}
        for d in sorted(self.evals_dir.iterdir()):
            if not d.is_dir():
                continue
            try:
                scores[d.name] = read_scores(d)
            except FileNotFoundError:
                log.warning(f"Skipping {d} since no *_per_scene.csv found")
                continue

        df = pd.DataFrame(scores).T  # (subjects × tasks)
        self.response_matrix = df.to_numpy(dtype=np.float32)
        self.subject_ids = df.index.tolist()
        self.task_ids = df.columns.tolist()
        self.metas_dict = {}

        log.info(
            f"Matrix: {len(self.subject_ids)} subjects"
            f" × {len(self.task_ids)} tasks,"
            f" range [{self.response_matrix.min():.3f},"
            f" {self.response_matrix.max():.3f}]"
        )
