"""
alpasim_metric.py — Main class that loads AlpaSim evaluation data and ranks submissions.

Each evaluation directory contains a ``{timestamp}_alpasim.csv`` with columns:
``route_id, score, scene_id, frame_role``.  The ``route_id`` column identifies
individual scenes; ``score`` is the AlpaSim score for that scene.

Output response matrix shape: (n_submissions, n_scenes) float32.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype

from alpasim_metric.common import setup_logging
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

setup_logging()
log = logging.getLogger(__name__)


FrameRole = Literal["both", "current", "previous"]


def _alpasim_scores(csv_path: Path, frame_role: FrameRole = "both") -> pd.Series:
    """Return a Series (index=route_id, values=score) from an alpasim CSV.

    Args:
        csv_path: Path to the alpasim CSV file.
        frame_role: Which frame roles to include. ``"both"`` keeps all rows,
            ``"current"`` or ``"previous"`` filters by the ``frame_role`` column.
    Returns:
        Series with index=route_id and values=score.
    """
    df = pd.read_csv(csv_path, usecols=["route_id", "score", "frame_role"])  # pyright: ignore[reportCallIssue,reportArgumentType]
    if frame_role != "both":
        df = df[df["frame_role"] == frame_role]
    return df.set_index("route_id")["score"]


class AlpasimMetric:
    """Load AlpaSim evaluation scores and rank submissions.

    Each sub-directory under ``evals_dir`` corresponds to one submission and
    contains a ``*_alpasim.csv`` file with per-scene AlpaSim scores.

    Args:
        ranking_algorithm: Strategy used to rank submissions from the
            response matrix.
        evals_dir: Root directory containing one sub-directory per
            evaluation run.
        frame_role: Which frame roles to include when loading scores. See
            ``_alpasim_scores()``.
    """

    @beartype
    def __init__(
        self,
        ranking_algorithm: RankingAlgorithm,
        evals_dir: Path = Path("outputs/navhard_evaluations"),
        frame_role: FrameRole = "both",
    ) -> None:
        self.ranking_algorithm = ranking_algorithm
        self.evals_dir = evals_dir
        self.frame_role = frame_role

        self.response_matrix: jt.Float[npt.NDArray, "S N"] | None = None
        self.submission_ids: list[str] | None = None
        self.scene_tokens: list[str] | None = None

    def load(self) -> None:
        """Read all ``*_alpasim.csv`` files and build the response matrix.

        Populates ``response_matrix``, ``submission_ids``, and
        ``scene_tokens``.
        """
        scores: dict[str, pd.Series] = {}
        for d in sorted(self.evals_dir.iterdir()):
            csvs = list(d.glob("*_alpasim.csv"))
            if csvs:
                scores[d.name] = _alpasim_scores(csvs[0], self.frame_role)

        df = pd.DataFrame(scores).T  # (submissions × scenes)
        self.submission_ids = df.index.tolist()
        self.scene_tokens = df.columns.tolist()
        self.response_matrix = df.to_numpy(dtype=np.float32)

        log.info(
            f"Matrix: {len(self.submission_ids)} submissions"
            f" × {len(self.scene_tokens)} scenes,"
            f" range [{self.response_matrix.min():.3f},"
            f" {self.response_matrix.max():.3f}]"
        )

    def rank(self) -> RankingResult:
        """Run the ranking algorithm on the loaded response matrix.

        Returns:
            Ranking result with submissions ordered best-first.
        """
        if self.response_matrix is None:
            self.load()
        assert self.response_matrix is not None
        assert self.submission_ids is not None
        assert self.scene_tokens is not None

        log.info(f"Ranking with {type(self.ranking_algorithm).__name__}")
        return self.ranking_algorithm.fit(
            self.response_matrix, self.submission_ids, self.scene_tokens
        )
