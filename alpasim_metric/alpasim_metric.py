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

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd

from alpasim_metric.common import setup_logging
from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import (
    RankingAlgorithm,
    RankingResult,
)

setup_logging()
log = logging.getLogger(__name__)


def _alpasim_scores(csv_path: Path) -> pd.Series:
    """Return a Series (index=route_id, values=score) from an alpasim CSV."""
    df = pd.read_csv(csv_path, usecols=["route_id", "score"])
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
    """

    def __init__(
        self,
        ranking_algorithm: RankingAlgorithm,
        evals_dir: Path = Path("outputs/navhard_evaluations"),
    ) -> None:
        self.ranking_algorithm = ranking_algorithm
        self.evals_dir = evals_dir

        self.response_matrix: jt.Float[npt.NDArray, "S N"] | None = None
        self.submission_ids: list[str] | None = None
        self.scene_tokens: list[str] | None = None

    def load(self) -> None:
        """Read all ``*_alpasim.csv`` files and build the response matrix.

        Populates ``response_matrix``, ``submission_ids``, and
        ``scene_tokens``.
        """
        log.info(f"Scanning {self.evals_dir}")

        run_dirs = [
            d for d in sorted(self.evals_dir.iterdir()) if list(d.glob("*_alpasim.csv"))
        ]
        log.info(f"Found {len(run_dirs)} evaluation directories with alpasim results")

        # Read first CSV to establish the canonical route_id order
        first_csv = list(run_dirs[0].glob("*_alpasim.csv"))[0]
        log.info(f"Reading route index from {first_csv.name}")
        self.scene_tokens = _alpasim_scores(first_csv).index.tolist()
        log.info(f"Scenes: {len(self.scene_tokens)} route_ids")

        submission_ids: list[str] = []
        rows: list[jt.Float[npt.NDArray, " N"]] = []

        for run_dir in run_dirs:
            csv_path = list(run_dir.glob("*_alpasim.csv"))[0]
            log.info(f"Reading {run_dir.name}/{csv_path.name}")

            series = _alpasim_scores(csv_path)
            row = np.array([series[t] for t in self.scene_tokens], dtype=np.float32)

            submission_ids.append(run_dir.name)
            rows.append(row)

        self.submission_ids = submission_ids
        self.response_matrix = np.stack(rows)
        log.info(
            f"Matrix built: {self.response_matrix.shape[0]} submissions"
            f" × {self.response_matrix.shape[1]} scenes"
        )
        log.info(
            f"Score range: [{self.response_matrix.min():.3f},"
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
