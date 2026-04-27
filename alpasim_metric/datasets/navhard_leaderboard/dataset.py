"""NavHard leaderboard dataset."""

from __future__ import annotations

import logging
from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype

from alpasim_metric.datasets.abstract_dataset import Dataset
from alpasim_metric.datasets.navhard_leaderboard.help import (
    EVALS_DIR,
    Submission,
    load_submissions,
    max_entropy_threshold,
)

log = logging.getLogger(__name__)


class NavHardLeaderboard(Dataset):
    @beartype
    def __init__(
        self,
        deduplicate_submissions: bool = False,
        exclude_submission: list[str] | None = None,
        exclude_no_timestamp: bool = False,
        team_names_conversion: dict[str, str] | None = None,
        n_first_by_time: int | None = None,
        number_submissions: bool = True,
        best_per_team: bool = False,
        threshold: float | None = None,
        automatic_threshold: bool = False,
    ) -> None:
        """NavHard leaderboard evaluations on disk.

        Paths are hardcoded in :mod:`.help`. Each sub-directory under
        :data:`.help.EVALS_DIR` corresponds to one submission and contains a
        ``*_per_scene.csv`` file with per-scene Alpasim scores.

        Args:
            deduplicate_submissions: Collapse same-team submissions with identical
                per-scene score vectors, keeping the later one.
            exclude_submission: List of ``eval_dir`` names to drop.
            exclude_no_timestamp: Drop submissions whose ``submitted_at`` is
                ``None`` (orphaned eval dirs with no metadata entry). Required
                for any study that relies on a well-defined temporal order.
            team_names_conversion: ``{old_name: new_name}`` overrides applied to
                ``team_name`` after loading.
            n_first_by_time: Keep only the first ``n_first_by_time`` submissions
                in ``submitted_at`` order (applied after dedup / exclusion).
                ``None`` keeps all.
            number_submissions: If True, append a per-team temporal index to
                each ``team_name`` (e.g. ``"Davar-1"``, ``"Davar-2"``), ordered
                by ``submitted_at`` (submissions without a timestamp sort last).
                Applied after ``team_names_conversion`` and ``n_first_by_time``.
            best_per_team: If True, keep only the single best submission per
                team (highest mean score across scenes). Applied after
                ``n_first_by_time`` and before ``number_submissions``.
            threshold: If not None, binarize the response matrix as
                ``score >= threshold``. Mutually exclusive with
                ``automatic_threshold``.
            automatic_threshold: If True, pick the threshold that maximizes
                the mean per-task Bernoulli entropy of the binarized matrix
                and apply it. Ignored when ``threshold`` is not None.
        """
        if threshold is not None and automatic_threshold:
            raise ValueError(
                "`threshold` and `automatic_threshold` are mutually exclusive"
            )
        self.evals_dir = EVALS_DIR
        self.deduplicate_submissions = deduplicate_submissions
        self.exclude_submission = set(exclude_submission or [])
        self.exclude_no_timestamp = exclude_no_timestamp
        self.team_names_conversion = team_names_conversion or {}
        self.n_first_by_time = n_first_by_time
        self.number_submissions = number_submissions
        self.best_per_team = best_per_team
        self.threshold = threshold
        self.automatic_threshold = automatic_threshold
        self._response_matrix: npt.NDArray | None = None
        self._subject_ids: list[str] | list[int] | None = None
        self._item_ids: list[str] | list[int] | None = None
        self._metas_dict: dict[str, Any] | None = None

    @beartype
    def load(self) -> None:
        """Scan ``evals_dir`` and build the (S, T) response matrix."""
        submissions = load_submissions(
            self.evals_dir, dedup=self.deduplicate_submissions
        )
        n_before_exclude = len(submissions)
        submissions = [
            s for s in submissions if s.eval_dir not in self.exclude_submission
        ]
        if self.exclude_no_timestamp:
            submissions = [s for s in submissions if s.submitted_at is not None]
        for s in submissions:
            if s.team_name in self.team_names_conversion:
                s.team_name = self.team_names_conversion[s.team_name]

        if self.n_first_by_time is not None:
            submissions = sorted(submissions, key=lambda s: s.submitted_at)[
                : self.n_first_by_time
            ]

        if self.best_per_team:
            best: dict[str, Submission] = {}
            for s in submissions:
                if (
                    s.team_name not in best
                    or s.scores.mean() > best[s.team_name].scores.mean()
                ):
                    best[s.team_name] = s
            submissions = list(best.values())

        if self.number_submissions:
            team_counter: dict[str, int] = {}
            for s in sorted(
                submissions, key=lambda s: (s.submitted_at is None, s.submitted_at)
            ):
                team_counter[s.team_name] = team_counter.get(s.team_name, 0) + 1
                s.team_name = f"{s.team_name}-{team_counter[s.team_name]}"

        scores = {s.eval_dir: s.scores for s in submissions}
        df = pd.DataFrame(scores).T  # (subjects × items)
        self._response_matrix = df.to_numpy(dtype=np.float32)
        self._subject_ids = df.index.tolist()
        self._item_ids = df.columns.tolist()

        chosen_threshold: float | None = None
        if self.threshold is not None:
            chosen_threshold = float(self.threshold)
        elif self.automatic_threshold:
            chosen_threshold = max_entropy_threshold(self._response_matrix)
        if chosen_threshold is not None:
            self._response_matrix = (self._response_matrix >= chosen_threshold).astype(
                np.float32
            )

        self._metas_dict = {
            "submissions": submissions,
            "chosen_threshold": chosen_threshold,
        }

        log.info(
            f"Matrix: {len(self._subject_ids)} subjects"
            f" × {len(self._item_ids)} items,"
            f" range [{self._response_matrix.min():.3f},"
            f" {self._response_matrix.max():.3f}]"
            f" (dedup={self.deduplicate_submissions},"
            f" excluded={n_before_exclude - len(submissions)},"
            f" exclude_no_timestamp={self.exclude_no_timestamp},"
            f" n_first_by_time={self.n_first_by_time},"
            f" number_submissions={self.number_submissions},"
            f" chosen_threshold={chosen_threshold})"
        )

    @property
    @jt.jaxtyped(typechecker=beartype)
    def response_matrix(self) -> jt.Float[npt.NDArray, "S N"]:
        if self._response_matrix is None:
            self.load()
        assert self._response_matrix is not None
        return self._response_matrix

    @property
    @beartype
    def subject_ids(self) -> list[str] | list[int]:
        if self._subject_ids is None:
            self.load()
        assert self._subject_ids is not None
        return self._subject_ids

    @property
    @beartype
    def item_ids(self) -> list[str] | list[int]:
        if self._item_ids is None:
            self.load()
        assert self._item_ids is not None
        return self._item_ids

    @property
    @beartype
    def metas_dict(self) -> dict[str, Any]:
        if self._metas_dict is None:
            self.load()
        assert self._metas_dict is not None
        return self._metas_dict
