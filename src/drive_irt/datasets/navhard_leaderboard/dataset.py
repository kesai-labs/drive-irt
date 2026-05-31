from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd

from drive_irt.common.help import binarize_response_matrix
from drive_irt.datasets.abstract_dataset import Dataset
from drive_irt.datasets.navhard_leaderboard.help import (
    META_PATH,
    RESPONSE_MATRIX_PATH,
    Submission,
    _dedup_submissions,
    load_bundled_submissions,
)

log = logging.getLogger(__name__)


class NavHardLeaderboard(Dataset):
    def __init__(
        self,
        deduplicate_submissions: bool = False,
        exclude_submission: list[str] | None = None,
        exclude_no_timestamp: bool = False,
        team_names_conversion: dict[str, str] | None = None,
        exclude_team: list[str] | None = None,
        include_teams: list[str] | None = None,
        n_first_by_time: int | None = None,
        number_submissions: bool = True,
        best_per_team: bool = False,
        threshold: float | None = None,
        automatic_threshold: bool = False,
        data_dir: str | Path | None = None,
    ) -> None:
        """NavHard leaderboard evaluations.

        Args:
            deduplicate_submissions: Collapse same-team submissions with identical scores (keep later).
            exclude_submission: List of eval_dir names to drop.
            exclude_no_timestamp: Drop submissions whose submitted_at is missing.
            team_names_conversion: {old_name: new_name} overrides applied to team_name.
            exclude_team: Canonical (post-conversion) team names to drop.
            include_teams: Whitelist of canonical team names to keep (applied before exclude_team).
            n_first_by_time: Keep only the first N submissions in submitted_at order.
            number_submissions: Append a per-team temporal index to team_name (e.g. "Davar-1").
            best_per_team: Keep only each team's highest-mean-score submission.
            threshold: If set, binarize as score >= threshold (mutually exclusive with automatic_threshold). Default None, recommend value 0.7.
            automatic_threshold: Pick the threshold maximizing mean per-item Bernoulli entropy.
            data_dir: Directory holding response_matrix.csv + meta.json to read instead
                of the package-bundled frozen snapshot. None uses the bundled files.
        """
        if threshold is not None and automatic_threshold:
            raise ValueError(
                "`threshold` and `automatic_threshold` are mutually exclusive"
            )
        self.deduplicate_submissions = deduplicate_submissions
        self.exclude_submission = set(exclude_submission or [])
        self.exclude_no_timestamp = exclude_no_timestamp
        self.team_names_conversion = team_names_conversion or {}
        self.exclude_team = set(exclude_team or [])
        self.include_teams = set(include_teams or [])
        self.n_first_by_time = n_first_by_time
        self.number_submissions = number_submissions
        self.best_per_team = best_per_team
        self.threshold = threshold
        self.automatic_threshold = automatic_threshold
        if data_dir is not None:
            data_dir = Path(data_dir)
            self._matrix_path = data_dir / "response_matrix.csv"
            self._meta_path = data_dir / "meta.json"
        else:
            self._matrix_path = RESPONSE_MATRIX_PATH
            self._meta_path = META_PATH
        self._response_matrix: npt.NDArray | None = None
        self._subject_ids: list[str] | None = None
        self._item_ids: list[str] | None = None
        self._metas_dict: dict[str, Any] | None = None

    def load(self) -> None:
        """Read the bundled leaderboard and build the (S, T) response matrix."""
        # Full raw submission list reconstructed from the files shipped in
        # the package; every filter below is applied on top of it.
        submissions = load_bundled_submissions(self._matrix_path, self._meta_path)
        if self.deduplicate_submissions:
            submissions = _dedup_submissions(submissions)
        n_before_exclude = len(submissions)

        # Drop user-specified eval_dirs.
        submissions = [
            s for s in submissions if s.eval_dir not in self.exclude_submission
        ]
        # Drop orphans: eval dir on disk but no matching submission_info entry,
        # so submitted_at is missing.
        if self.exclude_no_timestamp:
            submissions = [s for s in submissions if s.submitted_at is not None]
        # Apply user team-name overrides.
        for s in submissions:
            if s.team_name in self.team_names_conversion:
                s.team_name = self.team_names_conversion[s.team_name]

        # Keep only whitelisted teams by canonical (post-conversion) name.
        if self.include_teams:
            submissions = [s for s in submissions if s.team_name in self.include_teams]

        # Drop whole teams by canonical (post-conversion) name. Used to
        # snapshot the leaderboard as it was before specific teams joined.
        if self.exclude_team:
            submissions = [
                s for s in submissions if s.team_name not in self.exclude_team
            ]

        # Keep the first N submissions in chronological order.
        # Submissions without timestamps are allowed unless explicitly
        # excluded, so sort them after timestamped submissions.
        if self.n_first_by_time is not None:
            submissions = sorted(
                submissions,
                key=lambda s: (s.submitted_at is None, s.submitted_at),
            )[: self.n_first_by_time]

        # Per team, keep only the submission with the highest mean per-scene score.
        if self.best_per_team:
            best: dict[str, Submission] = {}
            for s in submissions:
                if (
                    s.team_name not in best
                    or s.scores.mean() > best[s.team_name].scores.mean()
                ):
                    best[s.team_name] = s
            submissions = list(best.values())

        # Append a per-team temporal index. The sort key puts no-timestamp
        # submissions last (True > False), then orders by submitted_at.
        if self.number_submissions:
            team_counter: dict[str, int] = {}
            for s in sorted(
                submissions, key=lambda s: (s.submitted_at is None, s.submitted_at)
            ):
                team_counter[s.team_name] = team_counter.get(s.team_name, 0) + 1
                s.team_name = f"{s.team_name}-{team_counter[s.team_name]}"

        # Stack per-scene Series into a (subjects x items) matrix.
        # Rows = eval_dirs (subjects), columns = scene tokens (items).
        # pd.DataFrame aligns columns by index, so missing scenes become NaN.
        scores = {s.eval_dir: s.scores for s in submissions}
        df = pd.DataFrame(scores).T  # (subjects × items)
        self._response_matrix = df.to_numpy(dtype=np.float32)
        # Cast to str so the contract (list[str]) holds even when pandas
        # infers a numeric dtype for the scene_id column.
        self._subject_ids = [str(x) for x in df.index]
        self._item_ids = [str(x) for x in df.columns]

        # Optionally binarize. An explicit threshold is passed through; the
        # automatic path lets binarize_response_matrix auto-select the cut that
        # maximizes the mean per-item Bernoulli entropy (the most informative
        # pass/fail split). Missing cells stay NaN through binarization. The
        # auto-selected cut is not surfaced, so chosen_threshold is None for it.
        chosen_threshold: float | None = (
            float(self.threshold) if self.threshold is not None else None
        )
        if self.threshold is not None or self.automatic_threshold:
            self._response_matrix = binarize_response_matrix(
                self._response_matrix, threshold=chosen_threshold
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
    def response_matrix(self) -> jt.Float[npt.NDArray, "S N"]:
        if self._response_matrix is None:
            raise ValueError("Call load() before accessing.")
        return self._response_matrix

    @property
    def subject_ids(self) -> list[str]:
        if self._subject_ids is None:
            raise ValueError("Call load() before accessing.")
        return self._subject_ids

    @property
    def item_ids(self) -> list[str]:
        if self._item_ids is None:
            raise ValueError("Call load() before accessing.")
        return self._item_ids

    @property
    def metas_dict(self) -> dict[str, Any]:
        """Side-channel metadata produced by load().

        Keys:
            submissions (list[Submission]): One per response_matrix row, in subject_ids order.
            chosen_threshold (float | None): Explicit manual threshold when given; None
                otherwise, including the automatic (max-entropy) path, where the matrix is
                binarized but the auto-selected cut is not surfaced.
        """
        if self._metas_dict is None:
            raise ValueError("Call load() before accessing.")
        return self._metas_dict
