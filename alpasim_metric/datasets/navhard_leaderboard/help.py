"""Helpers for the NavHard leaderboard dataset.

The dataset is shipped frozen inside the package as two files next to this
module: ``response_matrix.csv`` (subjects x items raw per-scene scores) and
``meta.json`` (per-submission metadata). They are produced offline by
``scripts/bundle_navhard_leaderboard.py`` from the raw evaluation outputs;
nothing here touches ``outputs/`` or ``3rd_party/`` at runtime, so the
package depends only on Python.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd

BUNDLE_DIR = Path(__file__).resolve().parent
RESPONSE_MATRIX_PATH = BUNDLE_DIR / "response_matrix.csv"
META_PATH = BUNDLE_DIR / "meta.json"


@dataclass
class Submission:
    """A single evaluated submission with all available metadata and scores.

    Attributes:
        eval_dir: Full evaluation directory name, formatted as
            "{team_id}-{commit_hash}__{run_uuid}".
        team_id: Team UUID prefix extracted from eval_dir.
        team_name: Human-readable team name from teams.json.
        submission_id: The "{commit_hash}__{run_uuid}" part of eval_dir.
        repo: GitHub repo string, e.g. "Org/repo_name".
        submitted_at: Submission timestamp; None when metadata is missing.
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


def load_bundled_submissions(
    matrix_path: Path = RESPONSE_MATRIX_PATH,
    meta_path: Path = META_PATH,
) -> list[Submission]:
    """Reconstruct the full raw submission list from the bundled files.

    Reads the response matrix and metadata shipped inside the package and
    rebuilds one Submission per row, in the file's order. No filtering is
    applied here; ``NavHardLeaderboard.load`` layers the dataset-level
    filters on top of this raw list.
    """
    matrix = pd.read_csv(matrix_path, index_col="eval_dir")
    with open(meta_path) as f:
        records = json.load(f)

    submissions: list[Submission] = []
    for rec in records:
        # Drop scenes this submission was not evaluated on (NaN columns) so
        # each Submission.scores holds only its real per-scene results, the
        # same shape load_submissions used to return from disk.
        scores = matrix.loc[rec["eval_dir"]].dropna()
        submitted_at = (
            datetime.fromisoformat(rec["submitted_at"])
            if rec["submitted_at"] is not None
            else None
        )
        submissions.append(
            Submission(
                eval_dir=rec["eval_dir"],
                team_id=rec["team_id"],
                team_name=rec["team_name"],
                submission_id=rec["submission_id"],
                repo=rec["repo"],
                submitted_at=submitted_at,
                selected=rec["selected"],
                comment=rec["comment"],
                public_score=rec["public_score"],
                private_score=rec["private_score"],
                scores=scores,
            )
        )
    return submissions


def max_entropy_threshold_sweep(
    response_matrix: jt.Float[npt.NDArray, "S N"],
    n_candidates: int = 101,
) -> tuple[jt.Float[npt.NDArray, " K"], jt.Float[npt.NDArray, " K"]]:
    """Entropy curve for a grid of candidate thresholds.

    For each candidate tau, binarize the response matrix as
    score >= tau and compute the mean per-item Bernoulli entropy:

        mean_n H(p_n) = mean_n [-p_n log p_n - (1-p_n) log(1-p_n)]

    where p_n is the fraction of subjects passing item n. Items where
    everyone passes or everyone fails contribute zero entropy.
    Candidates are equally spaced over the [min, max] range of the
    response matrix.

    Returns (taus, entropies): the candidate thresholds and their
    matching mean per-item Bernoulli entropy.
    """
    # Build the candidate grid spanning the full score range.
    lo = float(response_matrix.min())
    hi = float(response_matrix.max())
    taus = np.linspace(lo, hi, n_candidates, dtype=np.float32)

    entropies = np.empty(n_candidates, dtype=np.float32)
    for i, tau in enumerate(taus):
        # p_n = pass rate for item n at threshold tau.
        p = (response_matrix >= tau).mean(axis=0)
        # Suppress the log(0) warning for items with p in {0, 1}; the
        # resulting NaNs are zeroed out below since 0 log 0 := 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        entropies[i] = float(np.nan_to_num(h, nan=0.0).mean())
    return taus, entropies


def max_entropy_threshold(
    response_matrix: jt.Float[npt.NDArray, "S N"],
    n_candidates: int = 101,
) -> float:
    """Pick the threshold that maximizes mean per-item Bernoulli entropy.

    Wraps max_entropy_threshold_sweep and returns the argmax tau. This
    is the threshold that produces the most "informative" pass/fail
    split: items are most evenly divided between subjects who pass and
    subjects who fail.
    """
    taus, entropies = max_entropy_threshold_sweep(response_matrix, n_candidates)
    return float(taus[int(np.argmax(entropies))])


def _dedup_submissions(submissions: list[Submission]) -> list[Submission]:
    """Drop same-team submissions with identical per-scene score vectors.

    When two submissions from the same team have exactly the same
    scores on every scene, only one is kept: the one with the later
    submitted_at, falling back to eval_dir sort order when no
    timestamp is available.

    Original input order is preserved among the kept entries.
    """
    # Map (team_id, scores_bytes) to the index of the chosen survivor
    # so we can do constant-time duplicate detection.
    seen: dict[tuple[str, bytes], int] = {}
    for i, sub in enumerate(submissions):
        # Sort by index first so two Series with the same values but
        # different scene orderings still hash to the same key.
        scores_sorted = sub.scores.sort_index()
        key = (sub.team_id, scores_sorted.values.tobytes())
        if key not in seen:
            seen[key] = i
        else:
            # Tie-break: prefer the later submission. datetime.min is
            # used as the sentinel for missing timestamps so they lose
            # against any real timestamp but still compare consistently.
            prev = submissions[seen[key]]
            if (sub.submitted_at or datetime.min) > (prev.submitted_at or datetime.min):
                seen[key] = i

    # sorted() restores the original list ordering of the kept indices.
    keep = sorted(seen.values())
    return [submissions[i] for i in keep]
