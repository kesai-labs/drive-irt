"""Private helpers for the NavHard leaderboard dataset."""

from __future__ import annotations

import enum
import json
import pickle
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from math import hypot
from pathlib import Path
from typing import Any

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import pandas as pd
from beartype import beartype

_REPO_ROOT = Path(__file__).resolve().parents[3]

EVALS_DIR = _REPO_ROOT / "outputs/navhard_evaluations"
TEAMS_PATH = _REPO_ROOT / "data/navhard/teams.json"
INFO_DIR = _REPO_ROOT / "data/navhard/submission_info"
ATTR_CSV = (
    _REPO_ROOT
    / "3rd_party/navsim_workspace/dataset/navhard_two_stage/synthetic_scenes_attributes.csv"
)
LOGS_DIR = _REPO_ROOT / "3rd_party/navsim_workspace/dataset/navsim_logs/test"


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


class DrivingCommand(enum.IntEnum):
    """Navigation command at a navsim frame.

    Values correspond to the index in the one-hot ``driving_command``
    array stored on each frame — use ``DrivingCommand(int(cmd.argmax()))``
    to decode.
    """

    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2
    UNKNOWN = 3


def _clean_team_name(name: str) -> str:
    """Strip HTML anchors and Markdown links from a team name.

    Args:
        name: Raw team name string from ``teams.json``.

    Returns:
        Plain-text team name.
    """
    name = re.sub(r"<a[^>]*>([^<]*)</a\s*>?", r"\1", name)
    name = re.sub(r"\*?\*?\[([^\]]+)\]\([^)]+\)\*?\*?", r"\1", name)
    return name.strip()


def _extract_team_id(eval_dir: str) -> str:
    """Extract the 5-part UUID team ID from an evaluation directory name.

    Args:
        eval_dir: Directory name like ``{uuid}-{hash}__{run}``.

    Returns:
        The team UUID prefix.
    """
    parts = eval_dir.split("-")
    return "-".join(parts[:5])


def _extract_submission_id(eval_dir: str, team_id: str) -> str:
    """Extract the submission ID from an evaluation directory name.

    Args:
        eval_dir: Full evaluation directory name.
        team_id: Team UUID prefix (from :func:`_extract_team_id`).

    Returns:
        The ``{commit_hash}__{run_uuid}`` suffix.
    """
    return eval_dir[len(team_id) + 1 :]


def _read_team_names(teams_path: Path = TEAMS_PATH) -> dict[str, str]:
    """Read ``teams.json`` and return a mapping of team ID to cleaned name.

    Args:
        teams_path: Path to ``teams.json``.

    Returns:
        ``{team_id: cleaned_name}`` dict.
    """
    with open(teams_path) as f:
        raw: dict[str, dict] = json.load(f)
    return {tid: _clean_team_name(info["name"]) for tid, info in raw.items()}


def _read_submission_info(info_dir: Path = INFO_DIR) -> dict[str, dict]:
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


def _read_scores(eval_dir: Path) -> pd.Series:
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
    team_names = _read_team_names(teams_path)
    sub_info = _read_submission_info(info_dir)

    submissions: list[Submission] = []
    for sub_dir in sorted(evals_dir.iterdir()):
        if not sub_dir.is_dir():
            continue
        csvs = list(sub_dir.glob("*_per_scene.csv"))
        if not csvs:
            continue

        eval_dir = sub_dir.name
        team_id = _extract_team_id(eval_dir)
        submission_id = _extract_submission_id(eval_dir, team_id)

        team_name = team_names.get(team_id, "unknown")
        meta = sub_info.get(submission_id, {})
        scores = _read_scores(sub_dir)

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


@jt.jaxtyped(typechecker=beartype)
def max_entropy_threshold_sweep(
    response_matrix: jt.Float[npt.NDArray, "S N"],
    n_candidates: int = 101,
) -> tuple[jt.Float[npt.NDArray, " K"], jt.Float[npt.NDArray, " K"]]:
    """Entropy curve for a grid of candidate thresholds.

    For each candidate tau, binarize the response matrix as ``score >= tau``
    and compute the mean per-item Bernoulli entropy
    ``mean_n H(p_n) = mean_n [-p_n log p_n - (1-p_n) log(1-p_n)]``, where
    ``p_n`` is the fraction of subjects passing item ``n``. Items where
    everyone passes or everyone fails contribute zero. Candidates span
    ``[min, max]`` of the response matrix at equally spaced points.

    Args:
        response_matrix: (S, N) continuous per-subject per-item scores.
        n_candidates: Number of threshold candidates along the range.

    Returns:
        ``(taus, entropies)``: candidate thresholds and their mean per-item
        Bernoulli entropy.
    """
    lo = float(response_matrix.min())
    hi = float(response_matrix.max())
    taus = np.linspace(lo, hi, n_candidates, dtype=np.float32)
    entropies = np.empty(n_candidates, dtype=np.float32)
    for i, tau in enumerate(taus):
        p = (response_matrix >= tau).mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        entropies[i] = float(np.nan_to_num(h, nan=0.0).mean())
    return taus, entropies


@jt.jaxtyped(typechecker=beartype)
def max_entropy_threshold(
    response_matrix: jt.Float[npt.NDArray, "S N"],
    n_candidates: int = 101,
) -> float:
    """Threshold that maximizes mean per-item Bernoulli entropy.

    Args:
        response_matrix: (S, N) continuous per-subject per-item scores.
        n_candidates: Number of threshold candidates along the range.

    Returns:
        The candidate threshold with the largest mean per-item entropy.
    """
    taus, entropies = max_entropy_threshold_sweep(response_matrix, n_candidates)
    return float(taus[int(np.argmax(entropies))])


def _parse_submission_datetime(dt_str: str) -> datetime:
    """Parse the ``"YYYY-MM-DD HH:MM:SS"`` format used in submission info."""
    return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")


@lru_cache(maxsize=1)
def _read_scene_to_log(attr_csv: Path) -> dict[str, str]:
    """Build a ``scene_token -> log_name`` map from the attributes CSV."""
    df = pd.read_csv(
        attr_csv, usecols=["log_name", "previous_original_scene_initial_token"]
    ).drop_duplicates("previous_original_scene_initial_token")
    return dict(zip(df["previous_original_scene_initial_token"], df["log_name"]))


@lru_cache(maxsize=64)
def _read_log_frames(log_path: Path) -> dict[str, dict]:
    """Load a navsim log pickle and index frames by ``token``."""
    frames = pickle.loads(log_path.read_bytes())
    return {f["token"]: f for f in frames}


def _dedup_submissions(submissions: list[Submission]) -> list[Submission]:
    """Remove same-team submissions whose score vectors are identical.

    When two submissions from the same team have exactly the same per-scene
    scores (same values on every route), the later submission (by
    ``submitted_at``, falling back to ``eval_dir`` sort order) is kept.

    Args:
        submissions: Full list from :func:`load_submissions`.

    Returns:
        Filtered list with duplicates removed, original order preserved.
    """
    seen: dict[tuple[str, bytes], int] = {}
    for i, sub in enumerate(submissions):
        # Align all score vectors to a canonical scene order for comparison
        scores_sorted = sub.scores.sort_index()
        key = (sub.team_id, scores_sorted.values.tobytes())
        if key not in seen:
            seen[key] = i
        else:
            prev = submissions[seen[key]]
            # Keep the later submission
            if (sub.submitted_at or datetime.min) > (prev.submitted_at or datetime.min):
                seen[key] = i

    keep = sorted(seen.values())
    return [submissions[i] for i in keep]
