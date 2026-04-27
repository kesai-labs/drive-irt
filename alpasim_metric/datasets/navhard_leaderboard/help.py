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
TEAMS_PATH = _REPO_ROOT / "3rd_party/navhard/teams.json"
INFO_DIR = _REPO_ROOT / "3rd_party/navhard/submission_info"
ATTR_CSV = (
    _REPO_ROOT
    / "3rd_party/navsim_workspace/dataset/navhard_two_stage/synthetic_scenes_attributes.csv"
)
LOGS_DIR = _REPO_ROOT / "3rd_party/navsim_workspace/dataset/navsim_logs/test"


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


class DrivingCommand(enum.IntEnum):
    """Navigation command at a navsim frame.

    Values match the index in the one-hot driving_command array stored
    on each frame. To decode: DrivingCommand(int(cmd.argmax())).
    """

    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2
    UNKNOWN = 3


def _clean_team_name(name: str) -> str:
    """Strip HTML anchors and Markdown links from a team name.

    Team names in teams.json sometimes contain wrapping <a href=...>
    tags or [text](url) markdown links from the upstream leaderboard.
    """
    # Drop <a ...>text</a> wrappers, keeping the inner text.
    name = re.sub(r"<a[^>]*>([^<]*)</a\s*>?", r"\1", name)
    # Drop optional bold-wrapped markdown links: **[text](url)** or [text](url).
    name = re.sub(r"\*?\*?\[([^\]]+)\]\([^)]+\)\*?\*?", r"\1", name)
    return name.strip()


def _extract_team_id(eval_dir: str) -> str:
    """Extract the 5-part UUID team ID from an eval_dir name.

    eval_dir is "{uuid}-{commit_hash}__{run_uuid}". A UUID has 5 dash-
    separated groups (8-4-4-4-12 hex), so the team ID is the first 5
    pieces after splitting on "-".
    """
    parts = eval_dir.split("-")
    return "-".join(parts[:5])


def _extract_submission_id(eval_dir: str, team_id: str) -> str:
    """Return the "{commit_hash}__{run_uuid}" suffix of eval_dir.

    Strips the team_id prefix and the dash that separates it.
    """
    return eval_dir[len(team_id) + 1 :]


def _read_team_names(teams_path: Path = TEAMS_PATH) -> dict[str, str]:
    """Return {team_id: cleaned_name} from teams.json."""
    with open(teams_path) as f:
        raw: dict[str, dict] = json.load(f)
    return {tid: _clean_team_name(info["name"]) for tid, info in raw.items()}


def _read_submission_info(info_dir: Path = INFO_DIR) -> dict[str, dict]:
    """Read all per-team submission_info JSONs into one dict.

    info_dir contains one {team_id}.json per team, each holding a list
    of that team's submissions. We flatten everything into a single
    {submission_id: metadata} map; metadata fields are repo,
    submitted_at, selected, comment, public_score, private_score.
    """
    result: dict[str, dict] = {}
    for info_file in info_dir.glob("*.json"):
        with open(info_file) as f:
            data = json.load(f)
        for sub in data.get("submissions", []):
            # submission_id is unique across teams, so collisions are not
            # expected. Last write wins if they ever happen.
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
    """Read per-scene scores from an evaluation directory.

    Returns a Series indexed by scene_id with float scores. Raises
    FileNotFoundError if the eval dir has no *_per_scene.csv.
    """
    csvs = list(eval_dir.glob("*_per_scene.csv"))
    if not csvs:
        raise FileNotFoundError(f"No *_per_scene.csv in {eval_dir}")
    # Each eval dir is expected to hold exactly one *_per_scene.csv.
    # If multiple ever appear we just use the first match.
    df = pd.read_csv(csvs[0], usecols=["scene_id", "score"])
    return df.set_index("scene_id")["score"]


def load_submissions(
    evals_dir: Path,
    teams_path: Path = TEAMS_PATH,
    info_dir: Path = INFO_DIR,
    dedup: bool = False,
) -> list[Submission]:
    """Load all evaluated submissions, joining teams, metadata, and scores.

    Returns one Submission per eval_dir that contains a *_per_scene.csv,
    sorted by eval_dir name. Submissions with no matching metadata in
    info_dir are still returned, with empty/None metadata fields. If
    dedup is True, drops same-team submissions with identical per-scene
    score vectors.
    """
    # Pre-load team names and submission metadata so the per-eval-dir
    # loop can do dict lookups instead of re-reading JSON each time.
    team_names = _read_team_names(teams_path)
    sub_info = _read_submission_info(info_dir)

    submissions: list[Submission] = []
    for sub_dir in sorted(evals_dir.iterdir()):
        # Skip stray files and any eval dir that has no per-scene CSV
        # (incomplete run, partial download, etc.).
        if not sub_dir.is_dir():
            continue
        csvs = list(sub_dir.glob("*_per_scene.csv"))
        if not csvs:
            continue

        # Parse the directory name into team_id + submission_id parts
        # so we can look up the team name and metadata separately.
        eval_dir = sub_dir.name
        team_id = _extract_team_id(eval_dir)
        submission_id = _extract_submission_id(eval_dir, team_id)

        # "unknown" / {} fall-through means the eval dir is on disk but
        # the team or submission was never registered in metadata.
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
    """Return ego speed, navigation command, and metadata at t=0.

    token is the scene's previous_original_scene_initial_token from the
    synthetic-scenes attribute table. The returned dict contains:
    token, log_name, frame_idx, timestamp, speed_mps, vx, vy, ax, ay,
    driving_command (one-hot array), driving_command_label
    (DrivingCommand enum).
    """
    # Two-step lookup: scene token -> log name -> frame.
    # Both helpers are LRU-cached so repeated calls stay cheap.
    log_name = _read_scene_to_log(attr_csv)[token]
    frame = _read_log_frames(logs_dir / f"{log_name}.pkl")[token]

    # ego_dynamic_state stores planar velocity and acceleration.
    # Speed is the magnitude of the (vx, vy) vector.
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


@jt.jaxtyped(typechecker=beartype)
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


def _parse_submission_datetime(dt_str: str) -> datetime:
    """Parse the "YYYY-MM-DD HH:MM:SS" format used in submission info."""
    return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")


@lru_cache(maxsize=1)
def _read_scene_to_log(attr_csv: Path) -> dict[str, str]:
    """Build a {scene_token: log_name} map from the attributes CSV.

    Cached because every call to read_ego_state hits this lookup, but
    the CSV itself is small and never changes within a process.
    """
    # Drop duplicate tokens so the resulting dict has a deterministic
    # one-to-one mapping (the CSV may list a scene under multiple rows).
    df = pd.read_csv(
        attr_csv, usecols=["log_name", "previous_original_scene_initial_token"]
    ).drop_duplicates("previous_original_scene_initial_token")
    return dict(zip(df["previous_original_scene_initial_token"], df["log_name"]))


@lru_cache(maxsize=64)
def _read_log_frames(log_path: Path) -> dict[str, dict]:
    """Load a navsim log pickle and index its frames by token.

    Cached so repeated lookups against the same log don't re-unpickle
    a multi-MB blob each time. maxsize=64 covers a typical working set
    of recently touched logs.
    """
    frames = pickle.loads(log_path.read_bytes())
    return {f["token"]: f for f in frames}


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
