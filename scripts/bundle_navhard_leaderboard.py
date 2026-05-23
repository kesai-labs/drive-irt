"""Freeze the NavHard leaderboard into files shipped inside the package.

This is a private, one-shot tool. It scans the raw evaluation outputs and
the upstream metadata (which live outside the public package, under
``outputs/`` and ``3rd_party/``) and writes two self-contained files into
the package:

    response_matrix.csv  (subjects x items) raw per-scene scores, one row
                         per submission (eval_dir), one column per scene
                         token. Missing scenes are left blank (NaN).
    meta.json            One record per submission, in the same order as
                         the rows of response_matrix.csv, carrying every
                         field the dataset loader needs to apply its
                         filters (team name, timestamp, sub-metric dicts).

The public ``NavHardLeaderboard`` dataset reads only these two files, so
the package never touches ``outputs/`` or ``3rd_party/`` at runtime. Run
this whenever the underlying evaluations change, then keep the script in
the private workspace alongside the raw data.

Usage (defaults assume the script sits in ``<repo>/scripts/``):

    python scripts/bundle_navhard_leaderboard.py
    python scripts/bundle_navhard_leaderboard.py \
        --evals-dir /path/to/navhard_evaluations \
        --teams /path/to/teams.json \
        --info-dir /path/to/submission_info \
        --out-dir /path/to/navhard_leaderboard
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EVALS_DIR = _REPO_ROOT / "outputs/navhard_evaluations"
DEFAULT_TEAMS_PATH = _REPO_ROOT / "3rd_party/navhard_metas/teams.json"
DEFAULT_INFO_DIR = _REPO_ROOT / "3rd_party/navhard_metas/submission_info"
DEFAULT_OUT_DIR = _REPO_ROOT / "alpasim_metric/datasets/navhard_leaderboard"


@dataclass
class SubmissionMeta:
    """Per-submission metadata, everything except the per-scene scores.

    The scores live in response_matrix.csv keyed by eval_dir, so they are
    not duplicated here. Field meanings match the upstream leaderboard
    export.
    """

    eval_dir: str
    team_id: str
    team_name: str
    submission_id: str
    repo: str
    submitted_at: str | None  # ISO-8601, or None when no timestamp exists
    selected: bool | None
    comment: str
    public_score: dict[str, float]
    private_score: dict[str, float]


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
    """Return the "{commit_hash}__{run_uuid}" suffix of eval_dir."""
    return eval_dir[len(team_id) + 1 :]


def _read_team_names(teams_path: Path) -> dict[str, str]:
    """Return {team_id: cleaned_name} from teams.json."""
    with open(teams_path) as f:
        raw: dict[str, dict] = json.load(f)
    return {tid: _clean_team_name(info["name"]) for tid, info in raw.items()}


def _read_submission_info(info_dir: Path) -> dict[str, dict]:
    """Read all per-team submission_info JSONs into one dict.

    info_dir contains one {team_id}.json per team, each holding a list of
    that team's submissions. We flatten everything into a single
    {submission_id: metadata} map.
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
    """Read per-scene scores from an evaluation directory.

    Returns a Series indexed by scene_id with float scores. Raises
    FileNotFoundError if the eval dir has no *_per_scene.csv.
    """
    csvs = list(eval_dir.glob("*_per_scene.csv"))
    if not csvs:
        raise FileNotFoundError(f"No *_per_scene.csv in {eval_dir}")
    df = pd.read_csv(csvs[0], usecols=["scene_id", "score"])
    return df.set_index("scene_id")["score"]


def _parse_submission_datetime(dt_str: str) -> datetime:
    """Parse the "YYYY-MM-DD HH:MM:SS" format used in submission info."""
    return datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")


def collect(
    evals_dir: Path, teams_path: Path, info_dir: Path
) -> tuple[dict[str, pd.Series], list[SubmissionMeta]]:
    """Scan disk and return (scores_by_eval_dir, metadata_records).

    Includes every eval dir with a *_per_scene.csv, sorted by eval_dir
    name. No filtering is applied: the bundle is the full raw leaderboard,
    and all dataset-level filters run later at load time.
    """
    team_names = _read_team_names(teams_path)
    sub_info = _read_submission_info(info_dir)

    scores_by_eval_dir: dict[str, pd.Series] = {}
    metas: list[SubmissionMeta] = []
    for sub_dir in sorted(evals_dir.iterdir()):
        if not sub_dir.is_dir():
            continue
        if not list(sub_dir.glob("*_per_scene.csv")):
            continue

        eval_dir = sub_dir.name
        team_id = _extract_team_id(eval_dir)
        submission_id = _extract_submission_id(eval_dir, team_id)
        meta = sub_info.get(submission_id, {})
        submitted_at = meta.get("submitted_at")

        scores_by_eval_dir[eval_dir] = _read_scores(sub_dir)
        metas.append(
            SubmissionMeta(
                eval_dir=eval_dir,
                team_id=team_id,
                team_name=team_names.get(team_id, "unknown"),
                submission_id=submission_id,
                repo=meta.get("repo", ""),
                submitted_at=submitted_at.isoformat() if submitted_at else None,
                selected=meta.get("selected"),
                comment=meta.get("comment", ""),
                public_score=meta.get("public_score", {}),
                private_score=meta.get("private_score", {}),
            )
        )
    return scores_by_eval_dir, metas


def write_bundle(
    scores_by_eval_dir: dict[str, pd.Series],
    metas: list[SubmissionMeta],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write response_matrix.csv and meta.json into out_dir."""
    # Stack per-scene Series into a (subjects x items) matrix. pandas aligns
    # columns by scene token, so submissions missing a scene get NaN there.
    matrix = pd.DataFrame(scores_by_eval_dir).T
    matrix.index.name = "eval_dir"

    matrix_path = out_dir / "response_matrix.csv"
    meta_path = out_dir / "meta.json"
    matrix.to_csv(matrix_path)
    with open(meta_path, "w") as f:
        json.dump([asdict(m) for m in metas], f, indent=2)
    return matrix_path, meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evals-dir", type=Path, default=DEFAULT_EVALS_DIR)
    parser.add_argument("--teams", type=Path, default=DEFAULT_TEAMS_PATH)
    parser.add_argument("--info-dir", type=Path, default=DEFAULT_INFO_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    scores_by_eval_dir, metas = collect(args.evals_dir, args.teams, args.info_dir)
    matrix_path, meta_path = write_bundle(scores_by_eval_dir, metas, args.out_dir)

    n_items = len({scene for s in scores_by_eval_dir.values() for scene in s.index})
    print(
        f"Wrote {len(metas)} submissions x {n_items} scenes\n"
        f"  {matrix_path}\n"
        f"  {meta_path}"
    )


if __name__ == "__main__":
    main()
