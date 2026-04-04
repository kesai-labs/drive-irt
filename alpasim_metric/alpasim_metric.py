"""
alpasim_metric.py — Load navhard evaluation results into a numpy response matrix.

Output shape: (n_submissions, n_scenes) float32.

- Rows    = model submissions (one per valid evaluation directory).
- Columns = stage-1 scene tokens (450 scenes, identical across all CSVs).

Only stage-1 rows are used; stage-2 rows carry zeros and are excluded.
Directories without a CSV (failed evaluations) are silently skipped.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(filename)s:%(lineno)d — %(message)s",
)
log = logging.getLogger(__name__)

EVALS_DIR = Path("outputs/navhard_evaluations")
SUMMARY_TOKENS = {
    "extended_pdm_score_stage_one",
    "extended_pdm_score_stage_two",
    "extended_pdm_score_combined",
}


def _stage1_scores(csv_path: Path) -> pd.Series:
    """Return a Series (index=token, values=score) for stage-1 rows only."""
    df = pd.read_csv(
        csv_path, usecols=["token", "score", "no_at_fault_collisions_stage_one"]
    )
    df = df[~df["token"].isin(SUMMARY_TOKENS)]
    stage1 = df[df["no_at_fault_collisions_stage_one"].notna()]
    return stage1.set_index("token")["score"]


def load(evals_dir: Path = EVALS_DIR) -> tuple[np.ndarray, list[str], list[str]]:
    """Load navhard stage-1 evaluation scores into a (n_submissions, n_scenes) matrix.

    All valid CSVs share the same 450 stage-1 scene tokens.  Each directory in
    ``evals_dir`` corresponds to one model submission; the directory name is used
    as the submission identifier.

    Args:
        evals_dir: Root directory containing one sub-directory per evaluation run.

    Returns:
        scores:       float32 array of shape (n_submissions, n_scenes).
        submission_ids: List of submission directory names, length n_submissions.
        scene_tokens:   List of stage-1 token strings, length n_scenes.
    """
    log.info("Scanning %s", evals_dir)

    run_dirs = [
        d
        for d in sorted(evals_dir.iterdir())
        if [c for c in d.glob("*.csv") if "_alpasim" not in c.name]
    ]
    log.info("Found %d valid evaluation directories", len(run_dirs))

    # Read first CSV to establish the canonical scene token order
    first_csv = [c for c in run_dirs[0].glob("*.csv") if "_alpasim" not in c.name][0]
    log.info("Reading token index from %s", first_csv.name)
    scene_tokens: list[str] = _stage1_scores(first_csv).index.tolist()
    log.info("Stage-1 scenes: %d tokens", len(scene_tokens))

    submission_ids: list[str] = []
    rows: list[np.ndarray] = []

    for run_dir in run_dirs:
        csv_path = [c for c in run_dir.glob("*.csv") if "_alpasim" not in c.name][0]
        log.info("Reading %s", csv_path.name)

        series = _stage1_scores(csv_path)
        row = np.array([series[t] for t in scene_tokens], dtype=np.float32)

        submission_ids.append(run_dir.name)
        rows.append(row)

    scores = np.stack(rows)  # (n_submissions, n_scenes)
    log.info(
        "Matrix built: %d submissions × %d scenes", scores.shape[0], scores.shape[1]
    )
    log.info("Score range: [%.3f, %.3f]", scores.min(), scores.max())

    return scores, submission_ids, scene_tokens


if __name__ == "__main__":
    scores, submission_ids, scene_tokens = load()
    print(f"shape  : {scores.shape}")
    print(f"range  : [{scores.min():.3f}, {scores.max():.3f}]")
    print(f"mean   : {scores.mean():.3f}")
