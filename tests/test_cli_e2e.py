"""End-to-end smoke tests for `python -m alpasim_metric`.

Runs the Hydra CLI as a subprocess against each supported dataset for each
ranking algorithm and only checks that the expected output files appear.
Mirrors the shape of commands used in `experiments/`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from alpasim_metric.ranking_algorithms.abstract_ranking_algorithm import RankingResult

N_SUBJECTS = 4
N_ITEMS = 8


def _run_cli(run_dir: Path, overrides: list[str]) -> subprocess.CompletedProcess[str]:
    """Invoke the CLI with `run_dir` as the Hydra run dir and given overrides."""
    cmd = [
        sys.executable,
        "-m",
        "alpasim_metric",
        f"hydra.run.dir={run_dir}",
        "hydra.output_subdir=null",
        *overrides,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    ("algorithm", "extra_overrides", "expects_loss"),
    [
        ("avg_epdms", [], False),
        (
            "1pl_irt",
            ["ranking_algorithms.epochs=10", "ranking_algorithms.device=cpu"],
            True,
        ),
        (
            "2pl_irt",
            ["ranking_algorithms.epochs=10", "ranking_algorithms.device=cpu"],
            True,
        ),
        (
            "beta3_irt",
            [
                "ranking_algorithms.epochs=10",
                "ranking_algorithms.device=cpu",
            ],
            True,
        ),
        (
            "beta_irt",
            [
                "ranking_algorithms.epochs=10",
                "ranking_algorithms.device=cpu",
            ],
            True,
        ),
        (
            "beta_bernoulli",
            [
                "ranking_algorithms.epochs=10",
                "ranking_algorithms.device=cpu",
            ],
            True,
        ),
        (
            "beta3_bernoulli",
            [
                "ranking_algorithms.epochs=10",
                "ranking_algorithms.device=cpu",
            ],
            True,
        ),
    ],
)
def test_cli_writes_expected_files(
    tmp_path: Path,
    algorithm: str,
    extra_overrides: list[str],
    expects_loss: bool,
) -> None:
    """CLI runs to completion and writes ranking + item params (+ loss for IRT)."""
    result = _run_cli(
        run_dir=tmp_path,
        overrides=[
            "datasets=synthetic",
            f"datasets.n_subjects={N_SUBJECTS}",
            f"datasets.n_items={N_ITEMS}",
            f"ranking_algorithms={algorithm}",
            *extra_overrides,
        ],
    )
    assert result.returncode == 0, (
        f"CLI failed for {algorithm}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert (tmp_path / "ranking.csv").exists()
    assert (tmp_path / "item_params.csv").exists()
    if expects_loss:
        assert (tmp_path / "loss.txt").exists()

    # Round-trip: the saved CSVs must reload via RankingResult.load and
    # carry the full set of subject / item ids the synthetic dataset
    # produced (subject_0..subject_{N-1}, item_0..item_{N-1}).
    loaded = RankingResult.load(tmp_path)
    assert len(loaded.subject_ids) == N_SUBJECTS
    assert len(loaded.item_ids) == N_ITEMS
    assert set(loaded.subject_ids) == {f"subject_{i}" for i in range(N_SUBJECTS)}
    assert set(loaded.item_ids) == {f"item_{i}" for i in range(N_ITEMS)}
    assert loaded.scores.shape == (N_SUBJECTS,)
    assert loaded.difficulties.shape == (N_ITEMS,)
    if expects_loss:
        assert loaded.score_uncertainty is not None
        assert loaded.score_uncertainty.shape == (N_SUBJECTS,)
        assert loaded.difficulty_uncertainty is not None
        assert loaded.difficulty_uncertainty.shape == (N_ITEMS,)


@pytest.mark.parametrize(
    ("algorithm", "extra_overrides", "expects_loss"),
    [
        ("avg_epdms", [], False),
        (
            "1pl_irt",
            ["ranking_algorithms.epochs=10", "ranking_algorithms.device=cpu"],
            True,
        ),
        (
            "beta3_irt",
            [
                "ranking_algorithms.epochs=10",
                "ranking_algorithms.device=cpu",
            ],
            True,
        ),
    ],
)
def test_cli_navhard_writes_expected_files(
    tmp_path: Path,
    algorithm: str,
    extra_overrides: list[str],
    expects_loss: bool,
) -> None:
    """CLI runs end-to-end against the navhard_leaderboard dataset.

    Subject / item counts come from the per-scene CSVs and metadata
    checked into the repo, so we only assert non-emptiness and that
    saved CSV shapes round-trip via RankingResult.load.
    """
    result = _run_cli(
        run_dir=tmp_path,
        overrides=[
            "datasets=navhard_leaderboard",
            f"ranking_algorithms={algorithm}",
            *extra_overrides,
        ],
    )
    assert result.returncode == 0, (
        f"CLI failed for {algorithm}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert (tmp_path / "ranking.csv").exists()
    assert (tmp_path / "item_params.csv").exists()
    if expects_loss:
        assert (tmp_path / "loss.txt").exists()

    loaded = RankingResult.load(tmp_path)
    n_subjects = len(loaded.subject_ids)
    n_items = len(loaded.item_ids)
    assert n_subjects > 0
    assert n_items > 0
    assert loaded.scores.shape == (n_subjects,)
    assert loaded.difficulties.shape == (n_items,)
    if expects_loss:
        assert loaded.score_uncertainty is not None
        assert loaded.score_uncertainty.shape == (n_subjects,)
        assert loaded.difficulty_uncertainty is not None
        assert loaded.difficulty_uncertainty.shape == (n_items,)
