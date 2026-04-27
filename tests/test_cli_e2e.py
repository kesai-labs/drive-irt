"""End-to-end smoke tests for `python -m alpasim_metric`.

Runs the Hydra CLI as a subprocess against the synthetic dataset for each
ranking algorithm and only checks that the expected output files appear.
Mirrors the shape of commands used in `experiments/`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def _run_cli(run_dir: Path, overrides: list[str]) -> subprocess.CompletedProcess[str]:
    """Invoke the CLI with `run_dir` as the Hydra run dir and given overrides."""
    cmd = [
        sys.executable,
        "-m",
        "alpasim_metric",
        f"hydra.run.dir={run_dir}",
        "hydra.output_subdir=null",
        "datasets=synthetic",
        "datasets.n_subjects=4",
        "datasets.n_items=8",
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
            "beta3_irt",
            [
                "ranking_algorithms.epochs=10",
                "ranking_algorithms.local_iter=2",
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
        overrides=[f"ranking_algorithms={algorithm}", *extra_overrides],
    )
    assert result.returncode == 0, (
        f"CLI failed for {algorithm}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert (tmp_path / "ranking.csv").exists()
    assert (tmp_path / "item_params.csv").exists()
    if expects_loss:
        assert (tmp_path / "loss.txt").exists()
