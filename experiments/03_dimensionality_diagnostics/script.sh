#!/bin/bash
# Experiment: 03_dimensionality_diagnostics
# Single-seed fits of 1PL, 2PL, and Beta on the live NavHard
# leaderboard, used as the unidimensional baseline for two
# dimensionality diagnostics (docs/preliminary/11_multidimensional_skills.md):
#
#   1. Eigenvalues of the residual correlation matrix after a
#      unidimensional fit. A second eigenvalue noticeably above the
#      noise floor signals a missed second skill.
#   2. Parallel analysis on the response matrix X (Horn 1965). Run on
#      binary X for the 1PL/2PL pair and on continuous X for Beta.
#
# Each per-method job is a single Hydra run (not a sweep): one seed,
# default num_particles, YAML defaults otherwise. The notebook reads
# the three fits side by side.

set -euo pipefail

for method in 1pl 2pl beta; do
    echo "==> Fitting ${method} for dimensionality diagnostics"
    python -m alpasim_metric \
        experiment_name=03_dimensionality_diagnostics/${method} \
        datasets=navhard_leaderboard \
        ranking_algorithms=${method}_irt \
        ranking_algorithms.seed=0 &
done

wait
