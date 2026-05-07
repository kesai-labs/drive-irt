#!/bin/bash
# Experiment: 01_training_stability_num_particles
# Top-level wrapper. Runs the per-method seed-stability sweeps in
# sequence (one algorithm at a time, each with its own joblib pool of
# n_jobs=64). Per-method jobs: 5 num_particles x 30 seeds = 150 jobs;
# total 6 methods x 150 = 900 fits.
#
# Each sub-script writes to its own
# outputs/experiments/01_training_stability_num_particles/<method>/sweep/ directory; the
# corresponding <method>/notebook.py reads from that directory and
# REPORT.md synthesises across methods.

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for method in 1pl 2pl beta beta3 zoi_beta zoi_beta3; do
    echo "==> Running ${method} seed-stability sweep"
    bash "${EXP_DIR}/${method}/script.sh"
done
