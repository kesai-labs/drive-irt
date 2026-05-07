#!/bin/bash
# Experiment: 02_training_stability_excl_teams
# Same per-method seed-stability sweep as
# experiments/01_training_stability_num_particles, but with the live
# NavHard leaderboard restricted to subjects whose canonical team name
# is NOT in {DriveFuture, Coda, IRL-VLA}. The dataset's exclude_team
# override is applied in each per-method script.sh.
#
# Per-method jobs: 5 num_particles x 30 seeds = 150 jobs; total
# 6 methods x 150 = 900 fits.
#
# Each sub-script writes to its own
# outputs/experiments/02_training_stability_excl_teams/<method>/sweep/ directory; the
# corresponding <method>/notebook.py reads from that directory and
# REPORT.md synthesises across methods.

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for method in 1pl 2pl beta beta3 zoi_beta zoi_beta3; do
    echo "==> Running ${method} seed-stability sweep (excluded teams)"
    bash "${EXP_DIR}/${method}/script.sh"
done
