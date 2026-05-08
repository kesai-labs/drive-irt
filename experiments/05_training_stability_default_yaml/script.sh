#!/bin/bash
# Experiment: 05_training_stability_default_yaml
# Companion to 01_training_stability_num_particles. Same protocol and
# data (live NavHard leaderboard, 91 subjects x 225 items, no team
# exclusion, num_particles in {1, 2, 4, 8, 16}, seeds 0..29), but the
# two SVI-regularisation knobs that exp01 strips are kept at their
# YAML defaults:
#   ranking_algorithms.average_iterate_tail_percentage=0.025
#   ranking_algorithms.clip_norm=10.0
# This is the production configuration. exp01 isolates Monte Carlo
# gradient noise; exp05 measures the seed-to-seed stability you actually
# get when running each method out of the box.
#
# Per-method jobs: 5 num_particles x 30 seeds = 150 jobs; total
# 6 methods x 150 = 900 fits.

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for method in 1pl 2pl beta beta3 zoi_beta zoi_beta3; do
    echo "==> Running ${method} seed-stability sweep (default YAML)"
    bash "${EXP_DIR}/${method}/script.sh"
done
