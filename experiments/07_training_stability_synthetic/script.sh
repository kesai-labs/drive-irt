#!/bin/bash
# Experiment: 07_training_stability_synthetic
# Companion to 05_training_stability_default_yaml on the synthetic dataset.
# Same protocol (num_particles in {1, 2, 4, 8, 16}, seeds 0..19, all
# YAML defaults including average_iterate_tail_percentage=0.025 and
# clip_norm=10.0), but the response matrix under each fit is the
# zero-one-inflated synthetic draw (Beta-IRT base + 15% zero / 1% one
# inflation, 30 subjects x 120 items).
#
# exp05 measures seed-to-seed stability under the production
# configuration on the live NavHard leaderboard. exp07 asks the same
# question under known-corrupted synthetic noise: with the data
# generator pinned and ground truth fixed, do the methods that look
# stable on NavHard look stable here too, or does the boundary-spike
# noise change the seed-stability ranking?
#
# Per-method jobs: 5 num_particles x 20 seeds = 100 jobs; total
# 6 methods x 100 = 600 fits.

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for method in 1pl 2pl beta beta3 zoi_beta zoi_beta3; do
    echo "==> Running ${method} seed-stability sweep on synthetic"
    bash "${EXP_DIR}/${method}/script.sh"
done
