#!/bin/bash
# Experiment: 06_fit_accuracy_synthetic
# Companion to 04_fit_accuracy_navhard. Same six single-seed fits at YAML
# defaults, swapping the live NavHard leaderboard for the
# zero-one-inflated synthetic dataset (Beta-IRT base draw plus 15%
# Bernoulli zero-spike and 1% Bernoulli one-spike, 30 subjects x 120
# items, ground-truth theta and beta in (-1, 1)).
#
# Two reasons to redo the fit-accuracy sweep on synthetic data:
#   1. Ground-truth recovery. Synthetic data exposes theta_true and
#      b_true, so we can add the missing first row of the doc 07
#      goodness-of-fit table (Pearson / Spearman of fitted vs true
#      latents) on top of the exp04 diagnostic set.
#   2. Boundary-spike stress test. Both binary and Beta-family methods
#      see the zero / one inflation as misfit; only ZOIB / ZOIB3 model
#      it explicitly. The same diagnostics that ranked methods on
#      NavHard now rank them under known-corrupted noise.
#
# Diagnostics (cf. docs/preliminary/07_goodness_of_fit.md):
#   - Synthetic data recovery: scatter of fitted vs true theta and b,
#     Pearson and Spearman per method.
#   - Mean fit, residual hexbin, reliability curve.
#   - Confident violation g (binary 1PL, 2PL).
#   - Classification metrics (binary 1PL, 2PL) at threshold 0.7.
#   - Continuous violation g_tilde (Beta, Beta3, ZOIB, ZOIB3).

set -euo pipefail

for method in 1pl 2pl beta beta3 zoi_beta zoi_beta3; do
    echo "==> Fitting ${method} for fit accuracy diagnostics on synthetic"
    python -m alpasim_metric \
        experiment_name=06_fit_accuracy_synthetic/${method} \
        datasets=synthetic_zero_one_inflated \
        ranking_algorithms=${method}_irt \
        ranking_algorithms.seed=0 &
done

wait
