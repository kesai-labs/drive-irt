#!/bin/bash
# Experiment: 04_fit_accuracy_navhard
# Single-seed fits of 1PL, 2PL, Beta, Beta3, ZOIB, ZOIB3 on the live
# NavHard leaderboard, used to investigate how well each algorithm fits
# the response matrix (docs/preliminary/07_goodness_of_fit.md):
#
#   - Mean fit:   scatter of p_hat_{s,n} vs X_{s,n}, residual hexbin,
#                 reliability / PIT.
#   - Confident violation g_{s,n}:    binary (1PL, 2PL).
#   - Classification metrics:          binary (1PL, 2PL).
#   - Continuous violation g_tilde:    continuous (Beta, Beta3, ZOIB, ZOIB3).
#
# Each per-method job is a single Hydra run (not a sweep): one seed,
# YAML defaults otherwise. The notebook and aggregate.py read the six
# fits side by side.

set -euo pipefail

for method in 1pl 2pl beta beta3 zoi_beta zoi_beta3; do
    echo "==> Fitting ${method} for fit accuracy diagnostics"
    python -m alpasim_metric \
        experiment_name=04_fit_accuracy_navhard/${method} \
        datasets=navhard_leaderboard \
        ranking_algorithms=${method}_irt \
        ranking_algorithms.seed=0 &
done

wait
