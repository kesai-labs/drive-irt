#!/bin/bash
# Experiment: 03_zero_one_inflated
# Single-seed Beta3 fit on the NavHard-like synthetic dataset. The
# downstream notebook inspects per-cell residuals against the Beta3
# mean, PIT, predicted-vs-real, and ability + difficulty recovery.
#
# The Hydra overrides below come from a one-off HP sweep on this
# dataset (the same grid 06_bad_data uses) and are baked in directly
# rather than carrying their own sub-experiment.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=03_zero_one_inflated/beta3_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_zero_one_inflated \
    ranking_algorithms=beta3_irt \
    ranking_algorithms.epochs=1000 \
    ranking_algorithms.lr=0.01 \
    ranking_algorithms.lr_decay=0.999 \
    ranking_algorithms.gamma_per_item=false \
    ranking_algorithms.seed="range(0,1)"
