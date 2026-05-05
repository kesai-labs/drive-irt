#!/bin/bash
# Experiment: 03_zero_one_inflated
# Single-seed 1PL fit on the NavHard-like synthetic dataset. The
# downstream notebook inspects per-cell fit (binarized residuals,
# calibration, ROC) and the per-subject ability + per-route
# difficulty recovery scatter against the synthetic ground truth.
#
# The Hydra overrides below come from a one-off HP sweep on this
# dataset (the same grid 06_bad_data uses) and are baked in directly
# rather than carrying their own sub-experiment.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=03_zero_one_inflated/1pl_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_zero_one_inflated \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.epochs=2000 \
    ranking_algorithms.lr=0.1 \
    ranking_algorithms.lr_decay=0.999 \
    ranking_algorithms.priors=vague \
    ranking_algorithms.threshold=0.7 \
    ranking_algorithms.seed="range(0,1)"
