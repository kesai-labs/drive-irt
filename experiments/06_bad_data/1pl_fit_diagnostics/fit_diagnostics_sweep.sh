#!/bin/bash
# Experiment: 06_bad_data
# Single-seed 1PL fit on the 15% zero-inflated synthetic dataset using
# the best hyperparameters from 1pl_hp_search. The downstream notebook
# inspects per-cell fit (binarized residuals, calibration, ROC) and
# the per-subject ability-recovery scatter against the synthetic
# ground truth.
#
# The Hydra overrides below are filled in from the top row of
# 1pl_hp_search/hp_search.py after that sweep completes; edit them
# here when re-running with a different best config.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=06_bad_data/1pl_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_zero_inflated \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.epochs=5000 \
    ranking_algorithms.lr=0.1 \
    ranking_algorithms.lr_decay=0.999 \
    ranking_algorithms.priors=vague \
    ranking_algorithms.threshold=0.7 \
    ranking_algorithms.seed="range(0,1)"
