#!/bin/bash
# Experiment: 06_bad_data
# Single-seed Beta3 fit on the 15% zero-inflated synthetic dataset
# using the best hyperparameters from beta3_hp_search. The downstream
# notebook inspects per-cell residuals against the Beta3 mean, PIT,
# predicted-vs-real, and ability recovery against the synthetic
# ground truth.
#
# Hydra overrides below are filled in from the top row of
# beta3_hp_search/hp_search.py after that sweep completes.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=06_bad_data/beta3_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_zero_inflated \
    ranking_algorithms=beta3_irt \
    ranking_algorithms.epochs=5000 \
    ranking_algorithms.lr=0.1 \
    ranking_algorithms.lr_decay=0.999 \
    ranking_algorithms.gamma_per_item=false \
    ranking_algorithms.seed="range(0,1)"
