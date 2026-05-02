#!/bin/bash
# Experiment: 04_beta_prototype
# Single seed at the default beta_irt config. Downstream notebook
# inspects per-cell fit: residuals, residual-vs-predicted, probability
# integral transform, predicted-vs-real, and per-subject / per-item
# residual aggregates.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=04_beta_prototype/fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    ranking_algorithms=beta_irt \
    ranking_algorithms.seed="range(0,1)"
