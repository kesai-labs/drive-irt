#!/bin/bash
# Experiment: 02_beta3_prototype
# Single seed at the default beta3_irt config. Downstream notebook
# inspects per-cell fit: residuals, residual-vs-predicted, probability
# integral transform, reliability diagram, and per-subject / per-item
# residual aggregates.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=02_beta3_prototype/fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    ranking_algorithms=beta3_irt \
    ranking_algorithms.seed="range(0,1)"\
    ranking_algorithms.priors=hierarchical
