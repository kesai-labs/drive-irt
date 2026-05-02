#!/bin/bash
# Experiment: 05_beta_bernoulli_prototype
# Single seed at the default beta_bernoulli config. Downstream notebook
# inspects the zero-inflated Beta likelihood per cell: residuals against
# the ZIB mean E[X] = (1 - pi0_n) * sigmoid(theta - b), residual-vs-
# predicted heteroscedasticity, randomized probability integral
# transform (continuous + discrete branches together), predicted-vs-
# real, and per-subject / per-item residual aggregates with phi_n and
# pi0_n surfaced alongside.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=05_beta_bernoulli_prototype/fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    ranking_algorithms=beta_bernoulli \
    ranking_algorithms.seed="range(0,1)"
