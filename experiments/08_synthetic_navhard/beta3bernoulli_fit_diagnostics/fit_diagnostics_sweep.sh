#!/bin/bash
# Experiment: 08_synthetic_navhard
# Single-seed Beta3Bernoulli (ZIB) fit on the NavHard-like
# synthetic dataset at the default beta3_bernoulli.yaml config. The
# downstream notebook inspects per-cell residuals against the ZIB mean
# (1 - pi0_n) * E[Beta], randomized PIT, predicted-vs-real, per-route
# gamma_n / pi0_n histograms, and ability + difficulty recovery
# against the synthetic ground truth.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=08_synthetic_navhard/beta3bernoulli_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_navhard \
    ranking_algorithms=beta3_bernoulli \
    ranking_algorithms.seed="range(0,1)"
