#!/bin/bash
# Experiment: 06_bad_data
# Single-seed Beta3Bernoulli (ZIB) fit on the 15% zero-inflated
# synthetic dataset at the default beta3_bernoulli.yaml config. The
# downstream notebook inspects per-cell residuals against the ZIB mean
# (1 - pi0_n) * E[Beta], randomized PIT, predicted-vs-real, per-route
# gamma_n / pi0_n histograms, and ability + difficulty recovery
# against the synthetic ground truth.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=06_bad_data/beta3bernoulli_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_zero_inflated \
    ranking_algorithms=beta3_bernoulli \
    ranking_algorithms.seed="range(0,1)"
