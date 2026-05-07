#!/bin/bash
# Experiment: 03_zero_one_inflated
# Single-seed BetaBernoulli (ZIB) fit on the NavHard-like
# synthetic dataset at the default zoi_beta_irt.yaml config. The
# downstream notebook inspects per-cell residuals against the ZIB mean
# (1 - pi0_n) * sigmoid(theta - b), randomized PIT, predicted-vs-real,
# per-route phi_n / pi0_n histograms, and ability recovery against the
# synthetic ground-truth theta.
#
# No separate HP sweep is run for BetaBernoulli on this dataset; the
# default config (priors=hierarchical, lr_decay=0.975, per-item phi and
# per-item pi0) was already tuned on real NavHard. Re-tune via Hydra
# overrides if a comparable HP search is wanted.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=03_zero_one_inflated/betabernoulli_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_zero_one_inflated \
    ranking_algorithms=zoi_beta_irt \
    ranking_algorithms.seed="range(0,1)"
