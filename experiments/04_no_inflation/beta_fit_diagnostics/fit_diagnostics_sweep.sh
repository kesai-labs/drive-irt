#!/bin/bash
# Experiment: 04_no_inflation
# Single-seed Beta-1PL fit on the canonical 1PL Beta synthetic dataset
# (no zero spike, no one spike, every cell strictly in (0, 1)). This
# is the well-specified setting for Beta-1PL: same mean form
# sigmoid(theta - b) and same Beta likelihood as the generator. The
# notebook reports how clean the fit is when the model and the data
# generator agree.
#
# Defaults (per-item phi_n, hierarchical priors) are kept.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=04_no_inflation/beta_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_no_inflation \
    ranking_algorithms=beta_irt \
    ranking_algorithms.seed="range(0,1)"
