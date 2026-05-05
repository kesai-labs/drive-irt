#!/bin/bash
# Experiment: 04_no_inflation
# Single-seed Beta3 fit on the canonical 1PL Beta synthetic dataset
# (no zero spike, no one spike, every cell strictly in (0, 1)). Beta3
# is mildly misspecified here: the data has no per-item gamma, only a
# global phi. Per-item gamma_n in the fit can absorb the slack so we
# expect Spearman near +1 and PIT near uniform; the notebook inspects
# how cleanly that plays out.
#
# Defaults (per-item gamma_n, paper-faithful recipe) are kept.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=04_no_inflation/beta3_fit_diagnostics/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    datasets=synthetic_no_inflation \
    ranking_algorithms=beta3_irt \
    ranking_algorithms.seed="range(0,1)"
