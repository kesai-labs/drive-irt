#!/bin/bash
# Experiment: 02_2pl_prototype
# 20 seeds at the default 2pl_irt config. Downstream notebook computes
# pairwise cross-seed Pearson and Spearman of subject scores, route
# difficulties, and the new per-route discrimination axis.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=02_2pl_prototype/seed_stability/seed_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=20 \
    ranking_algorithms=2pl_irt \
    ranking_algorithms.seed="range(0,20)"
