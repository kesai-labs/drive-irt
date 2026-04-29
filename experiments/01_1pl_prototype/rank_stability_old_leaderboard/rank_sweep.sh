#!/bin/bash
# Experiment: 01_1pl_prototype
# Per-subject and per-route rank stability at the default 1pl_irt config,
# 30 seeds, on the leaderboard snapshot before DriveFuture, WMAA and Coda
# joined. Excludes those three teams via the dataset's exclude_team field
# (added in alpasim_metric.datasets.navhard_leaderboard.dataset). Mirrors
# 1.7. rank_stability so the rank distributions are directly comparable.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/rank_stability_old_leaderboard/rank_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,30)" \
    'datasets.exclude_team=[DriveFuture,WMAA,Coda]'
