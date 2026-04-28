#!/bin/bash
# Experiment: 01_1pl_prototype
# Temporal 1PL sweep across submission cutoffs k = 5..47, 20 seeds each.
set -euo pipefail

CUDA_VISIBLE_DEVICES=5,6 python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/seed_stability/temporal_1pl \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,20)" \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.n_first_by_time="range(5,48)"
