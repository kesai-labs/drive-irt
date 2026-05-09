#!/bin/bash
# Experiment: 08_leaderboard_best_per_team/zoi_beta3
# 20-seed sweep of zoi_beta3_irt at YAML defaults on the live NavHard
# leaderboard, restricted to the single best submission per team
# (datasets.best_per_team=true). Outputs feed
# experiments/08_leaderboard_best_per_team/leaderboard.py.

set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -m alpasim_metric --multirun \
    experiment_name=08_leaderboard_best_per_team/zoi_beta3/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    datasets=navhard_leaderboard \
    datasets.best_per_team=true \
    datasets.number_submissions=false \
    ranking_algorithms=zoi_beta3_irt \
    ranking_algorithms.seed="range(0,20)"
