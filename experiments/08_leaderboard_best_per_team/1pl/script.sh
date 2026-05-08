#!/bin/bash
# Experiment: 08_leaderboard_best_per_team/1pl
# 20-seed sweep of 1pl_irt at YAML defaults on the live NavHard
# leaderboard, restricted to the single best submission per team
# (datasets.best_per_team=true). Outputs feed
# experiments/08_leaderboard_best_per_team/leaderboard.py, which reads
# the per-seed runs via alpasim_metric.leaderboard.Leaderboard and emits
# a chess-Elo leaderboard with rank uncertainty bands.
#
# 1 num_particles cell (YAML default = 16) x 20 seeds = 20 jobs.
#
# Pyro / PyTorch matmuls already saturate ~100 CPU cores per process, so
# we cap intra-process threads at 4 and run 64 jobs in parallel.

set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -m alpasim_metric --multirun \
    experiment_name=08_leaderboard_best_per_team/1pl/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    datasets=navhard_leaderboard \
    datasets.best_per_team=true \
    datasets.number_submissions=false \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,20)"
