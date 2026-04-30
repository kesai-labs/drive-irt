#!/bin/bash
# Experiment: 01_1pl_prototype
# 30-seed sweep at the default 1pl_irt config; downstream notebook builds
# a chess-Elo leaderboard from the per-seed ranking outputs.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/leaderboard/seed_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,30)"
