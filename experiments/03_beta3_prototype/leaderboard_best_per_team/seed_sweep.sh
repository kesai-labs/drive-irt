#!/bin/bash
# Experiment: 02_beta3_prototype
# 30-seed sweep at the default beta3_irt config, restricted to each team's
# best submission. Downstream notebook builds a chess-Elo leaderboard from
# the per-seed ranking outputs.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=02_beta3_prototype/leaderboard_best_per_team/seed_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=beta3_irt \
    ranking_algorithms.seed="range(0,30)" \
    datasets.best_per_team=true \
    datasets.number_submissions=false
