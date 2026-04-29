#!/bin/bash
# Experiment: 01_1pl_prototype (notebook 06_best_per_team)
# Temporal 1PL sweep on the best-per-team leaderboard.
set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/best_per_team/temporal_1pl \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,20)" \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.best_per_team=true \
    datasets.n_first_by_time="range(5,48)"
