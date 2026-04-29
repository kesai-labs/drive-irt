#!/bin/bash
# Experiment: 01_1pl_prototype (notebook 06_best_per_team)
# Temporal baseline (avg_epdms) sweep on the best-per-team leaderboard.
set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/best_per_team/temporal_baseline \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=16 \
    ranking_algorithms=avg_epdms \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.best_per_team=true \
    datasets.number_submissions=false \
    datasets.n_first_by_time="range(5,48)"
