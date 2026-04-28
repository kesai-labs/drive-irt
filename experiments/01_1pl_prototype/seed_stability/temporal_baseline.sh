#!/bin/bash
# Experiment: 01_1pl_prototype
# Temporal baseline (avg_epdms) sweep across submission cutoffs k = 5..47.
set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/seed_stability/temporal_baseline \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=16 \
    ranking_algorithms=avg_epdms \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.n_first_by_time="range(5,48)"
