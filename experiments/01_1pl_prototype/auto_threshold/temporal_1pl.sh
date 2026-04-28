#!/bin/bash
# Experiment: 01_1pl_prototype (notebook 02_auto_1pl_prototype)
# Temporal 1PL sweep on the auto-thresholded response matrix.
set -euo pipefail

CUDA_VISIBLE_DEVICES=3,4,6,7,8 python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/auto_threshold/temporal_1pl \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,20)" \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.automatic_threshold=true \
    datasets.n_first_by_time="range(5,48)"
