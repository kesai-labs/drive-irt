#!/bin/bash
# Experiment: 01_1pl_prototype (notebook 02_auto_1pl_prototype)
# Seed sweep on the auto-thresholded response matrix at the full cutoff.
set -euo pipefail

CUDA_VISIBLE_DEVICES=7 python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/auto_threshold/seed_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=16 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,20)" \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.automatic_threshold=true
