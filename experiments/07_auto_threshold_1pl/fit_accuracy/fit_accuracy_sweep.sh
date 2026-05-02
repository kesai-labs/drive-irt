#!/bin/bash
# Experiment: 07_auto_threshold_1pl
# Single seed at the default 1pl_irt config, with the response matrix
# binarized at the max-entropy chosen threshold (datasets.automatic_threshold=true).
# Downstream notebook reports accuracy, log-loss, Brier, reliability, ROC,
# and per-subject / per-item breakdowns on the auto-thresholded leaderboard.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=07_auto_threshold_1pl/fit_accuracy/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,1)" \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.automatic_threshold=true
