#!/bin/bash
# Experiment: 07_auto_threshold_1pl
# 30 seeds at the default 1pl_irt config so the downstream notebook can
# compare each subject's 1PL rank against the simple avg_epdms baseline
# (mean response_matrix per row), with the response matrix binarized at
# the max-entropy chosen threshold (datasets.automatic_threshold=true).
#
# The baseline is computed from the *binarized* response matrix here, so
# the comparison is "1PL vs mean pass-at-tau* per submission". This
# isolates the contribution of the 1PL fit beyond the naive thresholded
# pass rate, on the same data.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=07_auto_threshold_1pl/rank_change/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,30)" \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.automatic_threshold=true
