#!/bin/bash
# Experiment: 07_auto_threshold_1pl
# Per-subject and per-route rank stability at the default 1pl_irt config,
# 30 seeds, with the response matrix binarized at the max-entropy chosen
# threshold (datasets.automatic_threshold=true). Downstream notebook ranks
# subjects (1 = best) and routes (1 = hardest) per seed and reports the
# min / mean / max rank and (max - min) rank spread per item across seeds.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=07_auto_threshold_1pl/rank_stability/rank_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,30)" \
    datasets=navhard_leaderboard \
    datasets.exclude_no_timestamp=true \
    datasets.automatic_threshold=true
