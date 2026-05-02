#!/bin/bash
# Experiment: 01_1pl_prototype
# Single seed at the default 1pl_irt config. Downstream notebook reports
# accuracy, log-loss, Brier, and a reliability diagram on the binarized
# leaderboard, plus per-subject and per-item accuracy breakdowns.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/fit_accuracy/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,1)"
