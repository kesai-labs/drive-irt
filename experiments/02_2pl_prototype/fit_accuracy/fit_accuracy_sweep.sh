#!/bin/bash
# Experiment: 02_2pl_prototype
# Single seed at the default 2pl_irt config. Downstream notebook reports
# accuracy, log-loss, Brier, and a reliability diagram on the binarized
# leaderboard, plus per-subject and per-route accuracy + F1 breakdowns.
# Compared with 01/fit_accuracy: predictions use the 2PL likelihood
# sigma(a_n * (theta_s - b_n)) rather than the 1PL sigma(theta_s - b_n).

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=02_2pl_prototype/fit_accuracy/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    ranking_algorithms=2pl_irt \
    ranking_algorithms.seed="range(0,1)"
