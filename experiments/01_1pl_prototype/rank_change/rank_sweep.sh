#!/bin/bash
# Experiment: 01_1pl_prototype
# 30 seeds at the default 1pl_irt config so the downstream notebook can
# compare each subject's 1PL rank against the simple avg_epdms baseline
# (mean response_matrix per row). Excludes DriveFuture, WMAA and Coda so
# the leaderboard matches the snapshot used in 1.8.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/rank_change/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,30)" \
    'datasets.exclude_team=[DriveFuture,WMAA,Coda]'
