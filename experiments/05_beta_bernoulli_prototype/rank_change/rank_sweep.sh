#!/bin/bash
# Experiment: 05_beta_bernoulli_prototype
# 30 seeds at the default beta_bernoulli config so the downstream
# notebook can compare each subject's ZIB rank against the simple
# avg_epdms baseline (mean continuous response_matrix per row). Mirrors
# 01_1pl_prototype/rank_change but on the continuous, non-binarized
# leaderboard the ZIB likelihood was designed for.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=05_beta_bernoulli_prototype/rank_change/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=beta_bernoulli \
    ranking_algorithms.seed="range(0,30)"
