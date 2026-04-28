#!/bin/bash
# Experiment: 01_1pl_prototype
# Step 3 seed sweep, fix the best config from the HP sweep first.
set -euo pipefail

CUDA_VISIBLE_DEVICES=7 python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/seed_stability/seed_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=16 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,20)"
