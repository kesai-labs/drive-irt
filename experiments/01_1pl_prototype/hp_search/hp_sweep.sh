#!/bin/bash
# Experiment: 01_1pl_prototype
# Step 1 hyperparameter sweep for the 1PL-IRT seed-stability prototype.
set -euo pipefail

CUDA_VISIBLE_DEVICES=0,1,2,3,5 python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/hp_search/hp_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=48 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.epochs=100,200,500,1000,2000,5000 \
    ranking_algorithms.lr=0.1,0.01,0.001 \
    ranking_algorithms.lr_decay=0.999,0.995,0.975 \
    ranking_algorithms.priors=vague,hierarchical
