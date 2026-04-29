#!/bin/bash
# Experiment: 01_1pl_prototype
# Seed-stability grid search for 1PL-IRT.
# Sweeps (epochs, num_particles, lr, lr_decay) with 20 seeds per cell so the
# downstream notebook can quantify pairwise cross-seed Pearson and Spearman
# of the fitted subject scores per config.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/seed_stability/seed_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=96 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.epochs=500,1000,2000,5000 \
    ranking_algorithms.num_particles=1,2,4,8 \
    ranking_algorithms.lr=0.01,0.1 \
    ranking_algorithms.lr_decay=0.99,0.995,0.975,0.999 \
    ranking_algorithms.seed="range(0,20)"
