#!/bin/bash
# Experiment: 06_bad_data
# Hyperparameter sweep for Beta3-IRT on the 15% zero-inflated synthetic
# dataset. Sweeps epochs x lr x lr_decay x gamma_per_item; gamma's prior
# stays at the AISTATS-paper default.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=06_bad_data/beta3_hp_search/hp_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    datasets=synthetic_zero_inflated \
    ranking_algorithms=beta3_irt \
    ranking_algorithms.epochs=100,200,500,1000,2000,5000 \
    ranking_algorithms.lr=0.1,0.01,0.001 \
    ranking_algorithms.lr_decay=0.999,0.995,0.975 \
    ranking_algorithms.gamma_per_item=true,false
