#!/bin/bash
# Experiment: 06_bad_data
# Hyperparameter sweep for 1PL-IRT on the 15% zero-inflated synthetic
# dataset. Sweeps epochs x lr x lr_decay x priors x threshold; the
# binarization threshold is exposed because it interacts strongly with
# the zero spike (cells stamped to 0 stay at the "fail" side regardless,
# but mid-band cells flip across threshold values).

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=06_bad_data/1pl_hp_search/hp_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    datasets=synthetic_zero_inflated \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.epochs=100,200,500,1000,2000,5000 \
    ranking_algorithms.lr=0.1,0.01,0.001 \
    ranking_algorithms.lr_decay=0.999,0.995,0.975 \
    ranking_algorithms.priors=vague,hierarchical \
    ranking_algorithms.threshold=0.3,0.5,0.7
