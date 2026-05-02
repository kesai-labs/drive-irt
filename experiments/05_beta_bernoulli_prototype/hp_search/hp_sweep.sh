#!/bin/bash
# Experiment: 05_beta_bernoulli_prototype
# Hyperparameter sweep for the zero-inflated Beta-1PL model on NavHard.
# Mirrors the 04_beta_prototype hp_search grid: epochs x lr x lr_decay
# x priors. Notebook (hp_search.py) reads per-job loss.txt + Hydra
# config and sorts by loss to pick the best config.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=05_beta_bernoulli_prototype/hp_search/hp_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=beta_bernoulli \
    ranking_algorithms.epochs=100,200,500,1000,2000,5000 \
    ranking_algorithms.lr=0.1,0.01,0.001 \
    ranking_algorithms.lr_decay=0.999,0.995,0.975 \
    ranking_algorithms.priors=vague,hierarchical
