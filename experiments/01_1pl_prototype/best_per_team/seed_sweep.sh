#!/bin/bash
# Experiment: 01_1pl_prototype (notebook 06_best_per_team)
# Seed sweep with one row per team (best submission only).
set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/best_per_team/seed_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=20 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.seed="range(0,20)" \
    datasets.best_per_team=true \
    datasets.number_submissions=false
