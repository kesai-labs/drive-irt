#!/bin/bash
# Experiment: 01_1pl_prototype/mcmc_hp
# Grid search MCMC num_samples x warmup_steps on the NavHard leaderboard.
# Walltime is recorded per cell by alpasim_metric (walltime.txt next to
# loss.txt). n_jobs=1 keeps the sweep sequential so walltime numbers are
# free of joblib contention; bump it if you only care about loss.
set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/mcmc_hp/mcmc_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=1 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.inference=mcmc \
    ranking_algorithms.priors=vague,hierarchical \
    ranking_algorithms.num_samples=500,1000,2000 \
    ranking_algorithms.warmup_steps=50,100,200,500
