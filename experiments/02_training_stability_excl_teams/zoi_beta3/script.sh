#!/bin/bash
# Experiment: 02_training_stability_excl_teams/zoi_beta3
# Sweep num_particles in {1, 2, 4, 8, 16} across 30 seeds for the
# zoi_beta3_irt fit on the live NavHard leaderboard, with the teams
# {DriveFuture, Coda, IRL-VLA} dropped from the dataset before fitting.
# Mirrors experiments/01_training_stability_num_particles/zoi_beta3/script.sh
# in every other respect; outputs feed
# experiments/02_training_stability_excl_teams/zoi_beta3/notebook.py.
#
# 5 num_particles x 30 seeds = 150 jobs. YAML defaults are kept except
# for two SVI-regularisation knobs that are stripped on purpose so the
# Monte-Carlo gradient noise is the only thing varying between seeds:
#   ranking_algorithms.average_iterate_tail_percentage=null
#       (use the final iterate, no tail averaging across the last 2.5%
#       of epochs)
#   ranking_algorithms.clip_norm=10000.0
#       (effectively disable per-step gradient norm clipping; the YAML
#       default of 10.0 hides part of the seed-induced variance)
#
# Pyro / PyTorch matmuls already saturate ~100 CPU cores per process for
# the higher num_particles cells, so we cap intra-process threads at 4
# and run 64 jobs in parallel (~256 cores in use, fills this 256-thread
# box but stays under the per-process thread cap so jobs do not contend).

set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -m alpasim_metric --multirun \
    experiment_name=02_training_stability_excl_teams/zoi_beta3/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    datasets=navhard_leaderboard \
    'datasets.exclude_team=[DriveFuture,Coda,IRL-VLA,WMAA]' \
    ranking_algorithms=zoi_beta3_irt \
    ranking_algorithms.num_particles=1,2,4,8,16 \
    ranking_algorithms.seed="range(0,30)" \
    ranking_algorithms.average_iterate_tail_percentage=null \
    ranking_algorithms.clip_norm=10000.0
