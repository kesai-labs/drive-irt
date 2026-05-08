#!/bin/bash
# Experiment: 05_training_stability_default_yaml/zoi_beta3
# Sweep num_particles in {1, 2, 4, 8, 16} across 30 seeds for the
# zoi_beta3_irt fit on the live NavHard leaderboard. Outputs feed
# experiments/05_training_stability_default_yaml/zoi_beta3/notebook.py,
# which computes pairwise cross-seed Pearson and Spearman of the fitted
# ability scores and item difficulties (raw values and ranks).
#
# 5 num_particles x 30 seeds = 150 jobs. All YAML defaults are kept,
# including the two SVI-regularisation knobs that exp01 strips on
# purpose:
#   ranking_algorithms.average_iterate_tail_percentage=0.025  (default)
#       (iterate-average the surfaced guide params over the last 2.5%
#       of epochs to cancel SVI gradient noise)
#   ranking_algorithms.clip_norm=10.0  (default)
#       (per-step gradient norm clip; absorbs the rare exploding-gradient
#       draw that the Beta likelihood can produce)
# This is the production configuration; the sweep measures the
# seed-to-seed stability you actually get when running each method
# out of the box.
#
# Pyro / PyTorch matmuls already saturate ~100 CPU cores per process for
# the higher num_particles cells, so we cap intra-process threads at 4
# and run 64 jobs in parallel (~256 cores in use, fills this 256-thread
# box but stays under the per-process thread cap so jobs do not contend).

set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -m alpasim_metric --multirun \
    experiment_name=05_training_stability_default_yaml/zoi_beta3/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    datasets=navhard_leaderboard \
    ranking_algorithms=zoi_beta3_irt \
    ranking_algorithms.num_particles=1,2,4,8,16 \
    ranking_algorithms.seed="range(0,20)"
