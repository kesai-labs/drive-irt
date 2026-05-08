#!/bin/bash
# Experiment: 07_training_stability_synthetic/zoi_beta3
# Sweep num_particles in {1, 2, 4, 8, 16} across 20 seeds for the
# zoi_beta3_irt fit on the zero-one-inflated synthetic dataset. Outputs feed
# experiments/07_training_stability_synthetic/zoi_beta3/notebook.py, which
# computes pairwise cross-seed Pearson and Spearman of the fitted
# ability scores and item difficulties (raw values and ranks).
#
# 5 num_particles x 20 seeds = 100 jobs. All YAML defaults are kept,
# including the two SVI-regularisation knobs that exp01 strips on
# purpose:
#   ranking_algorithms.average_iterate_tail_percentage=0.025  (default)
#       (iterate-average the surfaced guide params over the last 2.5%
#       of epochs to cancel SVI gradient noise)
#   ranking_algorithms.clip_norm=10.0  (default)
#       (per-step gradient norm clip; absorbs the rare exploding-gradient
#       draw that the Beta likelihood can produce)
# This is the production configuration on synthetic data; the sweep
# measures how the seed-to-seed stability ranking from exp05 (NavHard)
# transfers to known-corrupted synthetic noise.
#
# Pyro / PyTorch matmuls already saturate a large fraction of the box
# per process at the higher num_particles cells, so we cap intra-process
# threads at 4 and run 64 jobs in parallel (~256 cores in use, fills
# this 256-thread box but stays under the per-process thread cap so
# jobs do not contend).

set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -m alpasim_metric --multirun \
    experiment_name=07_training_stability_synthetic/zoi_beta3/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=64 \
    datasets=synthetic_zero_one_inflated \
    ranking_algorithms=zoi_beta3_irt \
    ranking_algorithms.num_particles=1,2,4,8,16 \
    ranking_algorithms.seed="range(0,20)"
