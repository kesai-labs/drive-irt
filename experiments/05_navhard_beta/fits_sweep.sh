#!/bin/bash
# Experiment: 05_navhard_beta
# One shared multirun that fits all four Beta-family algorithms plus
# the avg_epdms baseline on the live NavHard leaderboard. Each
# stochastic algorithm runs over 5 seeds for the cross-seed stability
# diagnostic; avg_epdms is deterministic so its seed sweep is just
# duplicate jobs (cheap, keeps the multirun command symmetric and
# leaves the baseline in the same on-disk layout the analysis
# notebooks read from).
#
# Outputs land at outputs/experiments/05_navhard_beta/fits_sweep/.
# All three downstream notebooks (seed_stability, vs_baseline,
# fit_accuracy) read from this single directory.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=05_navhard_beta/fits_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=5 \
    datasets=navhard_leaderboard \
    ranking_algorithms=beta_irt,beta3_irt,zoi_beta_irt,zoi_beta3_irt,avg_epdms \
    ranking_algorithms.seed="range(0,5)"
