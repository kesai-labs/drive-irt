#!/bin/bash
# Experiment: 08_leaderboard_best_per_team/baseline
# Single deterministic fit of avg_epdms on the live NavHard leaderboard
# with the dataset restricted to one row per team via
# datasets.best_per_team=true. Output feeds the IRT-vs-baseline
# comparison table in experiments/08_leaderboard_best_per_team/leaderboard.py.

set -euo pipefail

python -m alpasim_metric \
    experiment_name=08_leaderboard_best_per_team/baseline \
    datasets=navhard_leaderboard \
    datasets.best_per_team=true \
    datasets.number_submissions=false \
    ranking_algorithms=avg_epdms
