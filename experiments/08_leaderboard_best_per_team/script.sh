#!/bin/bash
# Experiment: 08_leaderboard_best_per_team
# Per-method 20-seed sweep at YAML defaults on the live NavHard
# leaderboard, with the dataset restricted to one row per team via
# datasets.best_per_team=true. The per-seed runs feed
# alpasim_metric.leaderboard.Leaderboard, which aggregates them onto a
# chess-Elo scale with rank uncertainty bands. Six methods x 20 seeds =
# 120 fits.

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for method in 1pl 2pl beta beta3 zoi_beta zoi_beta3; do
    echo "==> Running ${method} 20-seed sweep (best per team)"
    bash "${EXP_DIR}/${method}/script.sh"
done

echo "==> Running avg_epdms baseline (best per team)"
bash "${EXP_DIR}/baseline/script.sh"

echo "==> Aggregating onto chess-Elo leaderboards"
python "${EXP_DIR}/leaderboard.py"
