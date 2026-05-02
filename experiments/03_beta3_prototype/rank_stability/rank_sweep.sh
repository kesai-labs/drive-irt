#!/bin/bash
# Experiment: 03_beta3_prototype
# Per-subject and per-route rank stability at the default beta3_irt config,
# 30 seeds. Downstream notebook ranks subjects (1 = best) and routes
# (1 = hardest) per seed and reports the min / mean / max rank and
# (max - min) rank spread per item across the 30 seeds.

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=03_beta3_prototype/rank_stability/rank_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=beta3_irt \
    ranking_algorithms.seed="range(0,30)"
