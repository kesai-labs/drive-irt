#!/bin/bash
# Experiment: 01_1pl_prototype
# Threshold search for the binarisation cutoff used by 1PL-IRT.
# Sweeps tau in [0.40, 0.90] (step 0.025) x seed in [0, 20).

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/threshold_search/threshold_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=96 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.threshold=0.4,0.425,0.45,0.475,0.5,0.525,0.55,0.575,0.6,0.625,0.65,0.675,0.7,0.725,0.75,0.775,0.8,0.825,0.85,0.875,0.9 \
    ranking_algorithms.seed="range(0,20)"
