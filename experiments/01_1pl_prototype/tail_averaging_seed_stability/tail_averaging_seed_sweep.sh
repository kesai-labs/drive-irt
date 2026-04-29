#!/bin/bash
# Experiment: 01_1pl_prototype
# Tail-averaging seed-stability sweep for 1PL-IRT.
# Anchors at the YAML defaults (epochs=1000, num_particles=8, lr_decay=0.995,
# priors=hierarchical) and varies average_iterate_tail_percentage so we
# can see whether averaging the SVI iterate over the tail tightens
# cross-seed correlations vs py-irt's lowest-ELBO snapshot (the null cell).

set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/tail_averaging_seed_stability/sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=1pl_irt \
    ranking_algorithms.average_iterate_tail_percentage=null,0.025,0.05,0.1,0.2 \
    ranking_algorithms.seed="range(0,20)"
