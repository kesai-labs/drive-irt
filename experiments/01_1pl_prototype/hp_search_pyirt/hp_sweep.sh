#!/bin/bash
# Experiment: 01_1pl_prototype
# HP sweep for the legacy py-irt-backed 1PL implementation. Mirrors hp_search/hp_sweep.sh
# but instantiates OnePLIrtPyirt so the two implementations can be compared on the
# same grid.
set -euo pipefail

python -m alpasim_metric --multirun \
    experiment_name=01_1pl_prototype/hp_search_pyirt/hp_sweep \
    hydra/launcher=joblib \
    hydra.launcher.n_jobs=256 \
    ranking_algorithms=1pl_irt_pyirt \
    ranking_algorithms.epochs=100,200,500,1000,2000,5000 \
    ranking_algorithms.lr=0.1,0.01,0.001 \
    ranking_algorithms.lr_decay=0.999,0.995,0.975 \
    ranking_algorithms.priors=vague,hierarchical
