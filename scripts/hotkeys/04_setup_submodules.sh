#!/bin/bash
# Switch all submodules to their default branches

set -e

echo "Switching submodules to default branches..."

cd 3rd_party/navsim_workspace/navsim
git checkout main
cd -

cd data/alpasim_metric_b2d
git checkout main
cd -

cd data/navhard
git checkout main
cd -

echo "All submodules switched to default branches"
