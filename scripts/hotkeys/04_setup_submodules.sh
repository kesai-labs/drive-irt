#!/bin/bash
# Switch all submodules to their default branches

set -e


echo "#### Switching navsim submodule ####"
cd 3rd_party/navsim_workspace/navsim
pwd
git checkout main
cd -
printf "\n"

echo "#### Switching alpasim_metric_b2d submodule ####"
cd data/alpasim_metric_b2d
pwd
git checkout main
cd -
printf "\n"

echo "#### Switching alpasim_metric_navhard submodule ####"
cd data/alpasim_metric_navhard
pwd
git checkout main
cd -
printf "\n"