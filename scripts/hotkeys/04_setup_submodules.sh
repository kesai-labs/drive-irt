#!/bin/bash
# Switch all submodules to their default branches

set -e

echo "Switching submodules to default branches..."

cd 3rd_party/Bench2Drive
git checkout main
cd -

cd 3rd_party/leaderboard
git checkout leaderboard-2.0
cd -

cd 3rd_party/scenario_runner
git checkout leaderboard-2.0
cd -

cd 3rd_party/scenario_runner_autopilot
git checkout leaderboard-2.0
cd -

cd 3rd_party/leaderboard_autopilot
git checkout leaderboard-2.0
cd -

cd 3rd_party/carla_route_generator
git checkout main
cd -

cd 3rd_party/navsim_workspace/navsimv1.1
git checkout main
cd -

cd 3rd_party/navsim_workspace/navsimv2.2
git checkout main
cd -

echo "All submodules switched to default branches"
