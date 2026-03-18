#!/bin/bash

# Create log directory if it doesn't exist
rm -rf outputs/expert_evaluation/
mkdir -p outputs/expert_evaluation/logs

python -u $LEAD_PROJECT_ROOT/lead/leaderboard_wrapper.py \
    --expert \
    --routes data/data_routes/lead/noScenarios/short_route.xml \
    2>&1 | tee outputs/expert_evaluation/logs/out.log
