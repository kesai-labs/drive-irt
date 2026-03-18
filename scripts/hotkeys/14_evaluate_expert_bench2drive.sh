#!/bin/bash

export LEAD_EXPERT_CONFIG="eval_expert=true profile_expert=false visualize_route=true"

# Create log directory if it doesn't exist
rm -rf outputs/expert_evaluation/
mkdir -p outputs/expert_evaluation/logs

python -u $LEAD_PROJECT_ROOT/lead/leaderboard_wrapper.py \
    --expert \
    --routes data/benchmark_routes/bench2drive/26396.xml \
	2>&1 | tee outputs/expert_evaluation/logs/out.log
