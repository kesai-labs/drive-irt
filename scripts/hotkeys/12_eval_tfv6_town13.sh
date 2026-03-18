#!/bin/bash

rm -rf

python $LEAD_PROJECT_ROOT/lead/leaderboard_wrapper.py \
    --checkpoint outputs/checkpoints/tfv6_resnet34 \
    --routes data/benchmark_routes/Town13/0.xml \
    --timeout 180
