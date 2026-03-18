#!/bin/bash

python $LEAD_PROJECT_ROOT/lead/leaderboard_wrapper.py \
    --checkpoint outputs/checkpoints/tfv6_resnet34 \
    --routes data/benchmark_routes/longest6/00.xml
